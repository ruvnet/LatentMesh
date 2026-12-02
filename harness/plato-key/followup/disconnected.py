"""One message per asset; sender has no question input and receiver has no shift note."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoTokenizer
from capture import HERE, Runner, digest, verify_model
from compact_key import CompactBasis
from experiment import write_json
from optimized_run import native, finish
from perf_donor import KeyOnlyDonor
from steering_packet import subject_row

FIELDS = {
    "color": "red blue green black",
    "material": "iron steel gold silver",
    "fluid": "water oil gas air",
    "pressure": "low high normal critical",
    "temperature": "cold warm hot cool",
    "valve": "open closed locked broken",
}
STATIC = list(FIELDS)[:3]
SHIFT = list(FIELDS)[3:]
OPTIONS = {k: v.split() for k, v in FIELDS.items()}


def assets():
    rng = random.Random(277113)
    return [
        dict(
            alias=f"Pump {i // 2 + 1}",
            site=["North", "South"][i % 2],
            uid=f"{'NS'[i % 2]}{i // 2 + 1:03}",
            **{k: rng.choice(v) for k, v in OPTIONS.items()},
        )
        for i in range(200)
    ]


def frame(binary, action, data):
    return subprocess.run(
        [binary, action], input=data, capture_output=True, check=True
    ).stdout


def basis():
    return CompactBasis.load(
        HERE / "fitted/q4-basis.npz", digest(HERE / "receipts/selection.json")
    ).codec(128, 4)


def catalog_entry(asset):
    return {k: asset[k] for k in ["alias", "site", "uid", *STATIC]}


def send(args):
    all_assets = assets()
    codec = basis()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    donor = KeyOnlyDonor(args.model, 4, args.threads)
    rows = []
    for a in all_assets:
        note = (
            f"Maintenance note from {a['site']}. "
            + ", ".join(f"{k}: {a[k]}" for k in FIELDS)
            + ". Equipment: "
            + a["alias"]
        )
        rows.append(subject_row(tok, "donor", note, a["alias"]))
    payloads = codec.encode_many(donor.extract(rows, batch_size=32))
    wires = []
    for a, latent in zip(all_assets, payloads, strict=True):
        identity = f"{a['uid']}|{a['site']}".encode()
        packed = (identity.decode() + "|" + "|".join(a[k] for k in SHIFT)).encode()
        arms = {
            name: frame(args.wire, "pack", v)
            for name, v in {"key": latent, "id": identity, "text": packed}.items()
        }
        if any(len(x) > 92 for x in arms.values()):
            raise ValueError("Frame exceeded budget")
        wires.append({k: v.hex() for k, v in arms.items()})
    write_json(args.out / "frames.json", wires)
    print("200 assets transmitted", flush=True)


def receive_messages(packet, wire, catalog):
    messages = {k: frame(wire, "unpack", bytes.fromhex(v)) for k, v in packet.items()}

    def parse(name):
        uid, site, *rest = messages[name].decode().split("|")
        values = dict(catalog[uid])
        if site != values["site"] or len(rest) != (len(SHIFT) if name == "text" else 0):
            raise ValueError("Bad explicit message")
        values.update(zip(SHIFT, rest))
        return values

    return messages["key"], parse("id"), parse("text")


class Choices(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        return (x[:, None, :] * self.head.weight[self.ids]).sum(-1)


def score(args):
    records = assets()
    public = [catalog_entry(a) for a in records]
    catalog = {a["uid"]: a for a in public}
    messages = json.loads((args.out / "frames.json").read_text())
    received = [receive_messages(p, args.wire, catalog) for p in messages]
    keys = basis().decode_many([r[0] for r in received])
    verify_model("receiver", args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    runner = Runner("receiver", args.model, args.threads)
    runner.model.lm_head = Choices(runner.model.lm_head)
    options = {
        k: [tok.encode(" " + v, add_special_tokens=False) for v in vs]
        for k, vs in OPTIONS.items()
    }
    if not all(len(x) == 1 for arr in options.values() for x in arr):
        raise ValueError("Choice token width")
    prompts = []
    texts = []
    meta = []
    for i, a in enumerate(public):
        pair = [public[(i // 2) * 2], public[(i // 2) * 2 + 1]]
        context = (
            "Catalog. "
            + "; ".join(
                b["site"] + ": " + ", ".join(k + " " + b[k] for k in STATIC)
                for b in pair
            )
            + ". "
        )
        decoded = received[i][2]
        desc = (
            "Shift report: "
            + decoded["site"]
            + ", "
            + ", ".join(k + " " + decoded[k] for k in SHIFT)
            + ". "
        )
        draw = random.Random(710049 + i)
        for k in draw.sample(STATIC, 2) + draw.sample(SHIFT, 2):
            question = f"For {a['alias']}, the {k} is"
            prompts.append(subject_row(tok, "receiver", context + question, a["alias"]))
            texts.append(
                subject_row(tok, "receiver", context + desc + question, a["alias"])
            )
            meta.append((i, k))
    arms = {
        k: []
        for k in ["native", "key", "wrong_site_key", "id", "packed", "packed_model"]
    }
    for start in range(0, len(meta), 32):
        chunk = meta[start : start + 32]
        subset = prompts[start : start + 32]
        ai = np.array([i for i, k in chunk])
        runner.model.lm_head.ids = torch.tensor(
            [[x[0] for x in options[k]] for i, k in chunk]
        )
        base, _, ctx = native(runner, subset, 11, tail=True)
        for name, p in [
            ("native", base),
            ("key", finish(runner, subset, 11, ctx, keys[ai])),
            ("wrong_site_key", finish(runner, subset, 11, ctx, keys[ai ^ 1])),
            ("packed_model", runner.run(texts[start : start + 32])[0]),
        ]:
            arms[name].extend(
                OPTIONS[k][int(j)] for (_, k), j in zip(chunk, p, strict=True)
            )
        for i, k in chunk:
            arms["id"].append(received[i][1].get(k))
            arms["packed"].append(received[i][2][k])
    items = [
        dict(
            uid=public[i]["uid"],
            field=k,
            gold=records[i][k],
            pred={a: v[j] for a, v in arms.items()},
        )
        for j, (i, k) in enumerate(meta)
    ]
    correct = {
        a: np.array([x["pred"][a] == x["gold"] for x in items]).reshape(200, 4)
        for a in arms
    }
    rng = np.random.default_rng(277)
    indices = rng.integers(0, 200, (20000, 200))
    contrasts = {}
    for a in ["id", "packed", "wrong_site_key"]:
        gaps = correct["key"].mean(1) - correct[a].mean(1)
        contrasts[a] = dict(
            difference=float(gaps.mean()),
            ci95=np.quantile(gaps[indices].mean(1), [0.025, 0.975]).tolist(),
        )
    result = dict(
        assets=200,
        questions=800,
        protocol=digest(HERE / "followup-protocol.md"),
        frames_sha256=digest(args.out / "frames.json"),
        wire={
            a: dict(min=min(ls), max=max(ls), mean=float(np.mean(ls)))
            for a in messages[0]
            for ls in [[len(bytes.fromhex(m[a])) for m in messages]]
        },
        arms={
            a: dict(
                static=int(c[:, :2].sum()),
                shift=int(c[:, 2:].sum()),
                correct=int(c.sum()),
            )
            for a, c in correct.items()
        },
        contrasts=contrasts,
        passed=all(contrasts[a]["ci95"][0] > 0 for a in ["id", "packed"]),
        items=items,
    )
    write_json(args.out / "assets.json", result)
    print(result["arms"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["send", "score"])
    for k in ["model", "wire", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (send if args.stage == "send" else score)(args)
