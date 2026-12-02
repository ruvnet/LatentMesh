"""Capture native confidence and replay compact keys through a cached receiver prefix."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from capture import HERE, Runner, atomic_npz, digest, verify_model
from compact_key import CompactBasis
from experiment import inputs, wire, write_json


def shards(rows, role, batch):
    idx = sorted(range(len(rows)), key=lambda i: len(rows[i][role]["ids"]))
    for j in range(0, len(idx), batch):
        yield idx[j : j + batch]


def inputs_and_lock(args):
    rows = json.loads(args.rows.read_text())
    lock_path = args.work / "selection.json"
    lock = json.loads(lock_path.read_text())
    if (
        digest(args.work / "map.npz") != lock["map_sha256"]
        or digest(HERE / "protocol.json") != lock["protocol_sha256"]
    ):
        raise ValueError("Prior selection or mapping mismatch")
    if args.policy_lock:
        p = json.loads(args.policy_lock.read_text())
        if digest(args.rows) != p["fresh_rows_sha256"] or p[
            "selection_sha256"
        ] != digest(lock_path):
            raise ValueError("Fresh manifest or alignment differs from the policy lock")
    return rows, lock


def fit_codecs(work):
    _, data, d, r = inputs(work, "train")
    selected = json.loads((work / "selection.json").read_text())
    with np.load(work / "map.npz") as m:
        basis = CompactBasis.fit(
            data["donor"][str(selected["chosen"][0])][d & r],
            dict(m),
            digest(work / "selection.json"),
        )
    return {f"q4r{n}": basis.codec(n, 4) for n in (32, 128)}


@torch.inference_mode()
def native(runner, rows, layer, tail=False, capture_key=True):
    """Retain the native block input and its attention/position context for sibling replays."""
    info = {}

    def output_hook(module, args, output):
        values = torch.topk(output, 2, dim=-1).values
        info["margin"] = (values[:, 0] - values[:, 1]).numpy().copy()

    def cache_hook(module, args, kwargs):
        info["prefix"] = args[0].detach()
        info["tail_kwargs"] = kwargs.copy()

    with ExitStack() as stack:
        stack.enter_context(runner.model.lm_head.register_forward_hook(output_hook))
        if tail:
            stack.enter_context(
                runner.layers[layer + 1].register_forward_pre_hook(
                    cache_hook, with_kwargs=True
                )
            )
        predicted, states = runner.run(
            rows, capture=() if tail or not capture_key else (layer,)
        )
    return predicted, states, info


@torch.inference_mode()
def finish(runner, rows, layer, context, keys):
    h = context["prefix"].clone()
    batch = torch.arange(len(rows))
    pos = torch.tensor([r["receiver"]["pos"] for r in rows])
    last = torch.tensor([len(r["receiver"]["ids"]) - 1 for r in rows])
    h[batch, pos] = torch.from_numpy(keys)
    for block in runner.layers[layer + 1 :]:
        out = block(h, **context["tail_kwargs"])
        h = out[0] if isinstance(out, tuple) else out
    h = runner.model.model.norm(h[batch, last])
    return runner.model.lm_head(h).argmax(-1).numpy()


def donor(args, rows, lock):
    verify_model("donor", args.model)
    runner = Runner("donor", args.model, args.threads)
    layer = lock["chosen"][0]
    top = np.empty(len(rows), np.int64)
    margin = np.empty(len(rows), np.float32)
    keys = np.empty((len(rows), lock["donor_width"]), np.float32)
    start = perf_counter()
    for idx in shards(rows, "donor", args.batch):
        predicted, state, info = native(runner, [rows[i] for i in idx], layer)
        top[idx], margin[idx], keys[idx] = predicted, info["margin"], state[layer]
    atomic_npz(
        args.out / "donor.npz",
        top=top,
        margin=margin,
        keys=keys,
        source_sha=digest(args.rows),
        seconds=perf_counter() - start,
    )
    print("Donor completed", len(rows), flush=True)


def receiver(args, rows, lock):
    verify_model("receiver", args.model)
    verify_model("donor", args.donor_model)
    with np.load(args.out / "donor.npz") as f:
        if str(f["source_sha"]) != digest(args.rows):
            raise ValueError("Stale donor capture")
        dtop, dmarg, dkeys, donor_seconds = (
            f["top"],
            f["margin"],
            f["keys"],
            float(f["seconds"]),
        )
    codecs = fit_codecs(args.work)
    next(iter(codecs.values())).basis.save(args.out / "basis.npz")
    decoded = {k: c.roundtrip(dkeys) for k, c in codecs.items()}
    info_bytes = {k: c.packet_bytes for k, c in codecs.items()}
    runner = Runner("receiver", args.model, args.threads)
    layer = lock["chosen"][1]
    top = np.empty(len(rows), np.int64)
    margin = np.empty(len(rows), np.float32)
    decisions = {k: np.empty(len(rows), np.int64) for k in codecs}
    checked = 0
    start = perf_counter()
    for n, idx in enumerate(shards(rows, "receiver", args.batch)):
        examples = [rows[i] for i in idx]
        pred, _, context = native(runner, examples, layer, tail=True)
        top[idx], margin[idx] = pred, context["margin"]
        for k, v in decoded.items():
            result = finish(runner, examples, layer, context, v[idx])
            if args.verify_tail and n < 2:
                expected, _ = runner.run(examples, injection=(layer, v[idx]))
                if not np.array_equal(result, expected):
                    raise ValueError(f"Cached receiver suffix disagrees for {k}")
                checked += len(result)
            decisions[k][idx] = result
    elapsed = perf_counter() - start
    dtok = AutoTokenizer.from_pretrained(args.donor_model, local_files_only=True)
    rtok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def decode(tokenizer, ids):
        return [tokenizer.decode([int(i)]).strip() for i in ids]

    native_text = decode(rtok, top)
    donor_text = decode(dtok, dtop)
    ktext = {k: decode(rtok, ids) for k, ids in decisions.items()}
    messages = [len(s.encode("utf-8")) for s in donor_text]
    sizes = set(messages) | {n + 4 for n in messages} | set(info_bytes.values()) | {1}
    frames = wire(args.wire.resolve(), sizes)
    records = [
        dict(
            case=r["case"],
            subject=r["subject"],
            relation=r["relation"],
            gold=r["answer"],
            receiver=native_text[i],
            donor=donor_text[i],
            keys={k: v[i] for k, v in ktext.items()},
            receiver_margin=float(margin[i]),
            donor_margin=float(dmarg[i]),
            text_air_bytes=frames[str(messages[i])]["air_bytes"],
        )
        for i, r in enumerate(rows)
    ]
    write_json(args.out / "scored.json", records)
    write_json(
        args.out / "run.json",
        dict(
            rows_sha256=digest(args.rows),
            scored_sha256=digest(args.out / "scored.json"),
            alignment_sha256=digest(args.work / "selection.json"),
            protocol_sha256=digest(HERE / "optimization-protocol.md"),
            codec_table_sha256=next(iter(codecs.values())).basis.sha256,
            native_donor_s=donor_seconds,
            receiver_all_candidates_s=elapsed,
            app_bytes=info_bytes,
            key_air_bytes={
                k: frames[str(n)]["air_bytes"] for k, n in info_bytes.items()
            },
            wire_by_app_size=frames,
            tail_reference_checks=checked,
            threads=args.threads,
            batch=args.batch,
        ),
    )
    print("Receiver completed", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["donor", "receiver"])
    for k in ["work", "out", "model", "rows"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--donor-model", type=Path)
    p.add_argument("--wire", type=Path)
    p.add_argument("--policy-lock", type=Path)
    p.add_argument("--verify-tail", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=48)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, lock = inputs_and_lock(args)
    (donor if args.stage == "donor" else receiver)(args, rows, lock)
