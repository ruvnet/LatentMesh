"""Prepare a subject-disjoint corpus and capture real, uncompressed residual states."""

import argparse
import hashlib
import json
import platform
from tempfile import NamedTemporaryFile
import unicodedata
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def digest(path, git_blob=False):
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_npz(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        part = Path(tmp.name)
        try:
            np.savez(tmp, **arrays)
            tmp.flush()
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)


def verify_model(role, path):
    for name, expected in PROTOCOL["models"][role]["files"].items():
        if digest(path / name, git_blob=len(expected) == 40) != expected:
            raise ValueError(f"Snapshot mismatch: {role}/{name}")


def key(s):
    return unicodedata.normalize("NFKC", s).strip().casefold()


def order(s):
    return hashlib.sha256(f"{PROTOCOL['seed']}:{s}".encode()).digest()


def token_info(tokenizer, row):
    prompt = row["template"].format(row["subject"])
    end = len(row["template"].split("{}")[0]) + len(row["subject"])
    answer = " " + row["answer"]
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    extended = tokenizer(prompt + answer, add_special_tokens=False).input_ids
    if (
        len(extended) != len(encoded.input_ids) + 1
        or extended[:-1] != encoded.input_ids
    ):
        return None
    # Reject a token spanning the subject and material after it.
    positions = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end == b]
    if not positions or tokenizer.decode([extended[-1]]) != answer:
        return None
    return dict(ids=encoded.input_ids, pos=positions[-1], gold=extended[-1])


def prepare(args):
    if digest(args.data) != PROTOCOL["dataset_sha256"]:
        raise ValueError("CounterFact input differs from the registered bytes")
    tokenizers = []
    for role in ("donor", "receiver"):
        path = getattr(args, role)
        verify_model(role, path)
        tokenizers.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
    raw = sorted(
        json.loads(args.data.read_text()), key=lambda r: order(str(r["case_id"]))
    )
    unique = {}
    for item in raw:
        rw = item["requested_rewrite"]
        subject = key(rw["subject"])
        if subject in unique or rw["prompt"].count("{}") != 1:
            continue
        row = dict(
            case=item["case_id"],
            subject=rw["subject"],
            template=rw["prompt"],
            relation=rw["relation_id"],
            answer=rw["target_true"]["str"],
        )
        # Prevent conflicts between spelling variants and the explicit-text baseline.
        if not row["answer"].strip() or row["answer"].strip() != row["answer"]:
            continue
        info = [token_info(t, row) for t in tokenizers]
        if all(info):
            row.update(zip(("donor", "receiver"), info))
            unique[subject] = row
    rows = sorted(unique.values(), key=lambda r: order(key(r["subject"])))
    offset = 0
    for split, size in PROTOCOL["candidate_caps"].items():
        selected = rows[offset : offset + size]
        if len(selected) != size:
            raise ValueError(
                f"Not enough eligible subjects for {split}: {len(selected)}"
            )
        (args.work / f"{split}.json").write_text(json.dumps(selected))
        offset += size
    if args.include_reserve:
        (args.work / "reserve.json").write_text(json.dumps(rows[offset:]))
    print("Available eligible subjects:", len(rows), flush=True)


class Runner:
    def __init__(self, role, path, threads):
        torch.set_num_threads(threads)
        self.role = role
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        ).eval()
        self.layers = self.model.model.layers

    @torch.inference_mode()
    def run(self, rows, capture=(), injection=None):
        infos = [row[self.role] for row in rows]
        lengths = torch.tensor([len(i["ids"]) for i in infos])
        batch = torch.arange(len(rows))
        ids = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long)
        for i, item in enumerate(infos):
            ids[i, : lengths[i]] = torch.tensor(item["ids"])
        mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
        pos = torch.tensor([i["pos"] for i in infos])
        states, handles = {}, []

        def capture_hook(layer):
            def hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                states[layer] = h[batch, pos].float().numpy().copy()

            return hook

        def replace_hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            patched = h.clone()
            patched[batch, pos] = torch.as_tensor(injection[1], dtype=h.dtype)
            return (patched, *output[1:]) if isinstance(output, tuple) else patched

        try:
            for layer in capture:
                handles.append(
                    self.layers[layer].register_forward_hook(capture_hook(layer))
                )
            if injection is not None:
                handles.append(
                    self.layers[injection[0]].register_forward_hook(replace_hook)
                )
            hidden = self.model.model(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state
            top = self.model.lm_head(hidden[batch, lengths - 1]).argmax(dim=-1).numpy()
            return top, states
        finally:
            for handle in handles:
                handle.remove()


def capture(args):
    path = getattr(args, args.role)
    verify_model(args.role, path)
    runner = Runner(args.role, path, args.threads)
    layers = PROTOCOL["models"][args.role]["layers"]
    for split in args.splits:
        source = args.work / f"{split}.json"
        rows = json.loads(source.read_text())
        collected = {str(layer): [] for layer in layers}
        tops, times = [], []
        for i in range(0, len(rows), args.batch):
            start = perf_counter()
            top, states = runner.run(rows[i : i + args.batch], capture=layers)
            times.append(perf_counter() - start)
            tops.append(top)
            for layer in layers:
                collected[str(layer)].append(states[layer])
        atomic_npz(
            args.work / f"{split}-{args.role}.npz",
            **{k: np.concatenate(v) for k, v in collected.items()},
            top=np.concatenate(tops),
            seconds=times,
            rows_sha256=digest(source),
            role=args.role,
            revision=PROTOCOL["models"][args.role]["revision"],
            protocol_sha256=digest(HERE / "protocol.json"),
            batch=args.batch,
            threads=args.threads,
            torch_version=str(torch.__version__),
            platform=platform.machine(),
        )
        print(split, args.role, "seconds", round(sum(times), 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "capture"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--include-reserve", action="store_true")
    for name in ("donor", "receiver"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--role", choices=("donor", "receiver"))
    p.add_argument(
        "--splits",
        nargs="+",
        choices=PROTOCOL["candidate_caps"],
        default=["train", "validation"],
    )
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    (prepare if args.stage == "prepare" else capture)(args)
