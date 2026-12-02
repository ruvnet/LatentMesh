"""Paired, interleaved development benchmark for exact partial donor inference."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from capture import HERE, Runner, digest
from experiment import transform
from perf_donor import KeyOnlyDonor


def byte_size(parameters):
    return sum(p.numel() * p.element_size() for p in parameters)


def run(args):
    work = args.work
    lock = json.loads((work / "selection.json").read_text())
    train_path = work / "train.json"
    if (
        digest(train_path) != lock["train_rows_sha256"]
        or digest(work / "map.npz") != lock["map_sha256"]
    ):
        raise ValueError("Development inputs differ from the frozen selection")
    rows = json.loads(train_path.read_text())[: args.samples]
    if args.batch <= 0 or args.threads <= 0:
        raise ValueError("batch size and thread count must be positive")
    if args.samples <= 0 or len(rows) != args.samples or args.samples % args.batch:
        raise ValueError(
            "Choose an available, positive sample count divisible by batch size"
        )
    if args.rounds < 1:
        raise ValueError("rounds must be positive")
    layer = lock["chosen"][0]
    fast = KeyOnlyDonor(args.donor, layer, args.threads)
    full = Runner("donor", args.donor, args.threads)
    fast_bytes = byte_size(fast.backbone.parameters()) + byte_size([fast.embeddings])
    # Count the shared input/output weights once.
    full_bytes = byte_size(full.model.parameters())
    with np.load(work / "map.npz") as recorded:
        map_ = dict(recorded)

    max_delta = 0.0
    max_mapped_delta = 0.0
    equal = 0
    digestor = hashlib.sha256()
    measurements = {}
    for size in dict.fromkeys((1, args.batch)):
        # Warm both implementations at the same batch shape before timing.
        fast.batch(rows[:size])
        full.run(rows[:size], capture=(layer,))
        timings = {"full": [], "prefix": []}
        for rep in range(args.rounds):
            for group, start in enumerate(range(0, len(rows), size)):
                batch = rows[start : start + size]
                outputs = {}
                methods = (
                    ("full", "prefix") if (rep + group) % 2 == 0 else ("prefix", "full")
                )
                for method in methods:
                    tick = perf_counter()
                    if method == "full":
                        value = full.run(batch, capture=(layer,))[1][layer]
                    else:
                        value = fast.batch(batch)
                    timings[method].append((perf_counter() - tick) * 1000)
                    outputs[method] = value
                ref, proposed = outputs["full"], outputs["prefix"]
                equal += int(
                    np.all(
                        ref.view(np.uint32) == proposed.view(np.uint32), axis=1
                    ).sum()
                )
                max_delta = max(max_delta, float(np.max(np.abs(ref - proposed))))

                max_mapped_delta = max(
                    max_mapped_delta,
                    float(
                        np.max(np.abs(transform(ref, map_) - transform(proposed, map_)))
                    ),
                )
                digestor.update(proposed.tobytes())
        summary = {
            method: {
                "p50_ms": float(np.median(samples)),
                "p95_ms": float(np.quantile(samples, 0.95)),
                "n_calls": len(samples),
                "total_s": sum(samples) / 1000,
            }
            for method, samples in timings.items()
        }
        summary["wall_speedup"] = sum(timings["full"]) / sum(timings["prefix"])
        measurements[str(size)] = summary

    receipt = dict(
        development_only=True,
        split="train",
        subjects=len(rows),
        sample_case_ids=[r["case"] for r in rows],
        train_sha256=digest(train_path),
        protocol_sha256=digest(HERE / "protocol.json"),
        map_sha256=lock["map_sha256"],
        donor_blocks=len(full.layers),
        executed_blocks=layer + 1,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        threads=args.threads,
        batch_sizes=list(dict.fromkeys((1, args.batch))),
        rounds=args.rounds,
        equal_vectors=equal,
        checked_vectors=len(rows) * len(measurements) * args.rounds,
        maximum_key_error=max_delta,
        maximum_mapped_error=max_mapped_delta,
        logical_full_parameter_bytes=full_bytes,
        logical_prefix_parameter_bytes=fast_bytes,
        output_sha256=digestor.hexdigest(),
        measurements=measurements,
    )
    print(json.dumps(receipt, indent=2), flush=True)
    if equal != receipt["checked_vectors"] or max_delta != 0 or max_mapped_delta != 0:
        raise ValueError("Exact key equivalence failed")
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    run(parser.parse_args())
