"""Replace only the fitted receiver subspace and evaluate a frozen strength."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from capture import HERE, Runner, digest, verify_model
from compact_key import CompactBasis
from experiment import paired, write_json
from optimized_run import finish, native, shards


def main(args):
    selection = HERE / "receipts/selection.json"
    sl = json.loads(selection.read_text())
    basis = CompactBasis.load(HERE / "fitted/q4-basis.npz", digest(selection))
    codec = basis.codec(128, 4)
    q, _ = np.linalg.qr(basis.synthesis.T)
    assert np.max(abs(q.T @ q - np.eye(128))) < 1e-5
    src = args.rows
    rows = json.loads(src.read_bytes())
    with np.load(args.donor_npz) as d:
        if str(d["source_sha"]) != digest(src):
            raise ValueError("Donor rows mismatch")
        keys, top = d["keys"], d["top"]
    lock = args.out / "strength.json"
    if args.stage == "fit":
        assert (
            digest(src)
            == json.loads((HERE / "receipts/result.json").read_text())[
                "test_rows_sha256"
            ]
        )
        rows, keys, top = rows[:512], keys[:512], top[:512]
        strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
    else:
        prospective = json.loads((HERE / "receipts/routing-cohort.json").read_text())[
            "partitions"
        ]["development"]
        if digest(src) != prospective["sha256"] or len(rows) != 301:
            raise ValueError("Unexpected test subjects")
        chosen = json.loads(lock.read_text())["strength"]
        strengths = sorted({0.0, chosen, 1.0})
    mapped = codec.roundtrip(keys)
    verify_model("receiver", args.receiver)
    runner = Runner("receiver", args.receiver, 5)
    layer = sl["chosen"][1]
    pred = {str(a): np.zeros(len(rows), int) for a in strengths}
    pred["overwrite"] = np.zeros(len(rows), int)
    if args.stage == "score":
        pred["mismatched"] = np.zeros(len(rows), int)
    for idx in shards(rows, "receiver", 32):
        subset = [rows[i] for i in idx]
        native_top, _, ctx = native(runner, subset, layer, tail=True)
        original = ctx["prefix"][
            np.arange(len(idx)), [r["receiver"]["pos"] for r in subset]
        ].numpy()

        def inject(k, alpha):
            return finish(
                runner,
                subset,
                layer,
                ctx,
                original + alpha * ((k - original) @ q) @ q.T,
            )

        for a in strengths:
            pred[str(a)][idx] = inject(mapped[idx], a) if a else native_top
        pred["overwrite"][idx] = finish(runner, subset, layer, ctx, mapped[idx])
        if args.stage == "score":
            pred["mismatched"][idx] = (
                inject(mapped[(np.array(idx) + 1) % len(rows)], chosen)
                if chosen
                else native_top
            )
    gold = np.array([r["receiver"]["gold"] for r in rows])
    arms = {k: v == gold for k, v in pred.items()}
    arms["donor"] = top == [r["donor"]["gold"] for r in rows]
    hits = {k: int(v.sum()) for k, v in arms.items()}
    if args.stage == "fit":
        win = max(strengths, key=lambda a: (hits[str(a)], -a))
        result = dict(
            strength=win,
            fit_n=len(rows),
            hits=hits,
            source=digest(src),
            protocol=digest(HERE / "followup-protocol.md"),
        )
    else:
        a = arms[str(chosen)]
        comparison = {
            k: paired(a, arms[k]) for k in ["0.0", "donor", "mismatched", "overwrite"]
        }
        result = dict(
            n=len(rows),
            source=digest(src),
            strength=chosen,
            lock=digest(lock),
            hits=hits,
            contrasts=comparison,
            full_subspace_vs_native=paired(arms["1.0"], arms["0.0"]),
            passed=all(
                comparison[k]["ci95"][0] > 0 for k in ["0.0", "donor", "mismatched"]
            ),
            rows=[
                dict(case=r["case"], correct={k: bool(v[i]) for k, v in arms.items()})
                for i, r in enumerate(rows)
            ],
        )
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(lock if args.stage == "fit" else args.out / "partial.json", result)
    print(args.stage, hits, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "score"])
    for k in ["rows", "donor-npz", "receiver", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    main(p.parse_args())
