"""Replay immutable steering triplets and compare registered compact key packets."""

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def contrast(left, right):
    """Paired differences on disjoint triplets; fixed 97.5% two-sided intervals."""
    delta = np.asarray(left, dtype=int) - np.asarray(right, dtype=int)
    n = len(delta)
    if not n:
        raise ValueError("Empty steering cohort")
    wins, losses = int(sum(delta == 1)), int(sum(delta == -1))
    counts = np.random.default_rng(277).multinomial(
        n, [wins / n, losses / n, (n - wins - losses) / n], size=20000
    )
    ci = np.quantile((counts[:, 0] - counts[:, 1]) / n, [0.0125, 0.9875])
    return dict(
        wins=wins, losses=losses, difference=float(delta.mean()), ci975=ci.tolist()
    )


def summarize(rows, sizes):
    gold = np.array([r["gold"] for r in rows])
    raw = np.array([r["raw_matched"] for r in rows]) == gold
    result = {}
    for rank in (32, 128):
        label = f"q4_rank{rank}"
        matched = np.array([r[label + "_matched"] for r in rows]) == gold
        shuffled = np.array([r[label + "_shuffled"] for r in rows]) == gold
        specificity, retention = contrast(matched, shuffled), contrast(matched, raw)
        cost = sizes[label]
        result[label] = dict(
            matched=int(matched.sum()),
            shuffled=int(shuffled.sum()),
            vs_shuffled=specificity,
            vs_raw=retention,
            **cost,
            qualified=bool(
                specificity["ci975"][0] > 0
                and retention["ci975"][0] > -0.05
                and cost["frames"] == 1
                and cost["air_bytes"] <= 227
            ),
        )
    winner = next((label for label, item in result.items() if item["qualified"]), None)
    return result, winner


def run(args):
    import torch
    from capture import Runner, digest, verify_model
    from compact_key import CompactBasis
    from experiment import inputs, predict, transform, wire, write_json

    lock_path = args.work / "selection.json"
    lock = json.loads(lock_path.read_text())
    map_path = args.work / "map.npz"
    if digest(map_path) != lock["map_sha256"] or digest(lock_path) != digest(
        HERE / "receipts/selection.json"
    ):
        raise ValueError("Frozen alignment or selection mismatch")
    orig = json.loads((HERE / "receipts/reserve-result.json").read_text())
    raw = gzip.decompress((HERE / "receipts/reserve-outcomes.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != orig["outcomes_sha256"]:
        raise ValueError("Original steering predictions mismatch")
    swaps = json.loads(raw)
    reserve_path = args.reserve / "reserve.json"
    if digest(reserve_path) != orig["rows_sha256"] or orig["lock_sha256"] != digest(
        lock_path
    ):
        raise ValueError("Original subject manifest mismatch")
    all_rows = json.loads(reserve_path.read_text())
    with np.load(args.reserve / "eligible-donor.npz") as f:
        if str(f["lock_sha"]) != digest(lock_path) or str(f["input_sha"]) != digest(
            reserve_path
        ):
            raise ValueError("Stale cached donor keys")
        eligible = [all_rows[i] for i in f["idx"]]
        donor_keys = f["states"]
    indices = {r["case"]: i for i, r in enumerate(eligible)}
    trios = np.array(
        [[indices[r[k]] for k in ("source", "target", "foil")] for r in swaps]
    )
    if (
        len(set(trios.ravel())) != trios.size
        or len(swaps) != orig["steering"]["triplets"]
    ):
        raise ValueError("Triplet identity mismatch")
    s, t, f = trios.T
    targets = [eligible[i] for i in t]
    out = [
        dict(
            source=r["source"],
            target=r["target"],
            foil=r["foil"],
            gold=r["donor_answer_id"],
            raw_matched=r["mapped"],
            raw_shuffled=r["shuffled"],
        )
        for r in swaps
    ]
    dl, rl = lock["chosen"]
    _, train, dok, rok = inputs(args.work, "train")
    training = train["donor"][str(dl)][dok & rok]
    if len(training) != 206:
        raise ValueError("Registered training cohort mismatch")
    mapping = dict(np.load(map_path))
    basis = CompactBasis.fit(training, mapping, digest(lock_path), max_rank=128)
    verify_model("receiver", args.receiver)
    runner = Runner("receiver", args.receiver, args.threads)
    full = transform(donor_keys, mapping)
    sizes = {}
    raw_differences = {}
    for label in ["raw", "q4_rank32", "q4_rank128"]:
        if label == "raw":
            receiver_keys = full
        else:
            rank = int(label.split("rank")[1])
            codec = basis.codec(rank, 4)
            packets = codec.encode_many(donor_keys)
            if {len(p) for p in packets} != {codec.packet_bytes}:
                raise ValueError("Unexpected encoded packet length")
            receiver_keys = codec.decode_many(packets)
            counts = wire(args.wire.resolve(), [codec.packet_bytes])[
                str(codec.packet_bytes)
            ]
            sizes[label] = dict(app_bytes=codec.packet_bytes, **counts)
        for name, positions in [("matched", s), ("shuffled", f)]:
            pred, _ = predict(runner, targets, rl, receiver_keys[positions], 48)
            field = f"{label}_{name}"
            if label == "raw":
                raw_differences[name] = int(
                    sum(p != r[field] for p, r in zip(pred, out, strict=True))
                )
            else:
                for p, row in zip(pred, out, strict=True):
                    row[field] = int(p)
        print(label, "complete", flush=True)
    if any(raw_differences.values()):
        raise ValueError(f"Frozen reference predictions changed: {raw_differences}")
    scores, winner = summarize(out, sizes)
    args.output.mkdir(exist_ok=True, parents=True)
    details = json.dumps(out, separators=(",", ":")).encode()
    (args.output / "compact-steering-items.json.gz").write_bytes(
        gzip.compress(details, mtime=0)
    )
    receipt = dict(
        n=len(out),
        fitting_subjects=len(training),
        basis_sha256=basis.sha256,
        selection_sha256=digest(lock_path),
        protocol_sha256=digest(HERE / "optimization-protocol.md"),
        items_sha256=hashlib.sha256(details).hexdigest(),
        reference_sha256=orig["outcomes_sha256"],
        torch_version=str(torch.__version__),
        candidate_results=scores,
        selected_codec=winner,
        raw_replay_disagreements=raw_differences,
        raw_matched=orig["steering"]["hits"]["mapped"],
        raw_shuffled=orig["steering"]["hits"]["shuffled"],
    )
    write_json(args.output / "compact-steering.json", receipt)
    print(json.dumps(receipt), flush=True)


def smoke(args):
    """Exercise actual compact payloads and the C encoder/decoder without loading either LLM."""
    from compact_key import CompactBasis

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    lock_path = args.work / "selection.json"
    lock = json.loads(lock_path.read_bytes())
    trained_path = args.work / "map.npz"
    if (
        sha(lock_path) != sha(HERE / "receipts/selection.json")
        or sha(trained_path) != lock["map_sha256"]
    ):
        raise ValueError("Frozen fitting inputs mismatch")
    dl = str(lock["chosen"][0])
    manifest = args.work / "train.json"
    rows = json.loads(manifest.read_bytes())
    with (
        np.load(args.work / "train-donor.npz") as donor,
        np.load(args.work / "train-receiver.npz") as receiver,
    ):
        if any(str(c["rows_sha256"]) != sha(manifest) for c in (donor, receiver)):
            raise ValueError("Stale calibration arrays")
        ok = (donor["top"] == [r["donor"]["gold"] for r in rows]) & (
            receiver["top"] == [r["receiver"]["gold"] for r in rows]
        )
        if int(ok.sum()) != 206:
            raise ValueError("Calibration cohort changed")
        training = donor[dl][ok]
    with np.load(trained_path) as f:
        basis = CompactBasis.fit(training, dict(f), sha(lock_path), max_rank=128)
    original = json.loads((args.output / "compact-steering.json").read_text())
    if original["basis_sha256"] != basis.sha256:
        raise ValueError("Packet tables differ from the tested steering tables")
    val_manifest = args.work / "validation.json"
    with np.load(args.work / "validation-donor.npz") as f:
        if str(f["rows_sha256"]) != sha(val_manifest):
            raise ValueError("Validation manifest mismatch")
        key = f[dl][0]
    report = dict(
        validation_case=json.loads(val_manifest.read_text())[0]["case"],
        basis_sha256=basis.sha256,
        protocol="unsigned diagnostic Air v1",
        packets={},
    )
    for rank in (32, 128):
        codec = basis.codec(rank, 4)
        payload = codec.encode(key)
        expected = codec.decode(payload)
        result = subprocess.run(
            [args.binary.resolve()], input=payload, capture_output=True, check=True
        )
        frame_hex, recovered_hex = result.stdout.decode("ascii").splitlines()
        recovered = bytes.fromhex(recovered_hex)
        state = codec.decode(recovered)
        if (
            recovered != payload
            or state.tobytes() != expected.tobytes()
            or len(bytes.fromhex(frame_hex))
            != original["candidate_results"][f"q4_rank{rank}"]["air_bytes"]
        ):
            raise ValueError(
                "Actual packet round trip changed bytes, receiver state, or frame length"
            )
        report["packets"][f"q4_rank{rank}"] = dict(
            packet_hex=payload.hex(),
            frame_hex=frame_hex,
            app_bytes=len(payload),
            air_bytes=len(bytes.fromhex(frame_hex)),
            frames=1,
            receiver_f32_sha256=hashlib.sha256(
                state.astype("<f4", copy=False).tobytes()
            ).hexdigest(),
            packet_bytes_identical=True,
            receiver_f32_bit_identical=True,
        )
    (args.output / "compact-steering-wire.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(
        "Both fitted packets and their 960 coordinate FP32 receiver states round tripped exactly."
    )


def verify(directory):
    receipt = json.loads((directory / "compact-steering.json").read_text())
    details = gzip.decompress(
        (directory / "compact-steering-items.json.gz").read_bytes()
    )
    reference = gzip.decompress(
        (HERE / "receipts/reserve-outcomes.json.gz").read_bytes()
    )
    if (
        hashlib.sha256(details).hexdigest() != receipt["items_sha256"]
        or hashlib.sha256(reference).hexdigest() != receipt["reference_sha256"]
        or hashlib.sha256((HERE / "optimization-protocol.md").read_bytes()).hexdigest()
        != receipt["protocol_sha256"]
        or hashlib.sha256((HERE / "receipts/selection.json").read_bytes()).hexdigest()
        != receipt["selection_sha256"]
    ):
        raise ValueError("Input digest mismatch")
    rows = json.loads(details)
    for row, orig in zip(rows, json.loads(reference), strict=True):
        fields = {
            "source": "source",
            "target": "target",
            "foil": "foil",
            "gold": "donor_answer_id",
            "raw_matched": "mapped",
            "raw_shuffled": "shuffled",
        }
        if any(row[k] != orig[v] for k, v in fields.items()):
            raise ValueError("Original triplet or reference prediction mismatch")
    sizes = {
        f"q4_rank{r}": dict(app_bytes=12 + r // 2, air_bytes=28 + r // 2, frames=1)
        for r in (32, 128)
    }
    scores, winner = summarize(rows, sizes)
    if (
        receipt["candidate_results"] != scores
        or receipt["selected_codec"] != winner
        or receipt["n"] != len(rows)
        or receipt["raw_replay_disagreements"] != {"matched": 0, "shuffled": 0}
        or receipt["raw_matched"] != sum(r["gold"] == r["raw_matched"] for r in rows)
        or receipt["raw_shuffled"] != sum(r["gold"] == r["raw_shuffled"] for r in rows)
    ):
        raise ValueError("Compact steering verdict mismatch")
    print("Verified", len(rows), "triplets and both compression decisions:", winner)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="mode", required=True)
    check = s.add_parser("verify")
    check.add_argument("directory", type=Path)
    run_p = s.add_parser("run")
    for name in ("work", "reserve", "receiver", "wire", "output"):
        run_p.add_argument("--" + name, type=Path, required=True)
    run_p.add_argument("--threads", type=int, default=2)
    sm = s.add_parser("smoke")
    for name in ("work", "binary", "output"):
        sm.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.mode == "verify":
        verify(args.directory)
    elif args.mode == "smoke":
        smoke(args)
    else:
        run(args)
