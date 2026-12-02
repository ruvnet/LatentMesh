"""Independent preregistered steering test using untouched CounterFact subjects."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from capture import HERE, PROTOCOL, Runner, atomic_npz, digest, key, verify_model
from experiment import score_steering, transform, triplets, write_json


def screen(runner, rows, layer, batch):
    # Sorting by token count reduces CPU padding overhead. Restore original order.
    ordered = sorted(range(len(rows)), key=lambda i: len(rows[i][runner.role]["ids"]))
    top = np.empty(len(rows), dtype=np.int64)
    states = np.empty((len(rows), runner.model.config.hidden_size), dtype=np.float32)
    start = perf_counter()
    for i in range(0, len(rows), batch):
        idx = ordered[i : i + batch]
        top[idx], block = runner.run([rows[j] for j in idx], capture=(layer,))
        states[idx] = block[layer]
        if i and i % (batch * 40) == 0:
            print(runner.role, i, "of", len(rows), flush=True)
    return top, states, perf_counter() - start


def main(args):
    lock_path = args.work / "selection.json"
    lock = json.loads(lock_path.read_text())
    if lock["protocol_sha256"] != digest(HERE / "protocol.json") or lock[
        "map_sha256"
    ] != digest(args.work / "map.npz"):
        raise ValueError("Frozen primary map or configuration mismatch")
    reserve_path = args.reserve / "reserve.json"
    all_rows = json.loads(reserve_path.read_text())
    used = set()
    for split in PROTOCOL["candidate_caps"]:
        original = args.work / f"{split}.json"
        if digest(original) != digest(args.reserve / f"{split}.json"):
            raise ValueError("Regenerated subject split differs from primary")
        used.update(key(r["subject"]) for r in json.loads(original.read_text()))
    subjects = {key(r["subject"]) for r in all_rows}
    if len(subjects) != len(all_rows) or len(all_rows) != 11910 or subjects & used:
        raise ValueError("Secondary subject cohort does not match registration")
    dl, rl = lock["chosen"]
    donor_file = args.reserve / "eligible-donor.npz"
    if args.stage == "screen":
        verify_model("donor", args.donor)
        runner = Runner("donor", args.donor, args.threads)
        top, states, elapsed = screen(runner, all_rows, dl, args.batch)
        idx = np.flatnonzero(top == [r["donor"]["gold"] for r in all_rows])
        atomic_npz(
            donor_file,
            idx=idx,
            states=states[idx],
            seconds=elapsed,
            lock_sha=digest(lock_path),
            input_sha=digest(reserve_path),
        )
        print("Reserve donor-known subjects:", len(idx), flush=True)
        return
    with np.load(donor_file) as f:
        if str(f["lock_sha"]) != digest(lock_path) or str(f["input_sha"]) != digest(
            reserve_path
        ):
            raise ValueError("Stale reserve donor capture")
        rows = [all_rows[i] for i in f["idx"]]
        keys = transform(f["states"], dict(np.load(args.work / "map.npz")))
        donor_s = float(f["seconds"])
    verify_model("receiver", args.receiver)
    runner = Runner("receiver", args.receiver, args.threads)
    top, states, elapsed = screen(runner, rows, rl, args.batch)
    known = top == [r["receiver"]["gold"] for r in rows]
    ids = triplets(rows, known)
    scores, swaps = score_steering(
        runner,
        rows,
        ids,
        keys,
        states,
        top,
        rl,
        lock["required_test_triplets"],
        args.batch,
    )
    write_json(args.reserve / "reserve-outcomes.json", swaps)
    result = dict(
        subjects=len(all_rows),
        donor_known=len(rows),
        joint_known=int(known.sum()),
        steering=scores,
        donor_screen_seconds=donor_s,
        receiver_screen_seconds=elapsed,
        batch=args.batch,
        threads=args.threads,
        lock_sha256=digest(lock_path),
        protocol_sha256=digest(HERE / "reserve-protocol.md"),
        rows_sha256=digest(reserve_path),
        outcomes_sha256=digest(args.reserve / "reserve-outcomes.json"),
    )
    write_json(args.reserve / "reserve-result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["screen", "score"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--reserve", type=Path, required=True)
    p.add_argument("--donor", type=Path)
    p.add_argument("--receiver", type=Path)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--threads", type=int, default=5)
    main(p.parse_args())
