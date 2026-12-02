"""Freeze a selective policy, evaluate it once on the fresh cohort, and replay receipts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from select_route import apply_router, evaluate_router, fit_router

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def freeze(args):
    meta = read(args.scored / "run.json")
    scored = args.scored / "scored.json"
    prior = read(HERE / "receipts/result.json")
    manifest = read(args.manifest)
    if (
        meta["scored_sha256"] != digest(scored)
        or meta["rows_sha256"] != prior["test_rows_sha256"]
    ):
        raise ValueError("Unexpected development cohort or corrupted predictions")
    rows = read(scored)
    if len(rows) != 2048:
        raise ValueError("Expected the prior 2048 subject cohort as development")
    policy = fit_router(rows[:1024], rows[1024:], meta["key_air_bytes"])
    lock = dict(
        policy=policy,
        development_n=len(rows),
        dev_scores_sha256=digest(scored),
        selection_sha256=meta["alignment_sha256"],
        table_sha256=meta["codec_table_sha256"],
        fresh_rows_sha256=manifest["partitions"]["test"]["sha256"],
        fresh_manifest_sha256=digest(args.manifest),
        protocol_sha256=digest(HERE / "optimization-protocol.md"),
    )
    write(args.lock, lock)


def decide_result(lock, rows, confidence_scores):
    policy = lock["policy"]
    result = evaluate_router(policy, rows)
    actions = apply_router(policy, rows)
    # Each component is a separately measured diagnostic message. Text may fragment.
    by_size = confidence_scores["wire_by_app_size"]
    max_frames = 0
    for row, action in zip(rows, actions, strict=True):
        textlen = len(row["donor"].encode("utf-8"))
        key = action["action"].startswith("key:")
        using_offer = (
            policy["key_rule"] is not None or policy["explicit"]["mode"] == "confidence"
        )
        f = (
            by_size[str(textlen + 4)]["frames"]
            if using_offer
            else by_size[str(textlen)]["frames"]
            if action["action"] == "donor"
            else 0
        )
        if key:
            codec = action["action"][4:]
            f += (
                by_size["1"]["frames"]
                + by_size[str(confidence_scores["app_bytes"][codec])]["frames"]
            )
        max_frames = max(max_frames, f)
    result["max_selected_frames"] = max_frames
    result["latent_pilot_passed"] = bool(
        result["key_promoted"]
        and max_frames <= 3
        and all(x["ci95"][0] > 0 for x in result["paired"].values())
    )
    result["always_compact"] = {
        name: sum(r["keys"][name] == r["gold"] for r in rows)
        for name in policy["key_air_bytes"]
    }
    return result


def score(args):
    lock = read(args.lock)
    run = read(args.scored / "run.json")
    path = args.scored / "scored.json"
    if (
        run["rows_sha256"] != lock["fresh_rows_sha256"]
        or digest(path) != run["scored_sha256"]
        or run["codec_table_sha256"] != lock["table_sha256"]
        or run["alignment_sha256"] != lock["selection_sha256"]
        or run["protocol_sha256"] != lock["protocol_sha256"]
        or run["key_air_bytes"] != lock["policy"]["key_air_bytes"]
    ):
        raise ValueError("Fresh inputs or byte costs do not match frozen policy")
    rows = read(path)
    result = decide_result(lock, rows, run)
    receipt = dict(result=result, run=run, lock_sha256=digest(args.lock))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "routing-outcomes.json.gz").write_bytes(
        gzip.compress(path.read_bytes(), mtime=0)
    )
    write(args.out / "routing-result.json", receipt)


def replay(args):
    lock = read(args.lock)
    main = read(args.out / "routing-result.json")
    data = gzip.decompress((args.out / "routing-outcomes.json.gz").read_bytes())
    if (
        digest(args.lock) != main["lock_sha256"]
        or hashlib.sha256(data).hexdigest() != main["run"]["scored_sha256"]
        or digest(HERE / "optimization-protocol.md") != lock["protocol_sha256"]
    ):
        raise ValueError("Receipt digest mismatch")
    actual = decide_result(lock, json.loads(data), main["run"])
    if actual != main["result"]:
        raise ValueError("Replay differs from published result")
    print(
        f"Verified {actual['n']} fresh decisions; selected actions {actual['arms']['selected']['actions']}; latent gate {actual['latent_pilot_passed']}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "score", "replay"])
    p.add_argument("--lock", type=Path, required=True)
    for arg in ["manifest", "scored", "out"]:
        p.add_argument("--" + arg, type=Path)
    args = p.parse_args()
    {"freeze": freeze, "score": score, "replay": replay}[args.stage](args)
