"""Replay the decision from committed per-subject predictions without model weights."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(directory):
    selection_bytes = (directory / "selection.json").read_bytes()
    selection = json.loads(selection_bytes)
    result = json.loads((directory / "result.json").read_text())
    outcomes_bytes = gzip.decompress((directory / "outcomes.json.gz").read_bytes())
    obs = json.loads(outcomes_bytes)
    sha = lambda data: hashlib.sha256(data).hexdigest()
    require(
        sha(selection_bytes) == result["validation_lock_sha256"],
        "validation lock digest",
    )
    require(sha(outcomes_bytes) == result["outcomes_sha256"], "outcomes digest")
    require(
        sha((Path(__file__).with_name("protocol.json")).read_bytes())
        == selection["protocol_sha256"],
        "protocol digest",
    )
    cohort = obs["same_subject"]
    require(
        len({r["case"] for r in cohort}) == len(cohort) == result["test_subjects"],
        "test cohort",
    )
    scored = [
        (
            r["receiver_top"] == r["receiver_gold"],
            r["mapped_top"] == r["receiver_gold"],
            r["donor_text"] == r["gold"],
        )
        for r in cohort
    ]
    recall = result["recall"]
    for name, col in [("baseline", 0), ("mapped", 1), ("donor_text", 2)]:
        require(sum(row[col] for row in scored) == recall[name], name)
    require(sum(not a and b for a, b, _ in scored) == recall["rescued"], "rescued")
    require(sum(a and not b for a, b, _ in scored) == recall["spoiled"], "spoiled")
    swaps = obs["steering"]
    used = [r[k] for r in swaps for k in ("source", "target", "foil")]
    require(
        len(set(used)) == len(used) and set(used) <= {r["case"] for r in cohort},
        "triplet independence",
    )
    steering = result["steering"]
    require(len(swaps) == steering["triplets"], "steering count")
    for name, hits in steering["hits"].items():
        require(sum(r[name] == r["donor_answer_id"] for r in swaps) == hits, name)
    pairs = [
        (r["mapped"] == r["donor_answer_id"], r["shuffled"] == r["donor_answer_id"])
        for r in swaps
    ]
    gap = steering["mapped_vs_shuffled"]
    require(sum(a and not b for a, b in pairs) == gap["wins"], "paired wins")
    require(sum(b and not a for a, b in pairs) == gap["losses"], "paired losses")
    enough = len(swaps) >= selection["required_test_triplets"]
    passed = (
        enough
        and gap["ci95"][0] > 0
        and steering["hits"]["self_swap"] > steering["hits"]["shuffled"]
    )
    require(
        enough == steering["adequately_sized"] and passed == steering["passed"],
        "registered gate",
    )
    require(
        not (not passed and isinstance(result["quantized"], dict)), "quantization gate"
    )
    print(
        f"Verified {len(cohort)} subjects, {len(swaps)} independent triplets, uncompressed gate={passed}."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    verify(p.parse_args().directory)
