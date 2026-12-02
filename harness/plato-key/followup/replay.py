"""Recompute decision counts from saved predictions without loading model weights."""

import gzip
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

HERE = Path(__file__).resolve().parent


def raw(name):
    return gzip.decompress((HERE / "receipts" / (name + ".json.gz")).read_bytes())


def check():
    assets = json.loads(raw("assets"))
    assert hashlib.sha256(raw("frames")).hexdigest() == assets["frames_sha256"]
    frames = json.loads(raw("frames"))
    assert len(frames) == 200
    for key, wire in assets["wire"].items():
        sizes = [len(bytes.fromhex(f[key])) for f in frames]
        assert (min(sizes), max(sizes), np.mean(sizes)) == (
            wire["min"],
            wire["max"],
            wire["mean"],
        )
    for arm, summary in assets["arms"].items():
        hits = [i["pred"][arm] == i["gold"] for i in assets["items"]]
        assert sum(hits) == summary["correct"]
    partial = json.loads(raw("partial"))
    assert hashlib.sha256(raw("strength")).hexdigest() == partial["lock"]
    for arm, total in partial["hits"].items():
        assert sum(i["correct"][arm] for i in partial["rows"]) == total
    base = json.loads(
        gzip.decompress(
            (HERE.parent / "receipts/routing-outcomes.json.gz").read_bytes()
        )
    )
    evidence = json.loads(raw("verifier"))
    overrides = {v["case"]: v for v in evidence["rows"]}
    assert len(overrides) == 439 and set(overrides) == {
        x["case"] for x in base if x["donor"] != x["receiver"]
    }
    gaps = []
    for x in base:
        v = overrides.get(x["case"])
        answer = x["receiver"] if v and v["decision"] == "receiver" else x["donor"]
        assert not v or answer == v["prediction"]
        gaps.append(int(answer == x["gold"]) - int(x["donor"] == x["gold"]))
    assert (gaps.count(1), gaps.count(-1)) == (2, 0)
    assert sum(x["donor"] == x["gold"] for x in base) + sum(gaps) == 99
    for n in (len(base), len(overrides)):
        p = [gaps.count(1) / n, gaps.count(-1) / n]
        draws = np.random.default_rng(277).multinomial(n, [*p, 1 - sum(p)], size=20000)
        print(
            "Verifier gain and paired bootstrap interval",
            n,
            sum(gaps) / n,
            np.quantile((draws[:, 0] - draws[:, 1]) / n, [0.025, 0.975]),
        )
    print("Assets", {k: v["correct"] for k, v in assets["arms"].items()})
    print("Verifier", Counter(v["decision"] for v in overrides.values()))
    print("Partial", partial["hits"])


if __name__ == "__main__":
    check()
