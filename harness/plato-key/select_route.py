"""Fit and replay a routing policy using only information available before a key request.

A bare receiver is free on the link. Direct text is one ordinary Air message.
Policies consulting both margins first receive the sender's text and float32
margin. Requesting a key adds a one-byte request frame and the framed key.
"""

from bisect import bisect_left
from collections import Counter
from math import ceil, isfinite
from unicodedata import normalize

import numpy as np

HEADER = 16
FRAME_PAYLOAD = 211
KEY_REQUEST_BYTES = HEADER + 1
QUANTILES = (0.10, 0.25, 0.50, 0.75, 1.0)


def _air_size(n):
    return n + HEADER * max(1, ceil(n / FRAME_PAYLOAD))


def _text_costs(row):
    n = len(row["donor"].encode("utf-8"))
    bare = int(row.get("text_air_bytes", _air_size(n)))
    return bare, bare + _air_size(n + 4) - _air_size(n)


def _subjects(rows):
    result = {normalize("NFKC", row["subject"]).strip().casefold() for row in rows}
    if not rows or len(result) != len(rows) or "" in result:
        raise ValueError("Each split requires one row per unique nonempty subject")
    return result


def _check(rows, costs):
    for row in rows:
        if any(
            not isfinite(row[k]) or row[k] < 0
            for k in ("receiver_margin", "donor_margin")
        ):
            raise ValueError(
                "Expected finite nonnegative top one versus top two margins"
            )
        if not all(isinstance(row[k], str) for k in ("gold", "receiver", "donor")):
            raise ValueError("Predictions and gold must share a string representation")
        if any(not isinstance(row["keys"].get(name), str) for name in costs):
            raise ValueError("Missing offline prediction for a candidate codec")


def _calibrate(rows, side):
    """Monotone accuracy lookup from disjoint quantile bins, using the fit set only."""
    margins = np.asarray([r[f"{side}_margin"] for r in rows])
    correct = np.asarray([r[side] == r["gold"] for r in rows], dtype=float)
    cuts = np.unique(np.quantile(margins, np.arange(1, 8) / 8)).tolist()
    groups = np.searchsorted(cuts, margins, side="left")
    groups_present = np.unique(groups)
    # Empty interpolation bins collapse onto the nearest populated interval.
    bounds = [float(margins[groups == k].max()) for k in groups_present[:-1]]
    prior = correct.mean()
    blocks = []
    for k in groups_present:
        values = correct[groups == k]
        blocks.append([1, values.sum() + 8 * prior, len(values) + 8])
        while len(blocks) > 1:
            previous, last = blocks[-2:]
            if previous[1] / previous[2] <= last[1] / last[2]:
                break
            blocks[-2:] = [[a + b for a, b in zip(previous, last)]]
    rates = [
        float(hits / total) for length, hits, total in blocks for _ in range(length)
    ]
    return {"bounds": bounds, "rates": rates}


def _prob(curve, margin):
    return curve["rates"][bisect_left(curve["bounds"], margin)]


def _features(rows, curves):
    r = np.asarray([row["receiver_margin"] for row in rows])
    d = np.asarray([row["donor_margin"] for row in rows])
    gap = np.asarray([_prob(curves["donor"], x) for x in d]) - np.asarray(
        [_prob(curves["receiver"], x) for x in r]
    )
    return r, d, gap


def _donor_mask(explicit, gap):
    if explicit["mode"] == "confidence":
        return gap > explicit["cutoff"]
    return np.full(len(gap), explicit["mode"] == "donor", dtype=bool)


def _fit_explicit(rows, gap):
    local = np.asarray([row["receiver"] == row["gold"] for row in rows])
    donor = np.asarray([row["donor"] == row["gold"] for row in rows])
    cutoffs = sorted({0.0, *gap.tolist()})

    def score(threshold):
        choose = gap > threshold
        return np.where(choose, donor, local).sum(), -abs(threshold), threshold

    return {"mode": "confidence", "cutoff": float(max(cutoffs, key=score))}


def _fit_key(rows, features, base, costs):
    rm, dm, gap = features
    choose_donor = _donor_mask(base, gap)
    local = np.asarray([r["receiver"] == r["gold"] for r in rows])
    donor = np.asarray([r["donor"] == r["gold"] for r in rows])
    base_correct = np.where(choose_donor, donor, local)
    receiver_cuts = np.unique(np.quantile(rm, QUANTILES))
    donor_cuts = np.unique(np.quantile(dm, QUANTILES))
    min_pulls = max(8, ceil(0.02 * len(rows)))
    best = None
    best_score = (0, 0)
    for name in sorted(costs):
        correct = np.asarray([r["keys"][name] == r["gold"] for r in rows])
        diff = correct.astype(int) - base_correct
        for rc in receiver_cuts:
            for dc in donor_cuts:
                pull = (rm <= rc) & (dm <= dc)
                n = int(pull.sum())
                if n < min_pulls:
                    continue
                gain = int(diff[pull].sum())
                score = gain, -n * (KEY_REQUEST_BYTES + costs[name])
                if score > best_score:
                    best_score = score
                    best = {
                        "codec": name,
                        "receiver_max": float(rc),
                        "donor_max": float(dc),
                    }
    return best


def _select(row, curves, base, key_rule):
    rm, dm = row["receiver_margin"], row["donor_margin"]
    if key_rule and rm <= key_rule["receiver_max"] and dm <= key_rule["donor_max"]:
        return "key:" + key_rule["codec"]
    if base["mode"] != "confidence":
        return base["mode"]
    gap = _prob(curves["donor"], dm) - _prob(curves["receiver"], rm)
    return "donor" if gap > base["cutoff"] else "receiver"


def decide(policy, receiver_margin, donor_margin):
    """Choose an action before obtaining any key, mapped prediction or gold label."""
    if any(not isfinite(x) or x < 0 for x in (receiver_margin, donor_margin)):
        return "receiver"
    return _select(
        {"receiver_margin": receiver_margin, "donor_margin": donor_margin},
        policy["curves"],
        policy["explicit"],
        policy["key_rule"],
    )


def _apply(rows, curves, base, rule, costs):
    uses_offer = rule is not None or base["mode"] == "confidence"
    output = []
    for row in rows:
        action = _select(row, curves, base, rule)
        bare, offer = _text_costs(row)
        key_bytes = request = 0
        if action.startswith("key:"):
            name = action[4:]
            prediction = row["keys"][name]
            key_bytes = costs[name]
            request = KEY_REQUEST_BYTES
        else:
            prediction = row[action]
        explicit_bytes = offer if uses_offer else bare if action == "donor" else 0
        output.append(
            dict(
                subject=row["subject"],
                action=action,
                prediction=prediction,
                correct=prediction == row["gold"],
                explicit_air_bytes=explicit_bytes,
                request_air_bytes=request,
                key_air_bytes=key_bytes,
                air_bytes=explicit_bytes + request + key_bytes,
            )
        )
    return output


def _summary(items):
    n = len(items)
    total = sum(r["air_bytes"] for r in items)
    correct = sum(r["correct"] for r in items)
    return dict(
        n=n,
        correct=correct,
        accuracy=correct / n,
        actions=dict(sorted(Counter(r["action"] for r in items).items())),
        air_bytes=total,
        mean_air_bytes=total / n,
        explicit_air_bytes=sum(r["explicit_air_bytes"] for r in items),
        request_air_bytes=sum(r["request_air_bytes"] for r in items),
        key_air_bytes=sum(r["key_air_bytes"] for r in items),
    )


def fit_router(fit_rows, validation_rows, key_air_bytes):
    """Learn on fit, select by validation hits then bytes, and freeze a JSON policy."""
    if _subjects(fit_rows) & _subjects(validation_rows):
        raise ValueError("Fit and validation subjects overlap")
    costs = {name: int(value) for name, value in key_air_bytes.items()}
    if any(n <= 0 or n != key_air_bytes[name] for name, n in costs.items()):
        raise ValueError(
            "Each codec requires its positive measured Air frame byte count"
        )
    for rows in [fit_rows, validation_rows]:
        _check(rows, costs)
    curves = {side: _calibrate(fit_rows, side) for side in ("receiver", "donor")}
    features = _features(fit_rows, curves)
    confidence = _fit_explicit(fit_rows, features[2])
    baselines = [{"mode": "receiver"}, {"mode": "donor"}, confidence]
    candidates = {}
    valid = {}
    for base in baselines:
        mode = base["mode"]
        candidates[mode] = _fit_key(fit_rows, features, base, costs)
        valid[mode] = _summary(_apply(validation_rows, curves, base, None, costs))

    def baseline_score(base):
        summary = valid[base["mode"]]
        return summary["correct"], -summary["air_bytes"]

    explicit = max(baselines, key=baseline_score)
    best = candidates[explicit["mode"]]
    valid["key_candidate"] = _summary(
        _apply(validation_rows, curves, explicit, best, costs)
    )
    admitted = valid["key_candidate"]["correct"] > valid[explicit["mode"]]["correct"]
    return dict(
        version=1,
        curves=curves,
        confidence=confidence,
        explicit=explicit,
        key_candidate=best,
        key_rule=best if admitted else None,
        key_air_bytes=costs,
        fit_n=len(fit_rows),
        validation_n=len(validation_rows),
        validation=valid,
    )


def apply_router(policy, rows, arm="selected"):
    """Replay the selected policy or an explicit comparator, returning one record per item."""
    base, rule = policy["explicit"], None
    if arm == "selected":
        rule = policy["key_rule"]
    elif arm == "key_candidate":
        rule = policy["key_candidate"]
    elif arm in ("receiver", "donor"):
        base = {"mode": arm}
    elif arm == "confidence":
        base = policy["confidence"]
    elif arm != "explicit":
        raise ValueError(f"Unknown benchmark arm: {arm}")
    return _apply(rows, policy["curves"], base, rule, policy["key_air_bytes"])


def _paired(a, b):
    wins = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    losses = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    n = len(a)
    probabilities = [wins / n, losses / n, (n - wins - losses) / n]
    samples = np.random.default_rng(277).multinomial(n, probabilities, size=20000)
    bounds = np.quantile((samples[:, 0] - samples[:, 1]) / n, [0.025, 0.975])
    return dict(
        n=n,
        wins=wins,
        losses=losses,
        difference=(wins - losses) / n,
        ci95=bounds.tolist(),
    )


def evaluate_router(policy, rows, key_air_bytes=None):
    """Report each locked arm, its Air spend, and paired contrasts to explicit delivery."""
    _subjects(rows)
    if key_air_bytes is not None and key_air_bytes != policy["key_air_bytes"]:
        raise ValueError("Transport costs differ from the frozen policy")
    _check(rows, policy["key_air_bytes"])
    names = ("receiver", "donor", "confidence", "explicit", "selected", "key_candidate")
    outputs = {arm: apply_router(policy, rows, arm) for arm in names}
    paired = {
        f"vs_{name}": _paired(outputs["selected"], outputs[name])
        for name in ("explicit", "receiver", "donor")
    }
    return dict(
        n=len(rows),
        arms={k: _summary(v) for k, v in outputs.items()},
        paired=paired,
        key_promoted=policy["key_rule"] is not None,
    )
