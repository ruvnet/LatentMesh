"""Fit on train, select and lock on validation, then evaluate one sealed holdout."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import struct
import subprocess
from time import perf_counter

import numpy as np
from scipy.linalg import svd
from transformers import AutoTokenizer

from capture import HERE, PROTOCOL, Runner, atomic_npz, digest, order, verify_model


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inputs(work, split):
    path = work / f"{split}.json"
    rows = json.loads(path.read_text())
    data = {}
    for role in ("donor", "receiver"):
        with np.load(work / f"{split}-{role}.npz") as f:
            if (
                str(f["rows_sha256"]) != digest(path)
                or str(f["role"]) != role
                or str(f["revision"]) != PROTOCOL["models"][role]["revision"]
                or str(f["protocol_sha256"]) != digest(HERE / "protocol.json")
            ):
                raise ValueError(f"Stale capture: {split}/{role}")
            data[role] = dict(f)
    d, r = (data[k]["top"] == [row[k]["gold"] for row in rows] for k in data)
    return rows, data, d, r


def triplets(rows, eligible):
    # Use each subject exactly once. Rotate roles deterministically. Every foil
    # is a genuine, mutually recalled key for a different answer and relation-matched.
    buckets = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(eligible):
        row = rows[i]
        buckets[row["relation"]][row["answer"]].append(int(i))
    triples = []
    for groups in buckets.values():
        while len(groups) >= 3:
            largest = sorted(groups, key=lambda a: (-len(groups[a]), a))[:3]
            triple = [groups[a].pop() for a in largest]
            triple.sort(key=lambda i: order("role:" + str(rows[i]["case"])))
            triples.append(triple)
            for a in largest:
                if not groups[a]:
                    del groups[a]
    return np.asarray(triples, dtype=int).reshape(-1, 3)


def fit(x, y):
    mx, my = x.mean(axis=0), y.mean(axis=0)
    a, b = x - mx, y - my
    if len(a) < 3 or np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        raise ValueError("Insufficient varied training keys")
    # Row-vector convention. Includes the SVD library's orthogonal completion
    # when training support does not identify all dimensions.
    u, _, vt = svd(a.T @ b, full_matrices=False, check_finite=True)
    return dict(
        mx=mx, my=my, rotation=u @ vt, scale=np.linalg.norm(b) / np.linalg.norm(a)
    )


def transform(x, mapping):
    return ((x - mapping["mx"]) @ mapping["rotation"]) * mapping["scale"] + mapping[
        "my"
    ]


def paired(a, b):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if not len(a):
        return dict(n=0, wins=0, losses=0, difference=None, ci95=[None, None])
    diff = a - b
    wins, losses = int((diff == 1).sum()), int((diff == -1).sum())
    rng = np.random.default_rng(PROTOCOL["seed"])
    # Multinomial sampling is exactly an item bootstrap of these paired categories.
    counts = rng.multinomial(
        len(a),
        [wins / len(a), losses / len(a), (len(a) - wins - losses) / len(a)],
        size=20000,
    )
    ci = np.quantile((counts[:, 0] - counts[:, 1]) / len(a), [0.025, 0.975])
    return dict(
        n=len(a),
        wins=wins,
        losses=losses,
        difference=float(diff.mean()),
        ci95=ci.tolist(),
    )


def power_target(contrast):
    if contrast["n"] == 0:
        return None
    discordance = (contrast["wins"] + contrast["losses"]) / contrast["n"]
    return math.ceil(
        (1.96 + 0.842) ** 2 * max(0.10, discordance) / PROTOCOL["minimum_effect"] ** 2
    )


def predict(runner, rows, layer, keys, batch):
    predictions, times = [], []
    for start in range(0, len(rows), batch):
        tick = perf_counter()
        pred, _ = runner.run(
            rows[start : start + batch], injection=(layer, keys[start : start + batch])
        )
        times.append(perf_counter() - tick)
        predictions.extend(pred.tolist())
    return np.asarray(predictions, dtype=int), times


def keyset(data, role, layer):
    return data[role][str(layer)]


def val(args, runner):
    rows_t, train, dt, rt = inputs(args.work, "train")
    rows, data, dv, rv = inputs(args.work, "validation")
    ids = triplets(rows, dv & rv)
    if not len(ids):
        raise ValueError("No disjoint eligible validation triplets")
    s, t, f = ids.T
    target_rows = [rows[i] for i in t]
    gold = np.array([rows[i]["receiver"]["gold"] for i in s])
    candidates, best = [], None
    for dl in PROTOCOL["models"]["donor"]["layers"]:
        for rl in PROTOCOL["models"]["receiver"]["layers"]:
            mapping = fit(
                keyset(train, "donor", dl)[dt & rt],
                keyset(train, "receiver", rl)[dt & rt],
            )
            mapped = transform(keyset(data, "donor", dl), mapping)
            out, _ = predict(runner, target_rows, rl, mapped[s], args.batch)
            score = int((out == gold).sum())
            candidates.append(dict(donor_layer=dl, receiver_layer=rl, hits=score))
            if best is None or score > best[0]:
                best = score, dl, rl, mapping, out
    _, dl, rl, mapping, out = best
    foil, _ = predict(
        runner,
        target_rows,
        rl,
        transform(keyset(data, "donor", dl)[f], mapping),
        args.batch,
    )
    gap = paired(out == gold, foil == gold)
    atomic_npz(args.work / "map.npz", **mapping)
    lock = dict(
        protocol_sha256=digest(HERE / "protocol.json"),
        train_subjects=len(rows_t),
        train_joint_known=int((dt & rt).sum()),
        validation_subjects=len(rows),
        validation_joint_known=int((dv & rv).sum()),
        validation_triplets=len(ids),
        train_rows_sha256=digest(args.work / "train.json"),
        validation_rows_sha256=digest(args.work / "validation.json"),
        chosen=[dl, rl],
        candidates=candidates,
        validation_mapped_vs_shuffled=gap,
        required_test_triplets=power_target(gap),
        map_sha256=digest(args.work / "map.npz"),
    )
    mechanical_rows = rows[: min(args.batch, len(rows))]
    untouched, original = runner.run(mechanical_rows, capture=(rl,))
    reinjected, _ = runner.run(mechanical_rows, injection=(rl, original[rl]))
    if not np.array_equal(untouched, reinjected):
        raise ValueError("Same-token identity replacement changed greedy answers")
    lock["identity_control_items"] = len(mechanical_rows)
    lock["donor_width"], lock["receiver_width"] = mapping["rotation"].shape
    write_json(args.work / "selection.json", lock)
    print(json.dumps(lock), flush=True)


def reduced_fit(x, y, dim=256):
    if min(len(x) - 1, x.shape[1], y.shape[1]) < dim:
        raise ValueError("Insufficient training support for requested rank")
    mx, my = x.mean(0), y.mean(0)
    _, sx, vx = svd(x - mx, full_matrices=False)
    _, sy, vy = svd(y - my, full_matrices=False)
    for singular, shape in [(sx, x.shape), (sy, y.shape)]:
        if singular[dim - 1] <= singular[0] * max(shape) * np.finfo(x.dtype).eps:
            raise ValueError("Numerical rank below requested dimension")
    dx, dy = vx[:dim].T, vy[:dim].T
    low = fit((x - mx) @ dx, (y - my) @ dy)
    return mx, my, dx, dy, low


def pack(values):
    scale = float(np.max(np.abs(values))) / 7 or 1.0
    q = np.rint(values / scale).clip(-7, 7).astype(np.int8).view(np.uint8) & 15
    return struct.pack("<f", scale) + (q[::2] | (q[1::2] << 4)).tobytes()


def unpack(packet):
    (scale,) = struct.unpack("<f", packet[:4])
    raw = np.frombuffer(packet[4:], dtype=np.uint8)
    nibbles = np.stack((raw & 15, raw >> 4), axis=1).flatten().astype(np.int8)
    nibbles[nibbles >= 8] -= 16
    return nibbles.astype(np.float32) * scale


def wire(binary, lengths):
    sizes = sorted(set(int(n) for n in lengths))
    # Air frame length is content independent. The executable encodes and
    # decodes real frames in process; device protobuf and PHY are out of scope.
    result = subprocess.run(
        [binary],
        input="".join(f"{n}\n" for n in sizes),
        text=True,
        capture_output=True,
        check=True,
    )
    return {
        str(n): dict(frames=k, air_bytes=b)
        for n, k, b in (map(int, line.split()) for line in result.stdout.splitlines())
    }


def score_steering(
    runner, rows, ids, keys, receiver_keys, native_top, rl, required, batch
):
    s, t, f = ids.T
    targets = [rows[i] for i in t]
    gold = np.array([rows[i]["receiver"]["gold"] for i in s])
    noise = (
        np.random.default_rng(PROTOCOL["seed"])
        .normal(size=keys[s].shape)
        .astype(np.float32)
    )
    noise *= np.linalg.norm(keys[s], axis=1, keepdims=True) / np.linalg.norm(
        noise, axis=1, keepdims=True
    )
    outs = dict(untouched=native_top[t])
    for name, values in dict(
        mapped=keys[s],
        shuffled=keys[f],
        self_swap=receiver_keys[s],
        random=noise,
    ).items():
        outs[name], _ = predict(runner, targets, rl, values, batch)
    primary = paired(outs["mapped"] == gold, outs["shuffled"] == gold)
    self_check = paired(outs["self_swap"] == gold, outs["shuffled"] == gold)
    enough = required is not None and len(ids) >= required
    passed = bool(enough and primary["ci95"][0] > 0 and self_check["difference"] > 0)
    swaps = [
        dict(
            source=rows[i]["case"],
            target=rows[j]["case"],
            foil=rows[k]["case"],
            donor_answer_id=int(gold[idx]),
            **{n: int(v[idx]) for n, v in outs.items()},
        )
        for idx, (i, j, k) in enumerate(ids)
    ]
    summary = dict(
        triplets=len(ids),
        required=required,
        hits={n: int((v == gold).sum()) for n, v in outs.items()},
        mapped_vs_shuffled=primary,
        self_vs_shuffled=self_check,
        passed=passed,
        adequately_sized=bool(enough),
    )
    return summary, swaps


def evaluate(args, runner):
    lock = json.loads((args.work / "selection.json").read_text())
    if lock["protocol_sha256"] != digest(HERE / "protocol.json") or lock[
        "map_sha256"
    ] != digest(args.work / "map.npz"):
        raise ValueError("Selection or map no longer matches the lock")
    mapping = dict(np.load(args.work / "map.npz"))
    dl, rl = lock["chosen"]
    rows, data, donor_ok, rec_ok = inputs(args.work, "test")
    ids = triplets(rows, donor_ok & rec_ok)
    keys = transform(keyset(data, "donor", dl), mapping)
    steering, swaps = score_steering(
        runner,
        rows,
        ids,
        keys,
        keyset(data, "receiver", rl),
        data["receiver"]["top"],
        rl,
        lock["required_test_triplets"],
        args.batch,
    )
    passed = steering["passed"]
    raw, elapsed = predict(runner, rows, rl, keys, args.batch)
    rec_gold = np.array([r["receiver"]["gold"] for r in rows])
    outcome = raw == rec_gold
    tokenizer = AutoTokenizer.from_pretrained(args.donor, local_files_only=True)
    text = [tokenizer.decode([int(i)]).strip() for i in data["donor"]["top"]]
    sizes = [len(a.encode()) for a in text]
    direct = np.array([a == row["answer"] for a, row in zip(text, rows)])
    records = [
        dict(
            case=r["case"],
            gold=r["answer"],
            donor_text=a,
            receiver_top=int(b),
            receiver_gold=int(g),
            mapped_top=int(m),
            donor_correct=bool(d),
        )
        for r, a, b, g, m, d in zip(
            rows, text, data["receiver"]["top"], rec_gold, raw, donor_ok
        )
    ]
    receipt = dict(
        test_subjects=len(rows),
        test_joint_known=int((donor_ok & rec_ok).sum()),
        test_rows_sha256=digest(args.work / "test.json"),
        validation_lock_sha256=digest(args.work / "selection.json"),
        steering=steering,
        recall=dict(
            baseline=int(rec_ok.sum()),
            donor_text=int(direct.sum()),
            mapped=int(outcome.sum()),
            recipients_initially_wrong=int((~rec_ok).sum()),
            rescued=int((~rec_ok & outcome).sum()),
            spoiled=int((rec_ok & ~outcome).sum()),
            donor_known_receiver_misses=int((donor_ok & ~rec_ok).sum()),
            rescued_donor_known=int((donor_ok & ~rec_ok & outcome).sum()),
            mapped_vs_direct_text=paired(outcome, direct),
            mapped_vs_baseline=paired(outcome, rec_ok),
        ),
        performance=dict(
            batch=args.batch,
            threads=args.threads,
            precision="float32",
            receiver_injected_batch_p95_ms=float(np.quantile(elapsed, 0.95) * 1000),
            receiver_injected_wall_s=sum(elapsed),
            cpu_only=True,
        ),
        transport=dict(
            layer="unsigned diagnostic Air frame; excludes device protobuf and radio PHY",
            text_app_bytes_p50=float(np.median(sizes)),
            text_app_bytes_max=max(sizes),
            donor_fp32_bytes=keyset(data, "donor", dl).shape[1] * 4,
        ),
        quantized="skipped: uncompressed gate did not pass",
        runtime_pilot=False,
    )
    # A warmed serial latency measurement is separate from batched throughput.
    runner.run(rows[:1], injection=(rl, keys[:1]))
    _, single = predict(runner, rows[:32], rl, keys[:32], 1)
    receipt["performance"].update(
        single_query_samples=len(single),
        receiver_injected_single_p95_ms=float(np.quantile(single, 0.95) * 1000),
    )
    payload_sizes = set(sizes) | {receipt["transport"]["donor_fp32_bytes"]}
    if passed:
        _, train, dt, rt = inputs(args.work, "train")
        try:
            mx, my, dx, dy, low = reduced_fit(
                keyset(train, "donor", dl)[dt & rt],
                keyset(train, "receiver", rl)[dt & rt],
            )
        except ValueError as e:
            receipt["quantized"] = "skipped: " + str(e)
        else:
            # Send donor PCA coordinates. Receiver dequantizes and applies the learned map.
            packets = [pack(v) for v in (keyset(data, "donor", dl) - mx) @ dx]
            qkeys = transform(np.array([unpack(p) for p in packets]), low) @ dy.T + my
            qpred, qt = predict(runner, rows, rl, qkeys, args.batch)
            qok = qpred == rec_gold
            cap = len(packets[0])
            # An oversize explicit message falls back to the receiver's native answer.
            bounded = np.where(np.array(sizes) <= cap, direct, rec_ok)
            vs_text, vs_empty = paired(qok, bounded), paired(qok, rec_ok)
            receipt["quantized"] = dict(
                correct=int(qok.sum()),
                bytes=cap,
                vs_direct=vs_text,
                vs_empty=vs_empty,
                batch_p95_ms=float(np.quantile(qt, 0.95) * 1000),
            )
            # Additional explicit formats and an independent deployment mix still need evaluation.
            receipt["quantized"]["beats_measured_baselines"] = (
                min(vs_text["ci95"][0], vs_empty["ci95"][0]) > 0
            )
            payload_sizes.add(cap)
            for record, pred in zip(records, qpred):
                record["q4_top"] = int(pred)
    receipt["transport"]["measured_by_payload_size"] = wire(
        args.wire.resolve(), payload_sizes
    )
    write_json(args.work / "outcomes.json", dict(same_subject=records, steering=swaps))
    receipt["outcomes_sha256"] = digest(args.work / "outcomes.json")
    write_json(args.work / "result.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "evaluate"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--receiver", type=Path, required=True)
    p.add_argument("--donor", type=Path)
    p.add_argument("--wire", type=Path)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    verify_model("receiver", args.receiver)
    if args.stage == "evaluate":
        verify_model("donor", args.donor)
    runner = Runner("receiver", args.receiver, args.threads)
    (val if args.stage == "select" else evaluate)(args, runner)
