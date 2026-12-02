"""Replay a fleet snapshot through native Air framing and enumerate erasures."""

import argparse
import gzip
import itertools
import json
import math
from pathlib import Path
import random
import subprocess

from asset_codec import decode, encode

HERE = Path(__file__).resolve().parent


def receipt(name):
    return json.loads(
        gzip.decompress((HERE / "receipts" / (name + ".json.gz")).read_bytes())
    )


def verify(fleet, frame):
    def call(args, data, success=True):
        p = subprocess.run(args, input=data, capture_output=True)
        assert (p.returncode == 0) == success and (success or not p.stdout)
        return p.stdout

    records = []
    for packet in receipt("frames"):
        fields = (
            call([frame, "unpack"], bytes.fromhex(packet["text"])).decode().split("|")
        )
        records.append(encode(*fields))
    expected = b"".join(sorted(records))
    random.Random(277).shuffle(records)
    pack = [fleet, "pack", "277"]
    unpack = [fleet, "unpack", "277"]
    wire = call(pack, b"".join(records))
    parts = [wire[i : i + 66] for i in range(0, len(wire), 66)]
    assert len(parts) == 4 and all(len(p) == 66 for p in parts)
    for order in itertools.permutations(parts, 3):
        assert call(unpack, b"".join(order)) == expected
    for pair in itertools.combinations(parts, 2):
        call(unpack, b"".join(pair), False)
    for i in range(4):
        bad = bytearray(parts[i])
        bad[20] ^= 1
        assert call(unpack, b"".join(parts[:i] + [bad] + parts[i + 1 :])) == expected
    assert call(unpack, wire + parts[1]) == expected
    call([fleet, "unpack", "278"], wire, False)
    call(pack, b"".join([records[0]] + records[:-1]), False)
    call(unpack, wire[:-1], False)
    changed = bytearray(expected)
    changed[1] ^= 1
    other = call(pack, changed)
    call(unpack, wire + other[:66], False)
    call(unpack, other[:66] + wire[66:], False)
    # Score queries against the decoded snapshot and the original public catalog.
    from disconnected import assets, catalog_entry

    catalog = {a["uid"]: catalog_entry(a) for a in assets()}
    decoded = call(unpack, wire)
    for i in range(0, len(decoded), 2):
        uid, site, p, t, v = decode(decoded[i : i + 2])
        assert site == catalog[uid]["site"]
        catalog[uid].update(pressure=p, temperature=t, valve=v)
    hits = sum(
        catalog[r["uid"]][r["field"]] == r["gold"] for r in receipt("assets")["items"]
    )
    assert hits == 800
    # Fixed layout only. Header and frame lengths do not encode observations.
    candidates = {n: 16 * n + math.ceil(150 * n / (n - 1)) for n in range(2, 18)}
    assert (
        min(candidates.values()) == len(wire) == 264
    )  # n >= 18 already costs 288 in framing
    plain = call([frame, "pack"], b"".join(p[12:62] for p in parts[:3]))
    assert len(plain) == 166
    return dict(
        questions_correct=hits,
        assets=200,
        plain_bytes=len(plain),
        repeated_bytes=2 * len(plain),
        protected_bytes=len(wire),
        surviving_orders=24,
        double_losses_rejected=6,
        fixed_layout_lower_bound=min(candidates.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fleet")
    p.add_argument("frame")
    print(json.dumps(verify(**vars(p.parse_args())), indent=2))
