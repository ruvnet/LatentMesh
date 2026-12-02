"""Exhaustively verify the codebook and replay the previously transmitted assets."""

import argparse
import gzip
import itertools
import json
from pathlib import Path
import subprocess

from asset_codec import COUNT, PRESSURE, TEMPERATURE, VALVE, decode, encode

HERE = Path(__file__).resolve().parent


def run(binary):
    def wire(action, data):
        return subprocess.run(
            [binary, action], input=data, capture_output=True, check=True
        ).stdout

    words = set()
    for slot, p, t, v in itertools.product(range(COUNT), PRESSURE, TEMPERATURE, VALVE):
        site = ("North", "South")[slot % 2]
        record = (f"{site[0]}{slot // 2 + 1:03}", site, p, t, v)
        payload = encode(*record)
        assert decode(payload) == record
        words.add(payload)
    assert len(words) == 12800
    for value in range(65536):
        word = value.to_bytes(2, "big")
        if word not in words:
            try:
                decode(word)
            except ValueError:
                continue
            raise AssertionError("Unassigned word decoded")

    def receipt(name):
        return json.loads(
            gzip.decompress((HERE / "receipts" / (name + ".json.gz")).read_bytes())
        )

    # Same public catalog and random generator as the original disconnected trial.
    from disconnected import assets, catalog_entry

    catalog = {a["uid"]: catalog_entry(a) for a in assets()}
    reports = {}
    old_bytes = new_bytes = 0
    for prior in receipt("frames"):
        old = bytes.fromhex(prior["text"])
        record = wire("unpack", old).decode().split("|")
        frame = wire("pack", encode(*record))
        assert len(frame) == 18
        uid, site, pressure, temperature, valve = decode(wire("unpack", frame))
        assert catalog[uid]["site"] == site and uid not in reports
        reports[uid] = dict(
            catalog[uid], pressure=pressure, temperature=temperature, valve=valve
        )
        old_bytes += len(old)
        new_bytes += len(frame)
    items = receipt("assets")["items"]
    hits = sum(reports[i["uid"]][i["field"]] == i["gold"] for i in items)
    assert hits == len(items) == 800 and len(reports) == COUNT
    return dict(
        states=len(words),
        rejected_words=65536 - len(words),
        hits=hits,
        questions=len(items),
        frames=len(reports),
        original_bytes=old_bytes,
        compact_bytes=new_bytes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wire", type=Path)
    print(json.dumps(run(parser.parse_args().wire.resolve()), indent=2))
