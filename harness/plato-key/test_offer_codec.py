import copy
import gzip
import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from offer_codec import ConfidenceOffer, measure_offers
from select_route import decide

HERE = Path(__file__).resolve().parent


def policy():
    return {
        "version": 1,
        "key_rule": None,
        "explicit": {"mode": "confidence", "cutoff": 0.125},
        "curves": {
            "donor": {
                "bounds": [0.25, 0.5, 1.0],
                "rates": [0.125, 0.375, 0.625, 0.875],
            },
            "receiver": {
                "bounds": [0.25, 0.5, 1.0],
                "rates": [0.25, 0.375, 0.625, 0.75],
            },
        },
    }


def margins(bounds):
    values = {0.0, 10.0}
    for bound in bounds:
        # Adjacent float64 inputs can round back to the exact FP32 boundary;
        # also test the representable FP32 values immediately below and above it.
        values.update(
            (
                bound,
                math.nextafter(bound, 0),
                math.nextafter(bound, math.inf),
                float(np.nextafter(np.float32(bound), np.float32(0))),
                float(np.nextafter(np.float32(bound), np.float32(np.inf))),
            )
        )
    return sorted(values)


class OfferCodecTests(unittest.TestCase):
    def test_all_frozen_bins_boundaries_and_answers_match_float32_wire(self):
        locked = json.loads((HERE / "receipts" / "routing-lock.json").read_text())[
            "policy"
        ]
        for p in [policy(), locked]:
            c = ConfidenceOffer(p)
            found = set()
            for dm in margins(c.donor_bounds):
                for rm in margins(c.receiver_bounds):
                    for text in ("", "Zürich", "東京"):
                        raw = struct.pack("<f", dm) + text.encode()
                        expected = decide(p, rm, struct.unpack_from("<f", raw)[0])
                        packet = c.encode(dm, text)
                        actual, answer = c.decode(packet, rm, "local")
                        self.assertEqual(actual, expected)
                        self.assertEqual(
                            answer, text if expected == "donor" else "local"
                        )
                        self.assertGreaterEqual(len(packet), 1)
                        found.add(packet[0] & 127)
            self.assertEqual(found, set(range(len(c.donor_rates))))

    def test_unused_bins_never_silent_and_tie_stays_local(self):
        c = ConfidenceOffer(policy())
        self.assertFalse(c.needs_text(0.5))  # 0.375 minus 0.25 equals cutoff.
        self.assertEqual(c.encode(0.5, "abc"), b"\x01")
        self.assertEqual(c.decode(b"\x01", 0, "local"), ("receiver", "local"))
        self.assertTrue(c.needs_text(1))
        self.assertEqual(c.encode(1, ""), b"\x82")
        self.assertEqual(c.decode(b"\x82", 0, "local"), ("donor", ""))

    def test_malformed_and_negotiation(self):
        c = ConfidenceOffer(policy())
        c.require_peer(c.policy_id)
        different = policy()
        different["explicit"]["cutoff"] = 0.13
        with self.assertRaises(ValueError):
            c.require_peer(ConfidenceOffer(different).policy_id)
        for raw in (
            b"",
            b"\x7f",
            b"\x01junk",
            b"\x81",
            b"\x02",
            b"\x82junk",
            b"\x02\xff",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                c.decode(raw, 3, "local")
        for dm in (-1, float("nan"), float("inf"), 1e40):
            with self.assertRaises(ValueError):
                c.encode(dm, "text")
        bad = policy()
        bad["key_rule"] = {"codec": "compact"}
        with self.assertRaises(ValueError):
            ConfidenceOffer(bad)
        bad = policy()
        bad["explicit"]["mode"] = "receiver"
        with self.assertRaises(ValueError):
            ConfidenceOffer(bad)

    @unittest.skipUnless(shutil.which("cc"), "C compiler required for Air loopback")
    def test_actual_air_roundtrip(self):
        c = ConfidenceOffer(policy())
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "air"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-I" + str(HERE / "../../c/include"),
                    str(HERE / "compact_steering_wire.c"),
                    str(HERE / "../../c/src/frame.c"),
                    "-o",
                    str(binary),
                ],
                check=True,
                capture_output=True,
            )
            for dm, text in [(0, "silence"), (0.8, "東京"), (2, "")]:
                raw = c.encode(dm, text)
                frame = subprocess.run(
                    [binary, "pack"], input=raw, capture_output=True, check=True
                ).stdout
                recovered = subprocess.run(
                    [binary, "unpack"], input=frame, capture_output=True, check=True
                ).stdout
                self.assertEqual(recovered, raw)
                self.assertEqual(len(frame), len(raw) + 16)

    def test_fresh_replay_if_receipt_is_available(self):
        source = HERE / "receipts/routing-outcomes.json.gz"
        if not source.exists():
            self.skipTest("Fresh scoring has not been published in this checkout")
        p = json.loads((HERE / "receipts/routing-lock.json").read_text())["policy"]
        rows = json.loads(gzip.decompress(source.read_bytes()))
        before = copy.deepcopy(p)
        summary = measure_offers(p, rows)
        self.assertEqual(summary["n"], len(rows))
        self.assertEqual(summary["action_mismatches"], 0)
        self.assertEqual(summary["prediction_mismatches"], 0)
        self.assertGreater(summary["saved_air_bytes"], 0)
        self.assertEqual(p, before)


if __name__ == "__main__":
    unittest.main()
