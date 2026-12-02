import tempfile
import unittest
from pathlib import Path
import struct

import numpy as np

from compact_key import CompactBasis


class TestCompactKey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(277)
        cls.mapping = dict(
            mx=np.zeros(16, dtype=np.float32),
            my=np.arange(24, dtype=np.float32),
            rotation=rng.normal(size=(16, 24)).astype(np.float32),
            scale=0.3,
        )
        cls.training = rng.normal(size=(96, 16)).astype(np.float32)
        cls.probe = rng.normal(size=(9, 16)).astype(np.float32)
        cls.binding = "ab" * 32
        cls.basis = CompactBasis.fit(
            cls.training, cls.mapping, cls.binding, max_rank=16
        )

    def test_full_rank_reconstructs_rotated_keys(self):
        codec = self.basis.codec(16, 8)
        reference = (self.probe - self.mapping["mx"]) @ self.mapping[
            "rotation"
        ] * self.mapping["scale"] + self.mapping["my"]
        reconstructed = codec.roundtrip(self.probe)
        self.assertLess(
            np.linalg.norm(reconstructed - reference)
            / np.linalg.norm(reference - self.mapping["my"]),
            0.015,
        )
        np.testing.assert_allclose(
            codec.decode(codec.encode(self.probe[0])), reconstructed[0], atol=3e-6
        )
        self.assertEqual(codec.roundtrip(self.probe[:0]).shape, (0, 24))

    def test_zero_coordinates_and_odd_dimensions(self):
        for bits in [4, 8]:
            codec = self.basis.codec(5, bits)
            packet = codec.encode(self.basis.donor_mean)
            self.assertEqual(len(packet), 12 + (5 * bits + 7) // 8)
            np.testing.assert_array_equal(
                codec.decode(packet), self.basis.receiver_mean
            )
            if bits == 4:
                with self.assertRaises(ValueError):
                    codec.decode(packet[:-1] + b"\x10")

    def test_packets_are_bound_to_full_map_and_codec(self):
        codec = self.basis.codec(8, 4)
        packet = codec.encode(self.probe[0])
        rev = CompactBasis.fit(self.training, self.mapping, "cd" * 32, max_rank=16)
        for other in [self.basis.codec(4, 8), rev.codec(8, 4)]:
            self.assertEqual(other.packet_bytes, len(packet))
            with self.assertRaises(ValueError):
                other.decode(packet)

    def test_fit_and_decode_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            CompactBasis.fit(
                np.ones_like(self.training), self.mapping, self.binding, max_rank=1
            )
        codec = self.basis.codec(8, 4)
        zero = codec.encode(self.basis.donor_mean)
        for bad in [
            zero[:-1],
            zero[:8] + struct.pack("<f", float("nan")) + zero[12:],
            zero[:8] + b"\0" * 4 + zero[12:],
            zero[:12] + b"\x88" + zero[13:],
        ]:
            with self.assertRaises(ValueError):
                codec.decode(bad)
        with self.assertRaises(ValueError):
            codec.encode(np.ones(7, dtype=np.float32))

    def test_steering_acceptance_requires_specificity_and_retention(self):
        from compact_steering import summarize

        sizes = {
            "q4_rank32": dict(app_bytes=28, air_bytes=44, frames=1),
            "q4_rank128": dict(app_bytes=76, air_bytes=92, frames=1),
        }
        rows = [
            dict(
                gold=1,
                raw_matched=1,
                q4_rank32_matched=0,
                q4_rank32_shuffled=0,
                q4_rank128_matched=1,
                q4_rank128_shuffled=0,
            )
            for _ in range(229)
        ]
        summary, winner = summarize(rows, sizes)
        self.assertFalse(summary["q4_rank32"]["qualified"])
        self.assertEqual(winner, "q4_rank128")
        for r in rows:
            r["q4_rank32_matched"] = 1
        self.assertEqual(summarize(rows, sizes)[1], "q4_rank32")
        for r in rows:
            r["q4_rank32_shuffled"] = 1
        self.assertEqual(summarize(rows, sizes)[1], "q4_rank128")

    def test_table_persistence_and_identity(self):
        codec = self.basis.codec(8, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "maps.npz"
            self.basis.save(path)
            fresh = CompactBasis.load(path, self.binding).codec(8, 4)
            np.testing.assert_array_equal(
                fresh.decode(codec.encode(self.probe[0])),
                codec.decode(codec.encode(self.probe[0])),
            )
            with self.assertRaises(ValueError):
                CompactBasis.load(path, "cd" * 32)
            with np.load(path, allow_pickle=False) as f:
                altered = dict(f)
            altered["synthesis"][0, 0] += 1
            np.savez(path, **altered)
            with self.assertRaises(ValueError):
                CompactBasis.load(path, self.binding)


if __name__ == "__main__":
    unittest.main()
