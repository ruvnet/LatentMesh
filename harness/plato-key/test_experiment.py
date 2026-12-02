import unittest

import numpy as np

from experiment import (
    fit,
    pack,
    paired,
    power_target,
    reduced_fit,
    transform,
    triplets,
    unpack,
)


class FactualKeyTests(unittest.TestCase):
    def test_rotation_scale_offset(self):
        rng = np.random.default_rng(277)
        x = rng.normal(size=(128, 8)).astype(np.float32)
        orthogonal, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        y = 2.4 * x @ orthogonal + 3
        mapping = fit(x[:100], y[:100])
        np.testing.assert_allclose(transform(x[100:], mapping), y[100:], atol=1e-5)

    def test_different_model_widths(self):
        rng = np.random.default_rng(277)
        x = rng.normal(size=(50, 4))
        q, _ = np.linalg.qr(rng.normal(size=(9, 4)))
        y = x @ q.T
        np.testing.assert_allclose(transform(x, fit(x, y)), y, atol=1e-5)

    def test_triplet_independence_and_controls(self):
        rows = [dict(case=i, relation=str(i % 2), answer=str(i % 5)) for i in range(40)]
        eligible = np.arange(40) > 4
        ids = triplets(rows, eligible)
        self.assertGreater(len(ids), 8)
        self.assertEqual(len(set(ids.flatten())), ids.size)
        for triple in ids:
            self.assertTrue(eligible[triple].all())
            self.assertEqual(len({rows[i]["relation"] for i in triple}), 1)
            self.assertEqual(len({rows[i]["answer"] for i in triple}), 3)
        self.assertEqual(triplets(rows, ~np.ones(40, dtype=bool)).shape, (0, 3))

    def test_paired_inference_and_power(self):
        a = np.array([True, True, False, False])
        b = np.array([True, False, True, False])
        p = paired(a, b)
        self.assertEqual((p["wins"], p["losses"], p["difference"]), (1, 1, 0))
        self.assertLess(p["ci95"][0], 0)
        self.assertGreater(p["ci95"][1], 0)
        self.assertEqual(power_target(p), 393)
        self.assertIsNone(power_target(paired([], [])))

    def test_quantized_wire_roundtrip(self):
        x = np.linspace(-2, 2, 256, dtype=np.float32)
        self.assertEqual(len(pack(x)), 132)
        self.assertLess(np.max(np.abs(unpack(pack(x)) - x)), 2 / 14 + 1e-6)
        np.testing.assert_array_equal(unpack(pack(np.zeros_like(x))), np.zeros_like(x))

    def test_rank_gate(self):
        with self.assertRaises(ValueError):
            reduced_fit(
                np.ones((260, 256), np.float32), np.ones((260, 256), np.float32)
            )


if __name__ == "__main__":
    unittest.main()
