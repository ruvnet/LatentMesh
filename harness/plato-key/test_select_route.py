import json
import unittest

from select_route import apply_router, decide, evaluate_router, fit_router


def rows(prefix, n=100, key_helps=True):
    data = []
    for i in range(n):
        # Uncertain on the first quarter. Models specialize on the remainder.
        if i < n // 4:
            r, d, rm, dm = "x", "y", 0.1, 0.1
        elif i < n * 3 // 5:
            r, d, rm, dm = "g", "y", 3, 0.2
        else:
            r, d, rm, dm = "x", "g", 0.2, 3
        k = "g" if key_helps and i < n // 4 else "bad"
        data.append(
            dict(
                subject=f"{prefix}{i}",
                gold="g",
                receiver=r,
                donor=d,
                receiver_margin=rm,
                donor_margin=dm,
                keys={"compact": k, "large": k},
            )
        )
    return data


COST = {"large": 409, "compact": 48}


class RouterTest(unittest.TestCase):
    def test_conditional_gain_and_replay(self):
        policy = fit_router(rows("train"), rows("validation"), COST)
        self.assertEqual(policy["explicit"]["mode"], "confidence")
        self.assertEqual(policy["key_rule"]["codec"], "compact")
        self.assertEqual(decide(policy, 0.1, 0.1), "key:compact")
        self.assertEqual(decide(policy, 0.2, 3), "donor")
        self.assertEqual(decide(policy, 3, 0.2), "receiver")
        self.assertEqual(decide(policy, float("nan"), 1), "receiver")
        score = evaluate_router(json.loads(json.dumps(policy)), rows("new"), COST)
        self.assertEqual(score["arms"]["selected"]["correct"], 100)
        self.assertEqual(score["paired"]["vs_explicit"]["wins"], 25)
        self.assertEqual(score["paired"]["vs_explicit"]["losses"], 0)
        self.assertGreater(score["paired"]["vs_explicit"]["ci95"][0], 0)
        self.assertEqual(score["arms"]["explicit"]["correct"], 75)
        self.assertEqual(
            score["arms"]["selected"]["actions"],
            {"donor": 40, "receiver": 35, "key:compact": 25},
        )
        self.assertEqual(score["arms"]["receiver"]["air_bytes"], 0)
        self.assertEqual(score["arms"]["donor"]["air_bytes"], 100 * 17)
        self.assertEqual(score["arms"]["explicit"]["air_bytes"], 100 * 21)
        self.assertEqual(
            score["arms"]["selected"]["air_bytes"], 100 * 21 + 25 * (17 + 48)
        )

    def test_reject_training_candidate_on_validation(self):
        policy = fit_router(rows("train"), rows("val", key_helps=False), COST)
        self.assertIsNone(policy["key_rule"])
        self.assertIsNotNone(policy["key_candidate"])
        actual = rows("new")
        self.assertEqual(
            apply_router(policy, actual), apply_router(policy, actual, "explicit")
        )

    def test_budget_charges_confidence_even_if_no_key(self):
        policy = fit_router(rows("train"), rows("val"), COST)
        example = rows("new", n=1)[0]
        example["receiver_margin"], example["donor_margin"] = 3, 0.2
        example["donor"] = "x" * 210
        only = apply_router(policy, [example])[0]
        self.assertEqual(only["explicit_air_bytes"], 214 + 32)
        self.assertEqual(only["action"], "receiver")
        self.assertEqual(only["key_air_bytes"], 0)

    def test_tie_routes_locally_and_leak_is_rejected(self):
        fit, validation = rows("train"), rows("val")
        for r in fit + validation:
            r["receiver"] = r["donor"] = r["gold"]
            r["keys"] = {k: r["gold"] for k in COST}
        policy = fit_router(fit, validation, COST)
        self.assertEqual(policy["explicit"]["mode"], "receiver")
        self.assertIsNone(policy["key_rule"])
        self.assertEqual(
            evaluate_router(policy, rows("other"))["arms"]["selected"]["air_bytes"], 0
        )
        validation[0]["subject"] = "  TRAIN0  "
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_router(fit, validation, COST)

    def test_margins_only_and_no_hidden_label_at_routing(self):
        policy = fit_router(rows("train"), rows("val"), COST)
        a = rows("x", n=1)[0]
        a["receiver_margin"], a["donor_margin"] = 0.1, 0.1
        b = dict(a, gold="unseen", keys={k: "wrong" for k in COST}, donor="another")
        self.assertEqual(
            apply_router(policy, [a])[0]["action"],
            apply_router(policy, [b])[0]["action"],
        )


if __name__ == "__main__":
    unittest.main()
