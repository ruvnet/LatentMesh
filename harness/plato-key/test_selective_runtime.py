"""Route execution contracts with no model download or held out labels."""

from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch

from capture import HERE, digest
from selective_runtime import SelectiveRuntime


class StubRunner:
    def __init__(self, role, checkpoint, threads):
        self.role = role

    def run(self, rows):
        return np.array([r[self.role]["ids"][0] for r in rows]), {}


class StubTokenizer:
    def decode(self, ids):
        return str(ids[0])


class FakeCodec:
    def encode_many(self, keys):
        return [bytes([int(k[0])]) * 28 for k in keys]

    def decode_many(self, packets):
        return np.array([[p[0]] for p in packets], np.float32)


def native(runner, rows, layer, tail=False, capture_key=True):
    ids, _ = runner.run(rows)
    state = {layer: ids[:, None]} if capture_key else {}
    info = {"margin": ids.astype(np.float32)}
    if tail:
        n = len(ids)
        info.update(
            prefix=torch.as_tensor(ids[:, None]),
            tail_kwargs={
                "attention_mask": torch.arange(n).reshape(n, 1, 1, 1),
                "position_ids": torch.arange(2)[None, :],
                "position_embeddings": (torch.zeros(1, 2, 3), torch.ones(1, 2, 3)),
            },
        )
    return ids, state, info


class SelectiveTests(TestCase):
    def setUp(self):
        self.frozen = HERE / "receipts" / "selection.json"
        self.rows = [
            {
                "subject": str(i),
                "receiver": {"ids": [i], "pos": 0},
                "donor": {"ids": [i + 1], "pos": 0},
            }
            for i in range(4)
        ]
        self.policy = dict(
            version=1,
            curves={},
            explicit=dict(mode="receiver"),
            key_rule=None,
            key_air_bytes={"q4r32": 44},
        )
        self.lock = dict(
            selection_sha256=digest(self.frozen),
            protocol_sha256=digest(HERE / "optimization-protocol.md"),
            table_sha256="fixture",
        )
        for name, replacement in (
            ("verify_model", lambda *_: None),
            ("Runner", StubRunner),
            ("AutoTokenizer.from_pretrained", lambda *a, **k: StubTokenizer()),
        ):
            ctx = patch("selective_runtime." + name, replacement)
            ctx.start()
            self.addCleanup(ctx.stop)

    def runtime(self, policy):
        return SelectiveRuntime(
            dict(self.lock, policy=policy), self.frozen, Path("."), Path(".")
        )

    def test_constant_routes_touch_only_own_inputs(self):
        for role in ["receiver", "donor"]:
            p = dict(self.policy, explicit={"mode": role})
            rt = self.runtime(p)
            rows = [{"subject": r["subject"], role: r[role]} for r in self.rows]
            actual = rt.predict(rows, batch_size=2)
            self.assertEqual([r["action"] for r in actual], [role] * 4)
            self.assertEqual(list(rt.engines), [role])
            self.assertEqual(dict(rt.work), {role + "_native_items": 4})
            self.assertEqual(actual[0]["air_bytes"], 0 if role == "receiver" else 17)

    def test_mixed_key_executes_only_selected_rows(self):
        p = dict(self.policy, key_rule=dict(codec="q4r32", donor_max=2, receiver_max=1))
        runtime = self.runtime(p)

        def finish(runner, rows, layer, context, keys):
            self.assertEqual(context["prefix"].flatten().tolist(), [0, 1])
            self.assertEqual(
                context["tail_kwargs"]["attention_mask"].flatten().tolist(), [0, 1]
            )
            self.assertEqual(
                context["tail_kwargs"]["position_embeddings"][0].shape, (1, 2, 3)
            )
            return keys[:, 0].astype(np.int64) + 100

        labeled = deepcopy(self.rows)
        for r in labeled:
            r.update(answer="secret", gold="secret", keys={"q4r32": "secret"})
        with (
            patch("selective_runtime.native", native),
            patch("selective_runtime.finish", finish),
            patch.object(runtime, "_codec", return_value=FakeCodec()),
        ):
            actual = runtime.predict(labeled, batch_size=4)
        self.assertEqual(
            [r["action"] for r in actual],
            ["key:q4r32", "key:q4r32", "receiver", "receiver"],
        )
        self.assertEqual([r["prediction"] for r in actual], ["101", "102", "2", "3"])
        self.assertEqual([r["air_bytes"] for r in actual], [82, 82, 21, 21])
        self.assertEqual(runtime.work["receiver_suffix_items"], 2)
        self.assertEqual(list(runtime.engines), ["receiver"])

    def test_confidence_only_uses_no_key(self):
        curve = dict(bounds=[1.1], rates=[0.2, 0.8])
        p = dict(
            self.policy,
            explicit=dict(mode="confidence", cutoff=0),
            curves=dict(receiver=curve, donor=curve),
        )
        rt = self.runtime(p)
        with (
            patch("selective_runtime.native", side_effect=native) as live,
            patch.object(rt, "_codec", side_effect=AssertionError),
        ):
            records = rt.predict(self.rows, batch_size=2)
        self.assertEqual(
            [r["action"] for r in records],
            ["receiver", "donor", "receiver", "receiver"],
        )
        self.assertTrue(
            all(c.kwargs["capture_key"] is False for c in live.call_args_list)
        )
        self.assertTrue(all(r["explicit_air_bytes"] == 21 for r in records))

    def test_compact_offers_use_one_byte_if_donor_cannot_win(self):
        curve = dict(bounds=[1.1], rates=[0.2, 0.8])
        policy = dict(
            self.policy,
            explicit=dict(mode="confidence", cutoff=0),
            curves=dict(donor=curve, receiver=curve),
        )
        standard = self.runtime(policy)
        compact = SelectiveRuntime(
            dict(self.lock, policy=policy),
            self.frozen,
            Path("."),
            Path("."),
            compact_offers=True,
        )
        with patch("selective_runtime.native", native):
            full = standard.predict(self.rows, batch_size=2)
            small = compact.predict(self.rows, batch_size=2)
        self.assertEqual(
            [(r["action"], r["prediction"]) for r in small],
            [(r["action"], r["prediction"]) for r in full],
        )
        self.assertEqual([r["air_bytes"] for r in small], [17, 18, 18, 18])
        self.assertEqual([r["air_bytes"] for r in full], [21] * 4)
