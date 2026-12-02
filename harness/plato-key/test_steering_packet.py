import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from compact_key import CompactBasis
from steering_packet import (
    HERE,
    encode_frame,
    frame_io,
    predict_token,
    read_state,
    subject_row,
)


class SimpleTokenizer:
    model_max_length = 1024

    def __call__(self, prompt, **kwargs):
        assert kwargs == dict(add_special_tokens=False, return_offsets_mapping=True)
        import re

        spans = [m.span() for m in re.finditer(r"\S+", prompt)]
        return SimpleNamespace(input_ids=list(range(len(spans))), offset_mapping=spans)

    def decode(self, ids, **_kwargs):
        return " answer" if ids == [17] else " wrong"


class Source:
    def __init__(self, key):
        self.key = key

    def batch(self, rows):
        if rows != [{"donor": {"ids": [0, 1, 2], "pos": 1}}]:
            raise AssertionError("Incorrect donor subject or gold leakage")
        return self.key[None, :]


class Receiver:
    def __init__(self, key):
        self.key = key

    def run(self, rows, injection):
        layer, state = injection
        if layer != 11 or rows != [{"receiver": {"ids": [0, 1, 2], "pos": 0}}]:
            raise AssertionError("Incorrect receiver subject or gold leakage")
        np.testing.assert_array_equal(state[0], self.key)
        return np.array([17]), {}


class SteeringPacketTests(unittest.TestCase):
    def test_subject_position_requires_unambiguous_token_end(self):
        tokenizer = SimpleTokenizer()
        for subject, occurrence in [
            ("Paris", None),
            ("Paris", 3),
            ("Par", 1),
            ("Berlin", None),
            ("", None),
        ]:
            with self.assertRaises(ValueError):
                subject_row(tokenizer, "donor", "Paris or Paris", subject, occurrence)
        info = subject_row(tokenizer, "donor", "Paris or Paris", "Paris", 2)
        self.assertEqual(info["donor"]["pos"], 2)

    @unittest.skipUnless(
        shutil.which("cc"), "C compiler required for actual Air integration"
    )
    def test_offline_components_exchange_real_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "air"
            c = HERE.parent.parent / "c"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-I" + str(c / "include"),
                    str(HERE / "compact_steering_wire.c"),
                    str(c / "src/frame.c"),
                    "-o",
                    binary,
                ],
                check=True,
            )
            rng = np.random.default_rng(7)
            keys = rng.normal(size=(64, 16)).astype(np.float32)
            mapping = dict(
                mx=np.zeros(16), my=np.zeros(16), scale=1.0, rotation=np.eye(16)
            )
            basis = CompactBasis.fit(keys, mapping, "af" * 32, max_rank=16)
            codec = basis.codec(16, 4)
            tok = SimpleTokenizer()
            donor = Source(keys[0])
            frame = encode_frame(donor, codec, tok, binary, "The Paris region", "Paris")
            state = read_state(codec, binary, frame)
            np.testing.assert_array_equal(state, codec.decode(codec.encode(donor.key)))
            out = predict_token(
                Receiver(state), tok, state, 11, "Berlin is big", "Berlin"
            )
            self.assertEqual(out, {"token": " answer", "token_id": 17})
            # Verify stored actual F32 run packets byte-for-byte with the same helper.
            example = json.loads(
                (HERE / "receipts/compact-steering-wire.json").read_text()
            )["packets"]["q4_rank128"]
            actual = bytes.fromhex(example["packet_hex"])
            self.assertEqual(
                frame_io(binary, "pack", actual), bytes.fromhex(example["frame_hex"])
            )
            self.assertEqual(
                frame_io(binary, "unpack", bytes.fromhex(example["frame_hex"])), actual
            )
            with self.assertRaises(ValueError):
                read_state(codec, binary, frame[:-1])
            with self.assertRaises(ValueError):
                read_state(codec, binary, frame[:-1] + bytes([frame[-1] ^ 1]))
            other = basis.codec(8, 8)
            with self.assertRaises(ValueError):
                read_state(other, binary, frame)


if __name__ == "__main__":
    unittest.main()
