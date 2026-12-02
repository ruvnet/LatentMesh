"""A lossless one-byte confidence code for a negotiated, frozen explicit policy.

The low seven bits identify the donor margin bin. Some bins can never win:
they always send a one-byte message. Other bins send the bin and the entire
UTF8 answer. Bit seven distinguishes a legitimate empty answer from a missing
answer. Framing, integrity and negotiation of the canonical policy ID belong
to the enclosing transport. The code is not meaningful across policy IDs.
"""

import argparse
from bisect import bisect_left
import gzip
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import struct
import subprocess

from select_route import _air_size, decide

EMPTY_ANSWER = 0x80
CODEC_VERSION = "latentmesh.confidence-offer.v1"


def _curve(policy, side):
    bounds = tuple(float(x) for x in policy["curves"][side]["bounds"])
    rates = tuple(float(x) for x in policy["curves"][side]["rates"])
    if (
        len(rates) != len(bounds) + 1
        or len(rates) > EMPTY_ANSWER
        or any(not isfinite(x) or x < 0 for x in bounds)
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
        or any(not isfinite(x) or not 0 <= x <= 1 for x in rates)
        or any(a > b for a, b in zip(rates, rates[1:]))
    ):
        raise ValueError(f"Invalid {side} confidence calibration")
    return bounds, rates


def _margin(x):
    if not isfinite(x) or x < 0:
        raise ValueError("Margin must be finite and nonnegative")
    return x


def _float32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", _margin(x)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("Donor margin is outside float32 range") from exc


class ConfidenceOffer:
    """Sender and receiver construct this from the same frozen confidence policy."""

    def __init__(self, policy):
        if (
            policy.get("version") != 1
            or policy.get("key_rule") is not None
            or policy.get("explicit", {}).get("mode") != "confidence"
        ):
            raise ValueError("Codec requires a frozen explicit confidence-only policy")
        self.cutoff = float(policy["explicit"]["cutoff"])
        if not isfinite(self.cutoff):
            raise ValueError("Invalid confidence cutoff")
        self.donor_bounds, self.donor_rates = _curve(policy, "donor")
        self.receiver_bounds, self.receiver_rates = _curve(policy, "receiver")
        # Compare the original subtraction, including IEEE rounding at the cutoff.
        self._requires_answer = tuple(
            rate - self.receiver_rates[0] > self.cutoff for rate in self.donor_rates
        )
        manifest = dict(
            codec=CODEC_VERSION,
            cutoff=self.cutoff,
            donor=[self.donor_bounds, self.donor_rates],
            receiver=[self.receiver_bounds, self.receiver_rates],
        )
        canonical = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        self.policy_id = sha256(canonical.encode()).hexdigest()

    def require_peer(self, policy_id):
        """Verify the negotiated decoder identity once when opening a session."""
        if policy_id != self.policy_id:
            raise ValueError("Peer confidence codec or frozen calibration differs")

    def _bin(self, donor_margin):
        # The reference offer transmits little-endian FP32. Quantize its public input
        # identically before searching bin boundaries, even for a Python float caller.
        return bisect_left(self.donor_bounds, _float32(donor_margin))

    def needs_text(self, donor_margin):
        return self._requires_answer[self._bin(donor_margin)]

    def encode(self, donor_margin, donor_text):
        code = self._bin(donor_margin)
        if not self._requires_answer[code]:
            return bytes((code,))
        if not isinstance(donor_text, str):
            raise ValueError("An eligible donor bin requires a UTF8 string")
        data = donor_text.encode("utf-8")
        return bytes((code if data else code | EMPTY_ANSWER,)) + data

    def decode(self, packet, receiver_margin, receiver_text):
        if not isinstance(packet, (bytes, bytearray, memoryview)) or not len(packet):
            raise ValueError("Empty or invalid confidence offer")
        packet = bytes(packet)
        raw = packet[0]
        code = raw & (EMPTY_ANSWER - 1)
        if code >= len(self.donor_rates):
            raise ValueError("Unknown donor confidence bin")
        receiver_bin = bisect_left(self.receiver_bounds, _margin(receiver_margin))
        if not self._requires_answer[code]:
            if len(packet) != 1 or raw & EMPTY_ANSWER:
                raise ValueError("Unexpected answer for suppressed donor bin")
            return "receiver", receiver_text
        empty = bool(raw & EMPTY_ANSWER)
        if empty != (len(packet) == 1):
            raise ValueError("Donor answer presence disagrees with code")
        try:
            answer = packet[1:].decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF8 donor answer") from exc
        if self.donor_rates[code] - self.receiver_rates[receiver_bin] > self.cutoff:
            return "donor", answer
        return "receiver", receiver_text


def measure_offers(policy, rows, air_binary=None, roundtrip_binary=None):
    """Compare real serialized application payloads, optionally through the C codec.

    air_binary is the existing measure_wire.c executable. It round trips each
    observed payload length; the Air frame byte count is independent of content.
    """
    if not rows:
        raise ValueError("Expected a nonempty subject cohort")
    codec = ConfidenceOffer(policy)
    fp_sizes, compact_sizes, actions = Counter(), Counter(), Counter()
    payloads = set()
    omitted = mismatched_actions = mismatched_predictions = 0
    for row in rows:
        dm, rm = row["donor_margin"], row["receiver_margin"]
        direct = struct.pack("<f", _float32(dm)) + row["donor"].encode("utf-8")
        original = decide(policy, rm, struct.unpack_from("<f", direct)[0])
        reference_text = direct[4:].decode() if original == "donor" else row["receiver"]
        packet = codec.encode(dm, row["donor"])
        action, text = codec.decode(packet, rm, row["receiver"])
        if roundtrip_binary:
            payloads.add(packet)
        mismatched_actions += action != original
        mismatched_predictions += text != reference_text
        actions[action] += 1
        omitted += not codec.needs_text(dm)
        fp_sizes[len(direct)] += 1
        compact_sizes[len(packet)] += 1
    sizes = sorted(fp_sizes.keys() | compact_sizes.keys())
    air = {n: _air_size(n) for n in sizes}
    if air_binary:
        result = subprocess.run(
            [str(Path(air_binary).resolve())],
            input="".join(f"{n}\n" for n in sizes),
            text=True,
            capture_output=True,
            check=True,
        )
        measured = {
            n: b
            for n, _, b in (
                map(int, line.split()) for line in result.stdout.splitlines()
            )
        }
        if air != measured:
            raise ValueError("C Air measurements differ from framing counts")

    def total(counts):
        return sum(air[n] * count for n, count in counts.items())

    for pkt in sorted(payloads):
        if len(pkt) > 211:
            raise ValueError(
                "Native single-frame verifier requires payloads of at most 211 bytes"
            )
        lines = subprocess.run(
            [str(Path(roundtrip_binary).resolve())],
            input=pkt,
            capture_output=True,
            check=True,
        ).stdout.splitlines()
        if len(lines) != 2:
            raise ValueError("Unexpected C Air roundtrip output")
        wire, recovered = (bytes.fromhex(line.decode("ascii")) for line in lines)
        if recovered != pkt or len(wire) != air[len(pkt)]:
            raise ValueError("C Air payload changed during roundtrip")
    before, after = total(fp_sizes), total(compact_sizes)
    return dict(
        n=len(rows),
        policy_id=codec.policy_id,
        codec=CODEC_VERSION,
        omitted_answers=omitted,
        actions=dict(sorted(actions.items())),
        action_mismatches=mismatched_actions,
        prediction_mismatches=mismatched_predictions,
        float32_air_bytes=before,
        compact_air_bytes=after,
        saved_air_bytes=before - after,
        saved_fraction=(before - after) / before,
        float32_payload_histogram=dict(sorted(fp_sizes.items())),
        compact_payload_histogram=dict(sorted(compact_sizes.items())),
        c_framing_verified=bool(air_binary),
        unique_packets_roundtripped=len(payloads),
        rows_covered_by_packet_roundtrip=len(rows) if roundtrip_binary else 0,
    )


def main(args):
    lock_bytes = args.lock.read_bytes()
    scored_bytes = args.rows.read_bytes()
    if args.rows.suffix == ".gz":
        scored_bytes = gzip.decompress(scored_bytes)
    improved = measure_offers(
        json.loads(lock_bytes)["policy"],
        json.loads(scored_bytes),
        args.air_sizes,
        args.air_roundtrip,
    )
    if improved["action_mismatches"] or improved["prediction_mismatches"]:
        raise ValueError("Compressed confidence offer differs from float32 reference")
    receipt = dict(
        schema=1,
        routing_lock_sha256=sha256(lock_bytes).hexdigest(),
        scored_sha256=sha256(scored_bytes).hexdigest(),
        result=improved,
    )
    # Roundtrip the representation once: JSON object keys for histograms are strings.
    canonical = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.verify and json.loads(canonical) != json.loads(args.verify.read_text()):
        raise ValueError("Compact offer receipt replay mismatch")
    if args.output:
        args.output.write_text(canonical)
    print(canonical, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument(
        "--air-sizes", type=Path, required=True, help="measure_wire.c executable"
    )
    parser.add_argument(
        "--air-roundtrip",
        type=Path,
        required=True,
        help="compact_steering_wire.c executable",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    main(parser.parse_args())
