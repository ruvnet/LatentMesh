"""Execute the frozen routing policy from local checkpoints on prepared, unlabeled prompts."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import struct
from time import perf_counter

import torch
from transformers import AutoTokenizer

from capture import HERE, Runner, digest, verify_model
from compact_key import CompactBasis
from experiment import write_json
from optimized_run import finish, fit_codecs, native
from offer_codec import ConfidenceOffer
from select_route import KEY_REQUEST_BYTES, _air_size, apply_router, decide


def _prepared(row, sides):
    # Only forward fields that a service could know before model inference.
    result = {"subject": row["subject"]}
    for role in sides:
        ids = row[role]["ids"]
        pos = row[role]["pos"]
        if not ids or not 0 <= pos < len(ids):
            raise ValueError(f"Invalid prepared {role} subject position")
        result[role] = {"ids": ids, "pos": pos}
    return result


def _selected_context(context, indices):
    """Retain the original padded sequence width and only the requested batch rows."""
    subset = torch.as_tensor(indices, dtype=torch.long)
    n = len(context["prefix"])
    kwargs = context["tail_kwargs"].copy()

    def take(tensor):
        if tensor.shape[0] == n:
            return tensor.index_select(0, subset)
        if tensor.shape[0] != 1:
            raise ValueError("Unexpected receiver batch dimension")
        return tensor

    for key in ("attention_mask", "position_ids"):
        if kwargs.get(key) is not None:
            kwargs[key] = take(kwargs[key])
    if kwargs.get("position_embeddings") is not None:
        kwargs["position_embeddings"] = tuple(
            take(t) for t in kwargs["position_embeddings"]
        )
    return {"prefix": context["prefix"].index_select(0, subset), "tail_kwargs": kwargs}


class SelectiveRuntime:
    """Single-worker CPU runtime with lazy loading for the selected policy.

    Prepared rows contain a subject and tokenized donor/receiver prompt data.
    A constant route requires only its own model's token IDs and subject position.
    """

    def __init__(
        self,
        lock,
        selection_path,
        donor_path,
        receiver_path,
        basis_path=None,
        threads=1,
        compact_offers=False,
    ):
        self.selection_path = Path(selection_path)
        if (
            digest(self.selection_path) != lock["selection_sha256"]
            or digest(HERE / "optimization-protocol.md") != lock["protocol_sha256"]
        ):
            raise ValueError(
                "Checkpoint selection or routing protocol differs from the policy lock"
            )
        self.lock = lock
        self.policy = lock["policy"]
        self.layers = dict(
            zip(
                ("donor", "receiver"),
                json.loads(self.selection_path.read_text())["chosen"],
                strict=True,
            )
        )
        self.mode = self.policy["explicit"]["mode"]
        if self.policy["version"] != 1 or self.mode not in (
            "donor",
            "receiver",
            "confidence",
        ):
            raise ValueError("Unsupported routing policy")
        self.confidence_codec = ConfidenceOffer(self.policy) if compact_offers else None
        self.key_rule = self.policy["key_rule"]
        self.offer = self.key_rule is not None or self.mode == "confidence"
        self.paths = {"donor": donor_path, "receiver": receiver_path}
        self.basis_path = basis_path
        self.threads = threads
        self.engines = {}
        self.tokenizers = {}
        self.codec = None
        self.work = Counter()

    @classmethod
    def from_lock(
        cls,
        lock_path,
        selection_path,
        donor_path=None,
        receiver_path=None,
        basis_path=None,
        threads=1,
        compact_offers=False,
    ):
        return cls(
            json.loads(Path(lock_path).read_text()),
            selection_path,
            donor_path,
            receiver_path,
            basis_path,
            threads,
            compact_offers,
        )

    def _engine(self, side):
        if side not in self.engines:
            if not self.paths[side]:
                raise ValueError(f"The selected policy requires the {side} checkpoint")
            # Keep only one full checkpoint resident on a single host.
            self.engines.clear()
            gc.collect()
            path = Path(self.paths[side])
            verify_model(side, path)
            self.engines[side] = Runner(side, path, self.threads)
            self.tokenizers[side] = AutoTokenizer.from_pretrained(
                path, local_files_only=True
            )
        return self.engines[side]

    def _codec(self):
        if self.codec is None:
            name = self.key_rule["codec"]
            if name not in ("q4r32", "q4r128"):
                raise ValueError("Unsupported admitted key codec")
            if self.basis_path is None:
                selection = json.loads(self.selection_path.read_text())
                if (
                    digest(self.selection_path.parent / "map.npz")
                    != selection["map_sha256"]
                ):
                    raise ValueError(
                        "Stale alignment while reconstructing compact codec"
                    )
                codec = fit_codecs(self.selection_path.parent)[name]
            else:
                basis = CompactBasis.load(
                    self.basis_path, self.lock["selection_sha256"]
                )
                codec = basis.codec(int(name[3:]), 4)
            if (
                codec.basis.sha256 != self.lock["table_sha256"]
                or _air_size(codec.packet_bytes) != self.policy["key_air_bytes"][name]
            ):
                raise ValueError(
                    "Negotiated table or frame size differs from the policy lock"
                )
            self.codec = codec
        return self.codec

    def _text(self, side, ids):
        return [self.tokenizers[side].decode([int(i)]).strip() for i in ids]

    def _constant(self, rows):
        # The policy is constant, so the other model and its tokenizer stay unloaded.
        chosen = decide(self.policy, 0.0, 0.0)
        ids, _ = self._engine(chosen).run(rows)
        self.work[chosen + "_native_items"] += len(rows)
        texts = self._text(chosen, ids)
        return [
            self._record(
                row,
                chosen,
                text,
                _air_size(len(text.encode())) if chosen == "donor" else 0,
            )
            for row, text in zip(rows, texts, strict=True)
        ]

    def _make_offers(self, rows):
        has_key = self.key_rule is not None
        donor = self._engine("donor")
        dtop, state, donor_info = native(
            donor, rows, self.layers["donor"], capture_key=has_key
        )
        self.work["donor_native_items"] += len(rows)
        if self.confidence_codec is not None:
            offers = []
            for margin, token in zip(donor_info["margin"], dtop, strict=True):
                text = (
                    self.tokenizers["donor"].decode([int(token)]).strip()
                    if self.confidence_codec.needs_text(margin)
                    else ""
                )
                offers.append(self.confidence_codec.encode(margin, text))
        else:
            offered_text = self._text("donor", dtop)
            offers = [
                struct.pack("<f", float(m)) + text.encode("utf-8")
                for m, text in zip(donor_info["margin"], offered_text, strict=True)
            ]
        return offers, state.get(self.layers["donor"])

    def _resolve(self, rows, offers, donor_keys):
        has_key = self.key_rule is not None
        receiver = self._engine("receiver")
        rtop, _, context = native(
            receiver, rows, self.layers["receiver"], tail=has_key, capture_key=False
        )
        self.work["receiver_native_items"] += len(rows)
        predictions = self._text("receiver", rtop)
        if self.confidence_codec is not None:
            decisions = [
                self.confidence_codec.decode(packet, float(margin), text)
                for packet, margin, text in zip(
                    offers, context["margin"], predictions, strict=True
                )
            ]
            return [
                self._record(row, action, prediction, _air_size(len(packet)))
                for row, (action, prediction), packet in zip(
                    rows, decisions, offers, strict=True
                )
            ]
        actions = [
            decide(self.policy, float(rm), struct.unpack_from("<f", offer)[0])
            for rm, offer in zip(context["margin"], offers, strict=True)
        ]
        for i, action in enumerate(actions):
            if action == "donor":
                predictions[i] = offers[i][4:].decode("utf-8")
        nkeys = [i for i, action in enumerate(actions) if action.startswith("key:")]
        key_lengths = {}
        if nkeys:
            codec = self._codec()
            packets = codec.encode_many(donor_keys[nkeys])
            selected_rows = [rows[i] for i in nkeys]
            ids = finish(
                receiver,
                selected_rows,
                self.layers["receiver"],
                _selected_context(context, nkeys),
                codec.decode_many(packets),
            )
            for i, text, packet in zip(
                nkeys, self._text("receiver", ids), packets, strict=True
            ):
                predictions[i] = text
                key_lengths[i] = len(packet)
            self.work["key_packets"] += len(nkeys)
            self.work["receiver_suffix_items"] += len(nkeys)
        return [
            self._record(
                row, action, prediction, _air_size(len(offer)), key_lengths.get(i)
            )
            for i, (row, action, prediction, offer) in enumerate(
                zip(rows, actions, predictions, offers, strict=True)
            )
        ]

    @staticmethod
    def _record(row, action, prediction, explicit_bytes, key_length=None):
        request = KEY_REQUEST_BYTES if key_length is not None else 0
        key_bytes = _air_size(key_length) if key_length is not None else 0
        return dict(
            subject=row["subject"],
            action=action,
            prediction=prediction,
            explicit_air_bytes=explicit_bytes,
            request_air_bytes=request,
            key_air_bytes=key_bytes,
            air_bytes=explicit_bytes + request + key_bytes,
        )

    def close(self):
        self.engines.clear()
        self.tokenizers.clear()
        self.codec = None
        gc.collect()

    def predict(self, rows, batch_size=1):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        sides = ("donor", "receiver") if self.offer else (self.mode,)
        result = []
        pending = []
        for start in range(0, len(rows), batch_size):
            batch = [_prepared(r, sides) for r in rows[start : start + batch_size]]
            if self.offer:
                offers, keys = self._make_offers(batch)
                pending.append((batch, offers, keys))
            else:
                result.extend(self._constant(batch))
        # Send all native offers before switching models. Retained memory is only
        # the prompt, offer and optional donor key per item, never donor weights.
        for batch, offers, keys in pending:
            result.extend(self._resolve(batch, offers, keys))
        return result


def _compare(actual, expected):
    for item, reference in zip(actual, expected, strict=True):
        if any(item[k] != reference[k] for k in item):
            raise ValueError(f"Selective replay mismatch: {item['subject']}")


def _mechanics(args, lock, rows, scores):
    """Independent execution checks. Fixture policies are never promotion evidence."""
    receipt = {}
    for chosen in ("receiver", "donor", "q4r32"):
        # The key fixture deliberately requests a packet for every finite prompt.
        rule = (
            dict(codec=chosen, receiver_max=1e20, donor_max=1e20)
            if chosen == "q4r32"
            else None
        )
        override = dict(
            explicit={"mode": chosen if rule is None else "receiver"}, key_rule=rule
        )
        modified = dict(lock, policy=dict(lock["policy"], **override))
        runtime = SelectiveRuntime(
            modified,
            args.selection,
            args.donor,
            args.receiver,
            args.basis,
            args.threads,
        )
        try:
            observed = runtime.predict(rows, args.batch)
            _compare(observed, apply_router(modified["policy"], scores))
            receipt[chosen] = dict(
                rows=len(rows),
                work=dict(runtime.work),
                actions=[item["action"] for item in observed],
                models_used=list(runtime.tokenizers),
            )
        finally:
            runtime.close()
    return receipt


def main(args):
    if args.mechanics and not args.development_replay:
        raise ValueError(
            "Mechanics fixtures require the frozen development predictions"
        )
    if args.samples < 1:
        raise ValueError("samples must be positive")
    runtime = SelectiveRuntime.from_lock(
        args.lock,
        args.selection,
        args.donor,
        args.receiver,
        args.basis,
        args.threads,
        args.compact_offers,
    )
    rows = json.loads(args.rows.read_text())
    if args.development_replay:
        if digest(args.development_replay) != runtime.lock["dev_scores_sha256"]:
            raise ValueError("Expected frozen development scores")
        scores = json.loads(args.development_replay.read_text())
        if len(rows) != len(scores) or any(
            a["subject"] != b["subject"] for a, b in zip(rows, scores, strict=True)
        ):
            raise ValueError(
                "Prepared development inputs do not match the scored subject order"
            )
        # Validation only. Include each action actually chosen so sparse key decisions are exercised.
        validation = rows[1024:]
        expected = apply_router(runtime.policy, scores[1024:])
        idx = list(range(min(args.samples, len(validation))))
        covered = {expected[i]["action"] for i in idx}
        for i, item in enumerate(expected):
            if item["action"] not in covered:
                idx.append(i)
                covered.add(item["action"])
        rows = [validation[i] for i in idx]
        expected = [expected[i] for i in idx]
        reference_bytes = sum(item["air_bytes"] for item in expected)
        if runtime.confidence_codec is not None:
            for i, ref in zip(idx, expected, strict=True):
                scored = scores[1024 + i]
                packet = runtime.confidence_codec.encode(
                    scored["donor_margin"], scored["donor"]
                )
                # Actions and all predicted text still come from the float32 reference.
                ref["explicit_air_bytes"] = ref["air_bytes"] = _air_size(len(packet))
    start = perf_counter()
    output = runtime.predict(rows, batch_size=args.batch)
    elapsed = perf_counter() - start
    if args.development_replay:
        _compare(output, expected)
    receipt = dict(
        items=output,
        work=dict(runtime.work),
        models_used=list(runtime.tokenizers),
        resident_models_at_finish=sorted(runtime.engines),
        elapsed_s=elapsed,
        batch=args.batch,
        threads=args.threads,
        development_replay=bool(args.development_replay),
        lock_sha256=digest(args.lock),
        compact_policy_id=runtime.confidence_codec.policy_id
        if runtime.confidence_codec
        else None,
        selected_air_bytes=sum(item["air_bytes"] for item in output),
    )
    if args.development_replay:
        receipt["reference_air_bytes"] = reference_bytes
    runtime.close()
    if args.mechanics:
        receipt["development_fixtures"] = _mechanics(
            args, runtime.lock, validation[:4], scores[1024:1028]
        )
    write_json(args.output, receipt)
    print(
        f"Executed {len(output)} selected predictions: {dict(runtime.work)}", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("lock", "selection", "rows", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("donor", "receiver", "basis", "development-replay"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--compact-offers", action="store_true")
    p.add_argument("--mechanics", action="store_true")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    main(p.parse_args())
