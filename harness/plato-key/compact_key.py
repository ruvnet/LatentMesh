"""Bounded, map-specific factual-key packets for the offline recall experiment."""

from dataclasses import dataclass
import hashlib
import struct

import numpy as np


def _matrix(value, ndim):
    a = np.ascontiguousarray(value, dtype=np.float32)
    if a.ndim != ndim or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite {ndim}D array")
    return a


def _basis_digest(binding, arrays):
    h = hashlib.sha256(b"LatentMesh factual-key basis v1\0" + _binding_bytes(binding))
    for array in arrays:
        a = np.ascontiguousarray(array, dtype="<f4")
        h.update(struct.pack("<B", a.ndim))
        h.update(struct.pack(f"<{a.ndim}I", *a.shape))
        h.update(a.tobytes())
    return h.hexdigest()


def _binding_bytes(binding):
    if not isinstance(binding, str) or len(binding) != 64:
        raise ValueError("Expected a full selection SHA256 digest")
    try:
        raw = bytes.fromhex(binding)
        if len(raw) != 32:
            raise ValueError("Invalid selection SHA256")
        return raw
    except ValueError as exc:
        raise ValueError("Invalid selection SHA256") from exc


@dataclass(frozen=True)
class CompactBasis:
    """Negotiated sender and receiver tables. The selection digest binds checkpoints and layers."""

    donor_mean: np.ndarray
    receiver_mean: np.ndarray
    projection: np.ndarray
    synthesis: np.ndarray
    selection_sha256: str
    sha256: str

    @classmethod
    def fit(cls, train_donor_keys, full_map, selection_sha256, max_rank=128):
        _binding_bytes(selection_sha256)
        keys = _matrix(train_donor_keys, 2)
        donor_center = _matrix(full_map["mx"], 1)
        receiver_center = _matrix(full_map["my"], 1)
        rotation = _matrix(full_map["rotation"], 2)
        scale = float(full_map["scale"])
        if (
            keys.shape[1] != donor_center.size
            or rotation.shape != (donor_center.size, receiver_center.size)
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Input dimensions or map scale do not match")
        if not isinstance(max_rank, int) or not 1 <= max_rank <= min(
            len(keys) - 1, keys.shape[1]
        ):
            raise ValueError("Requested dimension exceeds centered training support")
        mean = keys.mean(0)
        _, singular, vectors = np.linalg.svd(keys - mean, full_matrices=False)
        threshold = singular[0] * max(keys.shape) * np.finfo(keys.dtype).eps
        if singular[max_rank - 1] <= threshold:
            raise ValueError("Requested dimension exceeds measured numerical rank")
        pcs = vectors[:max_rank].copy()
        # Make signs reproducible across SVD implementations; equal singular values
        # can still yield a different basis. Its digest makes this explicit.
        pivots = np.argmax(np.abs(pcs), axis=1)
        pcs *= np.sign(pcs[np.arange(max_rank), pivots])[:, None]
        # Partial whitening balances the quantization resolution of large and
        # small components without treating their reconstruction costs as equal.
        weight = np.sqrt(singular[:max_rank] / singular[0])
        projection = (pcs / weight[:, None]).T
        synthesis = ((pcs * weight[:, None]) @ rotation) * scale
        receiver_mean = ((mean - donor_center) @ rotation) * scale + receiver_center
        return cls._create(mean, receiver_mean, projection, synthesis, selection_sha256)

    @classmethod
    def _create(cls, mean, receiver_mean, projection, synthesis, binding):
        arrays = tuple(
            _matrix(v, n).copy()
            for v, n in zip(
                (mean, receiver_mean, projection, synthesis), (1, 1, 2, 2), strict=True
            )
        )
        mean, receiver_mean, projection, synthesis = arrays
        if (
            projection.shape[0] != mean.size
            or not projection.shape[1]
            or synthesis.shape != (projection.shape[1], receiver_mean.size)
        ):
            raise ValueError("Invalid fitted table dimensions")
        for a in arrays:
            a.setflags(write=False)
        return cls(*arrays, binding, _basis_digest(binding, arrays))

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(
                f,
                donor_mean=self.donor_mean,
                receiver_mean=self.receiver_mean,
                projection=self.projection,
                synthesis=self.synthesis,
                selection_sha256=self.selection_sha256,
                sha256=self.sha256,
            )

    @classmethod
    def load(cls, path, expected_selection_sha256):
        with np.load(path, allow_pickle=False) as f:
            if str(f["selection_sha256"]) != expected_selection_sha256:
                raise ValueError("Fitted selection mismatch")
            basis = cls._create(
                f["donor_mean"],
                f["receiver_mean"],
                f["projection"],
                f["synthesis"],
                expected_selection_sha256,
            )
            if basis.sha256 != str(f["sha256"]):
                raise ValueError("Fitted table digest mismatch")
        return basis

    def codec(self, rank=64, bits=4):
        return CompactKey(self, rank, bits)


class CompactKey:
    """Packets use an eight byte codec identifier and a float32 quantizer scale.

    The ID detects a route/table mismatch. Transport integrity and authorization
    are outside this offline, diagnostic codec.
    """

    def __init__(self, basis, rank, bits):
        if not isinstance(rank, int) or not 1 <= rank <= basis.projection.shape[1]:
            raise ValueError("Unsupported codec rank")
        if bits not in (4, 8):
            raise ValueError("Unsupported quantization width")
        self.basis, self.rank, self.bits = basis, rank, bits
        binding = bytes.fromhex(basis.sha256) + struct.pack("<IB", rank, bits)
        self.tag = hashlib.sha256(b"LM factual-key packet v1\0" + binding).digest()[:8]
        self.packet_bytes = 12 + (rank * bits + 7) // 8
        self.limit = (1 << (bits - 1)) - 1

    def encode_many(self, keys):
        keys = _matrix(keys, 2)
        if keys.shape[1] != self.basis.donor_mean.size:
            raise ValueError("Donor key width mismatch")
        code = (keys - self.basis.donor_mean) @ self.basis.projection[:, : self.rank]
        if not np.isfinite(code).all():
            raise ValueError("Unrepresentable PCA coordinates")
        scale = np.max(np.abs(code), axis=1, initial=0.0) / self.limit
        scale[scale == 0] = 1.0
        q = (
            np.rint(code / scale[:, None])
            .clip(-self.limit, self.limit)
            .astype(np.int8)
            .view(np.uint8)
        )
        if self.bits == 4:
            raw = (q[:, ::2] & 15).copy()
            raw[:, : self.rank // 2] |= q[:, 1::2] << 4
        else:
            raw = q
        return [
            self.tag + struct.pack("<f", s) + data.tobytes()
            for s, data in zip(scale, raw, strict=True)
        ]

    def decode_many(self, packets):
        packets = list(packets)
        if not packets:
            return np.empty((0, self.basis.receiver_mean.size), dtype=np.float32)
        for packet in packets:
            if (
                not isinstance(packet, bytes)
                or len(packet) != self.packet_bytes
                or packet[:8] != self.tag
            ):
                raise ValueError("Packet length or fitted codec identifier mismatch")
        frames = np.frombuffer(b"".join(packets), dtype=np.uint8).reshape(
            len(packets), self.packet_bytes
        )
        scale = frames[:, 8:12].copy().view("<f4")
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid quantizer scale")
        raw = frames[:, 12:]
        if self.bits == 4:
            if self.rank % 2 and np.any(raw[:, -1] >> 4):
                raise ValueError("Invalid padding nibble")
            q = np.empty((len(raw), self.rank), dtype=np.int8)
            q[:, ::2] = raw & 15
            q[:, 1::2] = raw[:, : self.rank // 2] >> 4
            q[q >= 8] -= 16
        else:
            q = raw.view(np.int8)
        if np.any(q < -self.limit):
            raise ValueError("Reserved quantization code")
        keys = (q * scale) @ self.basis.synthesis[
            : self.rank
        ] + self.basis.receiver_mean
        if not np.isfinite(keys).all():
            raise ValueError("Unrepresentable receiver key")
        return keys

    def encode(self, key):
        return self.encode_many(_matrix(key, 1)[None, :])[0]

    def decode(self, packet):
        return self.decode_many([packet])[0]

    def roundtrip(self, keys):
        return self.decode_many(self.encode_many(keys))
