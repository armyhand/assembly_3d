"""Read-only decoder for the simulated tactile log, independent of plant metadata.

The offset for flagged samples is embedded in the optical file. The result
is a stream of actual recorded displacement measurements including NaNs.
No random seeds, physical parameters, pose or contact data are accessed.
"""

import hashlib

import numpy as np

from blind.packet import POINTS, SIGN
from tools.marker_tape import DIMS

VERSION = 1
MISSING = -32768
DELTA = 16000
LIMIT = 6000
BLOCK = 128
REFERENCE = np.stack([POINTS[:, :, 0] + 7.0, POINTS[:, :, 0] - 7.0, POINTS[:, :, 2]], axis=-1)
REFERENCE = np.rint(REFERENCE * 360).astype(np.int32)


def reconstruct(integer):
    p = integer * (1.0 / 16.0)
    disp = p[..., 0] - p[..., 1]
    if np.any(disp <= 0):
        raise ValueError("bad disparity")
    depth = 720.0 * 14.0 / disp
    value = np.empty_like(p)
    value[..., 0] = p[..., :2].mean(-1) * depth / 720.0 - POINTS[:, :, 0]
    value[..., 1] = (32.0 - depth) * SIGN[:, None]
    value[..., 2] = p[..., 2] * depth / 720.0 - POINTS[:, :, 2]
    return value


def decode(code, bias):
    if code.shape[1:] != DIMS or code.dtype != np.dtype("<i2") or not np.isfinite(bias):
        raise ValueError("invalid format")
    v = code.astype(np.int32)
    mask = v[..., 0] == MISSING
    v[mask] = 0
    extra = v[..., 0] > DELTA // 2
    v[..., 0] -= extra * DELTA
    if np.max(np.abs(v)) >= LIMIT:
        raise ValueError("digital archive range")
    original = reconstruct(v + REFERENCE)
    original[mask] = np.nan
    original[extra] += bias
    return original


def blocks(path, count, expected_digest=None, expected_bias=None):
    """Exhaust the iterator to check the whole-stream digest and final block."""
    sha = hashlib.sha256()
    with np.load(path, allow_pickle=False) as tape:
        fields = ["version", "frames", "bias", "digest"] + ["b%d" % j for j in range(0, count, BLOCK)]
        if tape.files != fields or count <= 0:
            raise ValueError("bad digital archive fields")
        digest, bias = str(tape["digest"]), float(tape["bias"])
        if (
            int(tape["version"]) != VERSION
            or int(tape["frames"]) != count
            or not np.isfinite(bias)
            or (expected_digest is not None and digest != expected_digest)
            or (expected_bias is not None and bias != expected_bias)
        ):
            raise ValueError("digital archive metadata disagreement")
        for start in range(0, count, BLOCK):
            v = decode(tape["b%d" % start], bias)
            if len(v) != min(BLOCK, count - start):
                raise ValueError("short digital archive block")
            sha.update(v)
            yield v
    if sha.hexdigest() != digest:
        raise ValueError("raw marker digest mismatch")
