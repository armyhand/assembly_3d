"""Lossless storage of *recorded* simulated 3-D pad marker readings.

The simulator recovers each marker from three subpixel integers. This
archival transform inverts just that optical readout and checks every byte of
the inverse transform. It does not estimate missing markers, load CAD models
of the panel, regenerate random noise, run physics or modify the controller.

    python -m tools.digital_archive pack RUN
    python -m tools.digital_archive check RUN
    python -m tools.digital_archive restore RUN --out /empty/directory

Pack leaves its input untouched. A code is never published unless a second,
independent read back agrees with the recorded SHA-256 and the single-precision
sensor log. The original measurements can be used without installing Isaac.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from blind.packet import POINTS, SIGN
from tools.marker_tape import DIMS, Tape, recorder
from tools.optical_tape import BLOCK, DELTA, LIMIT, MISSING, REFERENCE, VERSION, blocks, decode, reconstruct


def project(value):
    x = value[..., 0] + POINTS[:, :, 0]
    z = value[..., 2] + POINTS[:, :, 2]
    d = 32.0 - value[..., 1] * SIGN[:, None]
    uv = np.stack([x + 7.0, x - 7.0, z], axis=-1) * (11520.0 / d[..., None])
    return np.rint(uv).astype(np.int32)


def encode(original, bias):
    if original.shape[1:] != DIMS or original.dtype != np.dtype("<f8"):
        raise ValueError("required shape [n,2,400,3] float64")
    mask = np.isnan(original).all(axis=-1)
    v = np.where(mask[..., None], 0.0, original)
    if not np.isfinite(v).all() or np.max(np.abs(v)) > 5.0:
        raise ValueError("partial or out-of-range point")
    px = project(v)
    noise = np.any(reconstruct(px) != v, axis=-1) & ~mask
    if noise.any():
        px[noise] = project(v - bias)[noise]
    residual = px - REFERENCE
    if np.max(np.abs(residual)) >= LIMIT:
        raise ValueError("residual outside codec range")
    residual[..., 0] += DELTA * noise
    residual[mask] = [MISSING, 0, 0]
    code = residual.astype("<i2")
    if decode(code, bias).tobytes() != original.tobytes():
        raise ValueError("input cannot be packed exactly, keep original")
    return code


def schedule(d):
    report = json.loads((d / "replay.json").read_text())
    setup = json.loads((d / "setup.json").read_text())
    if not (
        report["valid"] and report["frames"] == report["compared_marker_frames"] and report["frames"] > 0
    ):
        raise ValueError("requires complete verified replay")
    return report["frames"], report["markers_f64_sha256"], 0.08 * setup["plant"]["sensor_noise"]


def read(d, archive=None):
    count, digest, bias = schedule(d)
    yield from blocks(archive or d / "markers_digital.npz", count, digest, bias)


def pack(d):
    import zipfile

    count, digest, bias = schedule(d)
    dst = d / "markers_digital.npz"
    tmp = dst.with_suffix(".partial")
    if dst.exists() or tmp.exists():
        raise FileExistsError(dst)
    with Tape(d / "markers_f64.npz", "f8") as raw:
        if not np.array_equal(raw.index, np.arange(count)):
            raise ValueError("nonconsecutive samples")
        try:
            with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:

                def write(k, v):
                    with archive.open(k + ".npy", "w", force_zip64=True) as f:
                        np.lib.format.write_array(f, np.asarray(v), allow_pickle=False)

                write("version", VERSION)
                write("frames", count)
                write("bias", bias)
                write("digest", digest)
                for j in range(0, count, BLOCK):
                    x = raw.read(min(count - j, BLOCK))
                    write("b%d" % j, encode(x, bias))
            check(d, tmp)
            tmp.rename(dst)
        finally:
            tmp.unlink(missing_ok=True)
    print(
        d.name, "bytes before/after", (d / "markers_f64.npz").stat().st_size, dst.stat().st_size, flush=True
    )


def check(d, archive=None):
    count, digest, _ = schedule(d)
    with Tape(d / "markers.npz") as sensor:
        if not np.array_equal(sensor.index, np.arange(count)):
            raise ValueError("nonconsecutive rounded sensor log")
        for x in read(d, archive):
            if not np.array_equal(sensor.read(len(x)), x.astype("f4"), equal_nan=True):
                raise ValueError("rounded log does not match reconstructed double stream")
    print(d.name, "verified", count, digest, flush=True)


def restore(d, out):
    count, digest, _ = schedule(d)
    out.mkdir(exist_ok=True, parents=True)
    with recorder(out / "markers_f64.npz", count, np.arange(count)) as (add, sha):
        for x in read(d):
            for f in x:
                add(f)
        if sha.hexdigest() != digest:
            raise ValueError("restored marker digest mismatch")
    print(d.name, "restored", count, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "check", "restore"])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "restore":
        restore(args.run, args.out or args.run)
    elif args.action == "check":
        check(args.run)
    else:
        pack(args.run)
