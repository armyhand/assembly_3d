"""Bounded-memory handling of marker tapes. The policy never imports this module.

Data in each saved NPZ are only index.npy and markers.npy, in row-major
order. The optional digital transducer codec can reproduce archived binary64
measurements exactly. No solver or hidden fixture state is needed to decode.
"""

import hashlib
import json
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

DIMS = (2, 400, 3)


class Tape:
    def __init__(self, path, dtype="f4"):
        self.path = Path(path)
        with np.load(path, allow_pickle=False) as t:
            self.index = t["index"]
        if (
            self.index.ndim != 1
            or self.index.dtype.kind not in "iu"
            or np.any(np.diff(self.index.astype(np.int64)) <= 0)
        ):
            raise ValueError("bad packet index")
        self.dtype = np.dtype(dtype)
        self.shape = (len(self.index), *DIMS)
        self.position = 0

    def __enter__(self):
        self.archive = zipfile.ZipFile(self.path)
        try:
            self.source = self.archive.open("markers.npy")
            vs = np.lib.format.read_magic(self.source)
            if vs not in ((1, 0), (2, 0)):
                raise ValueError("unsupported marker format")
            reader = (
                np.lib.format.read_array_header_1_0 if vs == (1, 0) else np.lib.format.read_array_header_2_0
            )
            shape, f, dtype = reader(self.source)
            if f or shape != self.shape or dtype != self.dtype:
                raise ValueError("incorrect or incomplete marker tape")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def read(self, n=1):
        if not (0 < n <= len(self.index) - self.position):
            raise ValueError("invalid marker range")
        b = self.source.read(n * 2400 * self.dtype.itemsize)
        self.position += n
        x = np.frombuffer(b, dtype=self.dtype).reshape(n, *DIMS)
        if self.position == len(self.index) and self.source.read(1):
            raise ValueError("trailing marker bytes")
        return x

    def __exit__(self, *args):
        if hasattr(self, "source"):
            self.source.close()
        self.archive.close()


@contextmanager
def recorder(path, frames, index):
    """Publish the binary64 reconstruction only after validation."""
    path = Path(path)
    temp = path.with_suffix(".partial")
    if path.exists() or temp.exists():
        raise FileExistsError(path)
    try:
        with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as f:
            with f.open("index.npy", "w", force_zip64=True) as writer:
                np.lib.format.write_array(writer, np.asarray(index), allow_pickle=False)
            with f.open("markers.npy", "w", force_zip64=True) as writer:
                np.lib.format.write_array_header_1_0(
                    writer, dict(descr="<f8", fortran_order=False, shape=(frames, *DIMS))
                )
                sha = hashlib.sha256()
                count = 0

                def add(t):
                    nonlocal count
                    if t.shape != DIMS or t.dtype != np.dtype("<f8"):
                        raise ValueError("invalid raw marker frame")
                    data = t.tobytes(order="C")
                    writer.write(data)
                    sha.update(data)
                    count += 1

                yield add, sha
                if count != frames:
                    raise ValueError("partial double-precision recording")
        temp.rename(path)
    finally:
        if temp.exists():
            temp.unlink()


def copy_input(d, full, output, count):
    """Write just the previously validated marker measurements for the isolated child."""
    path = Path(full) if full is not None else None
    verification = json.loads((path / "replay.json").read_text()) if path is not None else None
    sha = hashlib.sha256()
    compact = path is not None and not (path / "markers_f64.npz").exists()
    if compact:
        from tools.digital_archive import BLOCK, read

        decoded = iter(read(path))
    else:
        BLOCK = 128
    second = Tape(path / "markers_f64.npz", "f8") if path is not None and not compact else nullcontext()
    with Tape(d / "markers.npz") as raw, second as precise, Path(output).open("xb") as f:
        if not np.array_equal(raw.index, np.arange(count)) or (
            precise is not None and not np.array_equal(raw.index, precise.index)
        ):
            raise ValueError("missing raw packets")
        np.lib.format.write_array_header_1_0(
            f, dict(descr="<f8" if path is not None else "<f4", fortran_order=False, shape=raw.shape)
        )
        for start in range(0, count, BLOCK):
            n = min(count - start, BLOCK)
            x = raw.read(n)
            if path is not None:
                u = next(decoded) if compact else precise.read(n)
                if not np.array_equal(u.astype("f4"), x, equal_nan=True):
                    raise ValueError("inconsistent measured and reconstructed packets")
                x = u
            sha.update(x)
            f.write(x)
        if compact and next(decoded, None) is not None:
            raise ValueError("trailing archived measurements")
    if verification is not None and (
        not verification["valid"] or verification["markers_f64_sha256"] != sha.hexdigest()
    ):
        raise ValueError("incorrect reconstruction digest")
    return sha.hexdigest()
