"""Stream the verified digital marker log. Never overwrite the source directory."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from tools.digital_archive import read, restore, schedule
from tools.marker_tape import DIMS


def verify_file(run):
    info = json.loads((run / "storage.json").read_text(encoding="utf-8"))
    tape = run / "markers_digital.npz"
    expected = info["tapes"][tape.name]
    count, digest, _ = schedule(run)
    with tape.open("rb") as f:
        ok = hashlib.file_digest(f, "sha256").hexdigest() == expected["sha256"]
    if not (
        ok
        and expected["bytes"] == tape.stat().st_size
        and info["frames"] == count
        and info["digest"] == digest
    ):
        raise ValueError("digital archive or metadata is inconsistent")
    return count, digest


def restore32(run, out, count):
    """Produce the rounded sensor NPZ for tools that require a float32 tape."""
    out.mkdir(exist_ok=True, parents=True)
    dst = out / "markers.npz"
    tmp = out / "markers32.partial"
    if dst.exists() or tmp.exists():
        raise FileExistsError(dst)
    try:
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as f:
            with f.open("index.npy", "w", force_zip64=True) as writer:
                np.lib.format.write_array(writer, np.arange(count, dtype=np.int64), allow_pickle=False)
            with f.open("markers.npy", "w", force_zip64=True) as writer:
                np.lib.format.write_array_header_1_0(
                    writer, dict(descr="<f4", fortran_order=False, shape=(count, *DIMS))
                )
                for block in read(run):
                    writer.write(block.astype("<f4").tobytes())
        tmp.rename(dst)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "restore64", "restore32"])
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    run = args.run.resolve()
    if args.action != "check" and (not args.out or args.out.resolve().is_relative_to(run.parent)):
        p.error("supply --out outside the experimental record tree")
    count, digest = verify_file(run)
    if args.action == "restore64":
        return restore(run, args.out)
    if args.action == "restore32":
        restore32(run, args.out, count)
    else:
        if sum(len(x) for x in read(run)) != count:
            raise ValueError("incomplete archive")
    print(run.name, args.action, count, digest)


if __name__ == "__main__":
    main()
