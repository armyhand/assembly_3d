"""Run one of the specified horizontal boards. See README.md."""

import hashlib
from pathlib import Path


def hashes():
    root = Path(__file__).resolve().parent
    paths = [root / "run.py", root / "tools/journal.py"]
    for sub in ("blind", "sim", "assets", "configs"):
        paths.extend(p for p in (root / sub).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


if __name__ == "__main__":
    from tools.v6_run import main

    raise SystemExit(main())
