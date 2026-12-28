"""Reassemble a frozen attention RTL snapshot without duplicating identical sources."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copy2

PACKAGE = Path(__file__).resolve().parent
SNAPSHOTS = ("resident_kv_head18_r1", "parallel_pscale_connected18_r1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", choices=SNAPSHOTS)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    manifest = PACKAGE / "connected_snapshots" / args.snapshot / "SOURCE_SET.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    for name, entry in records.items():
        path = PACKAGE / entry["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"archived RTL changed: {name}")
    args.work.mkdir(parents=True, exist_ok=False)
    for name, entry in records.items():
        copy2(PACKAGE / entry["path"], args.work / name)


if __name__ == "__main__":
    main()
