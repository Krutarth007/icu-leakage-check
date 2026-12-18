"""Check every distributed study result file against the SHA-256 hashes in its notebook's manifest.

    python study/verify_results.py

Each notebook writes ``results/partN/manifest_partN.json`` with the hash of every file it produced. The
repository distributes the aggregate outputs only; files the manifests list but the repository does not
contain (patient-level cohorts and features under ``data/``, raw extracts under ``raw/``, row-level
reports under ``private_reports/`` and working files) are reported as not distributed.

Exit code 0 when every distributed file matches its manifest, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    mismatches = []
    for part in ("part1", "part2", "part3"):
        manifest = HERE / part / f"manifest_{part}.json"
        m = json.loads(manifest.read_text(encoding="utf-8"))
        counts = Counter()
        for entry in m["files"]:
            path = HERE / part / entry["file"]
            if not path.exists():
                counts["not distributed"] += 1
            elif sha256(path) == entry["sha256"]:
                counts["match"] += 1
            else:
                counts["MISMATCH"] += 1
                mismatches.append(f"{part}/{entry['file']}")
        print(f"{part}: {counts['match']} files match the manifest, {counts['MISMATCH']} differ, "
              f"{counts['not distributed']} listed but not distributed; chain {m.get('chain_sha256', '')[:12]}")
    if mismatches:
        print("\nFiles that differ from their manifest:")
        for f in mismatches:
            print("  ", f)
        return 1
    print("\nEvery distributed result file matches its manifest.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
