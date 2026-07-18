#!/usr/bin/env python3
"""Merge pattern-scoped robust-bench CSVs into the combined results file
: pgo_robust_bench --pattern=P writes
<label>_P_robust_results.csv so the three patterns can run as parallel
processes; this concatenates them into <label>_robust_results.csv, keeping
the FIRST occurrence of each (pattern, ratio, method) key (each pattern run
emits its own reference row — the outlier-free solve is pattern-independent
and identical across them, so first-wins deduplication is exact, verified by
comparing the duplicate rows' non-timing fields).

Fail-closed: missing pattern file, header mismatch, or duplicate rows whose
non-timing fields differ all abort. Refuses to overwrite an existing combined
CSV unless --force (the combined file may hold serial-era rows the pattern
files lack — those are folded in first when present).

Usage: merge_robust_results.py <outdir> <label> [--force]
"""

import sys
from pathlib import Path

PATTERNS = ["random", "local", "clustered"]
SECONDS_COL = 11  # 0-based: the one field allowed to differ between duplicates


def read_rows(path: Path):
    lines = path.read_text().splitlines()
    if not lines:
        sys.exit(f"error: {path} is empty")
    return lines[0], [ln for ln in lines[1:] if ln]


def main() -> None:
    force = "--force" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--force"]
    if len(args) != 2:
        sys.exit(f"usage: {sys.argv[0]} <outdir> <label> [--force]")
    outdir, label = Path(args[0]), args[1]
    combined_path = outdir / f"{label}_robust_results.csv"

    sources = []
    if combined_path.exists():  # serial-era rows fold in first
        if not force:
            sys.exit(f"error: {combined_path} exists — pass --force to fold it in and rewrite")
        sources.append(combined_path)
    for p in PATTERNS:
        path = outdir / f"{label}_{p}_robust_results.csv"
        if not path.exists():
            sys.exit(f"error: missing {path}")
        sources.append(path)

    header = None
    rows: dict[tuple, str] = {}
    for path in sources:
        h, lines = read_rows(path)
        if header is None:
            header = h
        elif h != header:
            sys.exit(f"error: header mismatch in {path}")
        for ln in lines:
            f = ln.split(",")
            key = (f[1], f[2], f[3])  # pattern, ratio, method
            if key in rows:
                a, b = rows[key].split(","), f
                a[SECONDS_COL] = b[SECONDS_COL] = ""
                if a != b:
                    sys.exit(f"error: duplicate {key} differs beyond timing "
                             f"({path}) — refusing to merge")
                continue  # first wins
            rows[key] = ln

    combined_path.write_text(header + "\n" + "\n".join(rows.values()) + "\n")
    print(f"wrote {combined_path}: {len(rows)} rows from {len(sources)} files")


if __name__ == "__main__":
    main()
