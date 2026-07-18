#!/usr/bin/env python3
"""M8 BA convergence curves (docs/design/08 §5): per Ladybug problem, χ² vs
iteration for LM-over-SchurBackend and the Ceres oracle (2× cost), log scale
— the parity story is that both engines descend the identical objective.

Reads <outdir>/<label>_history_lm-schur.csv (ours: iteration,chi2,...) and
<outdir>/<label>_history_ceres.csv (oracle: iteration,chi2,...). Ceres
history rows are per-outer-iteration and include rejected steps flagged
accepted=0, matching our history convention.

Usage: python3 python/plot_m8_ba.py docs/benchmarks/m8 ladybug49 ladybug73 ...
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    accepted = [(int(r["iteration"]), float(r["chi2"])) for r in rows
                if r["accepted"] in ("1", "True", "true")]
    return accepted


def main(outdir: str, labels: list) -> None:
    fig, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels), 4.6), squeeze=False)
    for col, label in enumerate(labels):
        ax = axes[0][col]
        ours = load_history(f"{outdir}/{label}_history_lm-schur.csv")
        ceres = load_history(f"{outdir}/{label}_history_ceres.csv")
        ax.plot([i for i, _ in ours], [c for _, c in ours], marker=".", markersize=3,
                label="sparsam LM (Schur)", color="tab:blue")
        ax.plot([i for i, _ in ceres], [c for _, c in ceres], marker=".", markersize=3,
                label="Ceres sparse-Schur (2x cost)", color="tab:orange")
        ax.set_yscale("log")
        ax.set_xlabel("accepted iteration")
        ax.set_ylabel("chi2")
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = f"{outdir}/m8_convergence.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(f"usage: {sys.argv[0]} <outdir> <label> [label...]")
    main(sys.argv[1], sys.argv[2:])
