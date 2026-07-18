#!/usr/bin/env python3
"""Before/after trajectory plots for the M5 benchmark (docs/design/05).

The 'after' panel is chosen from the results CSV: the converged solver with
the lowest final chi2 -- or, if no solver converged, the lowest plateau,
titled accordingly (M5 review: a diverged GN dump is byte-identical to
the initial trajectory and must never be presented as 'optimized').

Usage: python3 python/plot_m5_trajectories.py docs/benchmarks/m5 m3500 m10000
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def best_solver(outdir: str, label: str):
    with open(f"{outdir}/{label}_results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    converged = [r for r in rows if r["converged"] == "1"]
    pool = converged or rows
    best = min(pool, key=lambda r: float(r["chi2_final"]))
    return best["solver"], bool(converged)


def main(outdir: str, labels: list) -> None:
    fig, axes = plt.subplots(2, len(labels), figsize=(5 * len(labels), 9), squeeze=False)
    for col, label in enumerate(labels):
        solver, converged = best_solver(outdir, label)
        init = np.loadtxt(f"{outdir}/{label}_traj_initial.txt")
        best = np.loadtxt(f"{outdir}/{label}_traj_{solver}.txt")
        axes[0][col].plot(init[:, 0], init[:, 1], lw=0.4)
        axes[0][col].set_title(f"{label}: initial")
        tag = "optimized" if converged else "best plateau (NOT converged)"
        axes[1][col].plot(best[:, 0], best[:, 1], lw=0.4)
        axes[1][col].set_title(f"{label}: {tag} ({solver.upper()})")
        for ax in (axes[0][col], axes[1][col]):
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6)
    fig.suptitle("sparsam M5: 2D pose graphs before/after (from-scratch sparse backend)")
    fig.tight_layout()
    fig.savefig(f"{outdir}/trajectories.png", dpi=130)
    print(f"wrote {outdir}/trajectories.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
