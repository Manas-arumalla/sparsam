#!/usr/bin/env python3
"""M6 money plot (docs/design/06, doc 05 test 6): per dataset, three panels —
initial, best odometry-init result, best chordal-init result — with clearly labeled
titles: an unconverged best is labeled as a plateau, never as 'optimized'
(the M5 plot lesson). Trajectories are x y [z q...] per line; x-y plotted.

Usage: python3 python/plot_m6_trajectories.py docs/benchmarks/m6 sphere-a torus ...
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def best_row(rows):
    converged = [r for r in rows if r["converged"] == "1"]
    pool = converged or rows
    best = min(pool, key=lambda r: float(r["chi2_final"]))
    return best["solver"], bool(converged)


def panel(ax, outdir, label, traj, title):
    xy = np.loadtxt(f"{outdir}/{label}_traj_{traj}.txt")
    ax.plot(xy[:, 0], xy[:, 1], lw=0.4)
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)


def main(outdir: str, labels: list) -> None:
    fig, axes = plt.subplots(3, len(labels), figsize=(4.2 * len(labels), 12), squeeze=False)
    for col, label in enumerate(labels):
        with open(f"{outdir}/{label}_results.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        odo = [r for r in rows if not r["solver"].endswith("_chordal")]
        cho = [r for r in rows if r["solver"].endswith("_chordal")]
        panel(axes[0][col], outdir, label, "initial", f"{label}: initial (odometry)")
        s, conv = best_row(odo)
        tag = "optimized" if conv else "best plateau (NOT converged)"
        panel(axes[1][col], outdir, label, s, f"{label}: odometry init — {tag} ({s.upper()})")
        s, conv = best_row(cho)
        tag = "optimized" if conv else "best plateau (NOT converged)"
        panel(axes[2][col], outdir, label, s,
              f"{label}: chordal init — {tag} ({s.replace('_chordal', '').upper()})")
    fig.suptitle("sparsam M6: odometry vs chordal initialization (from-scratch stack)")
    fig.tight_layout()
    fig.savefig(f"{outdir}/trajectories.png", dpi=130)
    print(f"wrote {outdir}/trajectories.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
