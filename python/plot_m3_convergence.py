#!/usr/bin/env python3
"""Plot the M3 GN-vs-LM convergence histories (doc 03 §5 item 7).

Usage: python3 python/plot_m3_convergence.py \
           docs/benchmarks/m3/convergence.csv docs/benchmarks/m3/convergence.png
"""

import csv
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TITLES = {
    "noiseless": "noiseless measurements, moderate init",
    "noisy": "noisy measurements",
    "hard_init": "hard init (pinned seed, toy_problems.hpp kHardInitSeed)",
}


def main(csv_path: str, out_path: str) -> None:
    series = defaultdict(list)  # (problem, solver) -> [(iter, chi2, accepted)]
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            series[(row["problem"], row["solver"])].append(
                (int(row["iteration"]), float(row["chi2"]), row["accepted"] == "1")
            )

    problems = list(dict.fromkeys(p for p, _ in series))
    if not problems:
        raise SystemExit(f"no data rows in {csv_path}")
    # squeeze=False keeps axes 2-D even for a single panel.
    fig, axes = plt.subplots(1, len(problems), figsize=(5 * len(problems), 4),
                             sharey=False, squeeze=False)
    for ax, problem in zip(axes[0], problems):
        for solver, style in (("gn", "o-"), ("lm", "s-")):
            pts = series.get((problem, solver))
            if not pts:
                continue
            accepted = [(p[0], max(p[1], 1e-24)) for p in pts if p[2]]
            ax.semilogy(*zip(*accepted), style, label=solver.upper(), markersize=4)
            rejected = [(p[0], max(p[1], 1e-24)) for p in pts if not p[2]]
            if rejected:
                ax.semilogy(*zip(*rejected), "x", color="gray", markersize=6,
                            label=f"{solver.upper()} rejected")
        ax.set_title(TITLES.get(problem, problem))
        ax.set_xlabel("outer iteration")
        ax.set_ylabel(r"$\chi^2$")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle("sparsam M3: Gauss-Newton vs Levenberg-Marquardt (SE(2) loop toys)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
