#!/usr/bin/env python3
"""M7 degradation curves (docs/design/07 §5): per dataset and injection
pattern, true-inlier χ² (log) and inlier precision/recall vs outlier ratio,
one line per method. The dashed reference line is the outlier-free solve.

Usage: python3 python/plot_m7_robust.py docs/benchmarks/m7 m3500 intel sphere-a
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["vanilla", "huber", "cauchy", "gnc-gm", "gnc-tls"]
PATTERNS = ["random", "local", "clustered"]


def load(outdir, label):
    with open(f"{outdir}/{label}_robust_results.csv", newline="") as f:
        return list(csv.DictReader(f))


def main(outdir: str, labels: list) -> None:
    for label in labels:
        rows = load(outdir, label)
        ref = next((float(r["chi2_true_inliers"]) for r in rows if r["method"] == "reference"),
                   None)
        fig, axes = plt.subplots(2, len(PATTERNS), figsize=(5.2 * len(PATTERNS), 8.5),
                                 squeeze=False)
        for col, pattern in enumerate(PATTERNS):
            axc, axr = axes[0][col], axes[1][col]
            for method in METHODS:
                pts = sorted(
                    (int(r["ratio"]), float(r["chi2_true_inliers"]), r) for r in rows
                    if r["method"] == method and r["pattern"] == pattern)
                if not pts:
                    continue
                axc.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1,
                         label=method)
                recalls = [(p[0], float(p[2]["recall_inlier"])) for p in pts
                           if p[2]["recall_inlier"] not in ("nan", "-nan", "")]
                if recalls:
                    axr.plot([p[0] for p in recalls], [p[1] for p in recalls], marker="o", ms=3,
                             lw=1, label=method)
            if ref is not None:
                axc.axhline(ref, color="gray", ls="--", lw=0.8, label="outlier-free ref")
            axc.set_yscale("log")
            axc.set_title(f"{label}: {pattern} — χ² over true inliers", fontsize=9)
            axc.set_xlabel("outlier ratio (%)")
            axr.set_ylim(-0.05, 1.05)
            axr.set_title(f"{label}: {pattern} — inlier recall", fontsize=9)
            axr.set_xlabel("outlier ratio (%)")
            axc.tick_params(labelsize=7)
            axr.tick_params(labelsize=7)
        axes[0][0].legend(fontsize=7)
        axes[1][0].legend(fontsize=7)
        fig.suptitle(f"sparsam M7: robustness degradation — {label}")
        fig.tight_layout()
        fig.savefig(f"{outdir}/{label}_robust.png", dpi=130)
        print(f"wrote {outdir}/{label}_robust.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
