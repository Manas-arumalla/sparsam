#!/usr/bin/env python3
"""M7 GTSAM-Huber baseline (docs/design/07 section 5): runs GTSAM's LM with a
Huber robust noise model (k = our c, whitened units -- the weight function
w = 1 for e<=k, k/e beyond is halving-convention independent) on the SAME
injected problems the sparsam robust bench dumped, and scores against the
same committed truth (the *_injection.csv closure ordinals).

Scope note (m7.md): this oracle covers the ODOMETRY-INIT dataset (m3500)
only -- the chordal-init experiments use sparsam's in-bench initializer,
which the dumps cannot hand to GTSAM; running GTSAM from odometry there
would conflate the initialization axis with the robustness axis. GTSAM's
GNC is not in the pinned 4.2.1 wheel -- reported, not hidden.

Timing: single run per row, matching the sparsam robust bench.

Usage: python3 python/bench_m7_gtsam.py <outdir> <label> [c]
Requires numpy<2, gtsam==4.2.1.
"""

import csv
import glob
import math
import os
import re
import sys
import time

import gtsam
import numpy as np

MAX_ITERS = 200
REL_TOL = 1e-12
LAMBDA_UPPER = 1e12
ANCHOR_SIGMA = 1e-3
C_2D = math.sqrt(7.815)  # matches the sparsam bench (doc 06 section 2)


def run(outdir: str, label: str, path: str, c: float, writer) -> None:
    m = re.match(rf"{re.escape(label)}_(\w+)_(\d+)\.g2o$", os.path.basename(path))
    if not m:
        return
    pattern, pct = m.group(1), int(m.group(2))
    truth_path = path.replace(".g2o", "_injection.csv")
    with open(truth_path) as f:
        rows = list(csv.DictReader(f))
    closure = {int(r["closure_edge_ordinal"]): bool(int(r["is_outlier"])) for r in rows}

    base, initial = gtsam.readG2o(path, False)
    keys = sorted(gtsam.KeyVector(initial.keys()))
    huber = gtsam.noiseModel.mEstimator.Huber(c)

    graph = gtsam.NonlinearFactorGraph()
    factor_is_outlier = {}  # new-graph index -> truth (closures only)
    for i in range(base.size()):
        f = base.at(i)
        if i in closure:
            robust = gtsam.noiseModel.Robust.Create(huber, f.noiseModel())
            nf = gtsam.BetweenFactorPose2(f.keys()[0], f.keys()[1], f.measured(), robust)
            factor_is_outlier[graph.size()] = closure[i]
            graph.add(nf)
        else:
            graph.add(f)
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([ANCHOR_SIGMA] * 3))
    graph.add(gtsam.PriorFactorPose2(keys[0], initial.atPose2(keys[0]), prior_noise))

    lp = gtsam.LevenbergMarquardtParams()
    lp.setMaxIterations(MAX_ITERS)
    lp.setRelativeErrorTol(REL_TOL)
    lp.setAbsoluteErrorTol(0.0)
    lp.setlambdaUpperBound(LAMBDA_UPPER)
    t0 = time.perf_counter()
    lm = gtsam.LevenbergMarquardtOptimizer(graph, initial, lp)
    values = lm.optimize()
    secs = time.perf_counter() - t0

    # True-inlier chi2: every factor except the injected closures. NOTE:
    # factor.error under a Robust noise model returns the ROBUST loss, so
    # true-inlier chi2 is computed from raw whitened residuals instead.
    chi2_true = 0.0
    ti_classified = classified_in = true_in = 0
    for i in range(base.size()):
        f = base.at(i)
        raw_e2 = 2.0 * f.error(values)
        if i in closure:
            e = math.sqrt(raw_e2)
            w = 1.0 if e <= c else c / e
            is_inlier_classified = w > 0.5
            if not closure[i]:
                true_in += 1
                if is_inlier_classified:
                    ti_classified += 1
            if is_inlier_classified:
                classified_in += 1
            if not closure[i]:
                chi2_true += raw_e2
        else:
            chi2_true += raw_e2
    # prior contribution
    chi2_true += 2.0 * graph.at(graph.size() - 1).error(values)

    precision = ti_classified / classified_in if classified_in else float("nan")
    recall = ti_classified / true_in if true_in else 1.0
    writer.writerow([label, pattern, pct, "gtsam-huber", "odometry", lm.iterations(),
                     chi2_true, precision, recall, secs])
    print(f"{label}/{pattern}/{pct}%: chi2_true {chi2_true:.6e} P {precision:.3f} "
          f"R {recall:.3f} {secs:.2f}s")


def main() -> None:
    outdir = sys.argv[1]
    label = sys.argv[2]
    c = float(sys.argv[3]) if len(sys.argv) > 3 else C_2D
    paths = sorted(glob.glob(f"{outdir}/{label}_*_*.g2o"))
    if not paths:
        sys.exit(f"no injected dumps for {label} in {outdir}")
    with open(f"{outdir}/{label}_gtsam_robust_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "pattern", "ratio", "method", "init", "iterations",
                         "chi2_true_inliers", "precision_inlier", "recall_inlier", "seconds"])
        for path in paths:
            run(outdir, label, path, c, writer)


if __name__ == "__main__":
    main()
