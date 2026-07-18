#!/usr/bin/env python3
"""M5 GTSAM oracle (docs/design/05) -- FROZEN with the M5 record (m5.md): it
embodies the M5 timing protocol (median-of-5 for every row). The living oracle
is bench_m6_gtsam.py (2D/3D, failure rows timed once per the timing policy); do not
"modernize" this one -- m5.md's regeneration commands must keep reproducing
the committed M5 artifacts.

Runs GTSAM's GN and LM on the SAME
problems the sparsam bench ran (the re-dumped .g2o files, same anchor prior,
matched stopping criteria), and emits a comparable CSV.

chi2 convention: gtsam's graph.error() is 0.5*sum(whitened^2); sparsam's chi2
is the unhalved sum -> compare ours against 2*error. This factor is
self-checked below on a single-edge problem before any dataset runs.

Matched criteria (PLAN section 9): maxIterations=200, relativeErrorTol=1e-12,
absoluteErrorTol=0, anchor prior sigma=1e-3 on the lowest key, and LM's
lambdaUpperBound=1e12 == sparsam's LmParams.maxLambda (GTSAM's default 1e5
caps LM's damping seven orders of magnitude earlier and materially changes
the hard-set plateaus -- M5 review). The lambda *initial* policies differ by
formulation (GTSAM: fixed 1e-5; sparsam: 1e-5 * max diag H) and are reported
in m5.md, not matched. Timing is median-of-5 (PLAN section 9) with the timer
closed before any error evaluation, mirroring the sparsam bench exactly.

Requires numpy<2 (the gtsam==4.2.1 wheel predates numpy 2.x).

Usage: python3 python/bench_m5_gtsam.py <outdir> [label ...]
Labels default to every <outdir>/*.g2o the sparsam bench produced, so the two
harnesses cannot drift apart through a hand-synced dataset list.
"""

import csv
import glob
import os
import sys
import time

import gtsam
import numpy as np

ANCHOR_SIGMA = 1e-3  # matches io::anchorFirstPose
MAX_ITERS = 200
REL_TOL = 1e-12  # matches SolverParams.relChi2Tol
LAMBDA_UPPER = 1e12  # matches LmParams.maxLambda (unmatched default was 1e5)
TIMING_REPS = 5  # PLAN section 9: wall-clock = median of 5 runs


def self_check_chi2_convention() -> None:
    """One edge, hand-computable: residual (0.1,0,0), omega diag(100,100,400).
    Unhalved chi2 = 1.0 -> gtsam error must be 0.5."""
    graph = gtsam.NonlinearFactorGraph()
    noise = gtsam.noiseModel.Gaussian.Information(np.diag([100.0, 100.0, 400.0]))
    graph.add(gtsam.BetweenFactorPose2(0, 1, gtsam.Pose2(1.0, 0.0, 0.0), noise))
    values = gtsam.Values()
    values.insert(0, gtsam.Pose2(0.0, 0.0, 0.0))
    values.insert(1, gtsam.Pose2(1.1, 0.0, 0.0))
    err = graph.error(values)
    assert abs(2.0 * err - 1.0) < 1e-9, f"chi2 convention check failed: 2*{err} != 1.0"


def load(path: str):
    graph, initial = gtsam.readG2o(path, False)
    keys = sorted(gtsam.KeyVector(initial.keys()))
    anchor = keys[0]
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
        np.array([ANCHOR_SIGMA, ANCHOR_SIGMA, ANCHOR_SIGMA]))
    graph.add(gtsam.PriorFactorPose2(anchor, initial.atPose2(anchor), prior_noise))
    return graph, initial


def timed_median(graph, make_optimizer):
    """Median-of-5 wall time; the optimizers are deterministic, so the reps
    must agree on iterations and final error or the result is rejected."""
    runs, secs = [], []
    for _ in range(TIMING_REPS):
        t0 = time.perf_counter()
        optimizer = make_optimizer()
        values = optimizer.optimize()
        secs.append(time.perf_counter() - t0)  # timer closed BEFORE error eval
        runs.append((values, optimizer.iterations(), graph.error(values)))
    iters = {it for _, it, _ in runs}
    errs = {err for _, _, err in runs}
    assert len(iters) == 1 and len(errs) == 1, \
        f"timing reps disagree: iterations {iters}, errors {errs}"
    secs.sort()
    return runs[0][0], runs[0][1], secs[len(secs) // 2]


def run(outdir: str, label: str, writer) -> None:
    graph, initial = load(f"{outdir}/{label}.g2o")
    chi2_init = 2.0 * graph.error(initial)

    gn_params = gtsam.GaussNewtonParams()
    gn_params.setMaxIterations(MAX_ITERS)
    gn_params.setRelativeErrorTol(REL_TOL)
    gn_params.setAbsoluteErrorTol(0.0)
    try:
        values, iters, secs = timed_median(
            graph, lambda: gtsam.GaussNewtonOptimizer(graph, initial, gn_params))
        row = [label, "gtsam_gn", chi2_init, 2.0 * graph.error(values), iters, "ok", secs]
    except RuntimeError as e:  # indeterminate system etc. -- GN's explicit failure
        row = [label, "gtsam_gn", chi2_init, float("nan"), -1, f"error: {e}", float("nan")]
    writer.writerow(row)

    lm_params = gtsam.LevenbergMarquardtParams()
    lm_params.setMaxIterations(MAX_ITERS)
    lm_params.setRelativeErrorTol(REL_TOL)
    lm_params.setAbsoluteErrorTol(0.0)
    lm_params.setlambdaUpperBound(LAMBDA_UPPER)
    try:
        values, iters, secs = timed_median(
            graph, lambda: gtsam.LevenbergMarquardtOptimizer(graph, initial, lm_params))
        row = [label, "gtsam_lm", chi2_init, 2.0 * graph.error(values), iters, "ok", secs]
    except RuntimeError as e:  # same guard as GN: one dataset must not kill the sweep
        row = [label, "gtsam_lm", chi2_init, float("nan"), -1, f"error: {e}", float("nan")]
    writer.writerow(row)


def main() -> None:
    self_check_chi2_convention()
    outdir = sys.argv[1]
    labels = sys.argv[2:] or sorted(
        os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{outdir}/*.g2o"))
    if not labels:
        sys.exit(f"no .g2o problems found in {outdir} -- run pgo2d_bench first")
    with open(f"{outdir}/gtsam_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "solver", "chi2_init", "chi2_final", "iterations",
                         "message", "seconds_median"])
        for label in labels:
            run(outdir, label, writer)
            print(f"{label}: done")


if __name__ == "__main__":
    main()
