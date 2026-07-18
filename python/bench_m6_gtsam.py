#!/usr/bin/env python3
"""M6 GTSAM oracle (docs/design/06 section 5): runs GTSAM's GN and LM on the
SAME 3D problems the sparsam bench ran -- the re-dumped .g2o files, which
include both the odometry problem (<label>.g2o) and the chordal-initialized
problem (<label>_chordal.g2o, vertices = OUR chordal output), so both stacks
start every experiment from identical initial values.

Everything else mirrors the M5 oracle contract (bench_m5_gtsam.py):
chi2 = 2*graph.error (self-checked), anchor prior sigma=1e-3 on the lowest
key, maxIterations=200, relativeErrorTol=1e-12, absoluteErrorTol=0,
lambdaUpperBound=1e12 matched to sparsam's maxLambda, median-of-5 timing with
the timer closed before any error evaluation. Requires numpy<2 (gtsam 4.2.1).

Usage: python3 python/bench_m6_gtsam.py <outdir> [label ...]
Labels default to every <outdir>/*.g2o the sparsam bench produced.
"""

import glob
import csv
import os
import sys
import time

import gtsam
import numpy as np

ANCHOR_SIGMA = 1e-3  # matches io::anchorFirstPose
MAX_ITERS = 200
REL_TOL = 1e-12  # matches SolverParams.relChi2Tol
LAMBDA_UPPER = 1e12  # matches LmParams.maxLambda (M5 review lesson)
TIMING_REPS = 5  # PLAN section 9: wall-clock = median of 5 runs


def self_check_chi2_convention() -> None:
    """One edge, hand-computable: residual (0.1,0,0) in translation,
    omega = diag(100,...) -> unhalved chi2 = 1.0 -> gtsam error must be 0.5."""
    graph = gtsam.NonlinearFactorGraph()
    noise = gtsam.noiseModel.Gaussian.Information(np.diag([100.0] * 6))
    graph.add(gtsam.BetweenFactorPose3(0, 1, gtsam.Pose3(), noise))
    values = gtsam.Values()
    values.insert(0, gtsam.Pose3())
    values.insert(1, gtsam.Pose3(gtsam.Rot3(), np.array([0.1, 0.0, 0.0])))
    err = graph.error(values)
    assert abs(2.0 * err - 1.0) < 1e-9, f"chi2 convention check failed: 2*{err} != 1.0"


def is_3d(path: str) -> bool:
    """The m6 outdir holds 3D runs AND the 2D chordal-regression runs; sniff
    the vertex tag so one glob covers both."""
    with open(path) as f:
        for line in f:
            if line.startswith("VERTEX_SE3:QUAT"):
                return True
            if line.startswith("VERTEX_SE2"):
                return False
    raise ValueError(f"{path}: no recognizable vertex tag")


def load(path: str):
    three_d = is_3d(path)
    graph, initial = gtsam.readG2o(path, three_d)
    keys = sorted(gtsam.KeyVector(initial.keys()))
    anchor = keys[0]
    dof = 6 if three_d else 3
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([ANCHOR_SIGMA] * dof))
    if three_d:
        graph.add(gtsam.PriorFactorPose3(anchor, initial.atPose3(anchor), prior_noise))
    else:
        graph.add(gtsam.PriorFactorPose2(anchor, initial.atPose2(anchor), prior_noise))
    return graph, initial


def timed_median(graph, initial_error, make_optimizer):
    """Median-of-5 wall time; deterministic optimizers -- reps must agree.
    Timing policy matched to the sparsam bench: a first rep
    that FAILS -- hits the iteration cap OR ends above its starting error
    (GTSAM's GN returns the worse iterate when it diverges) -- is timed ONCE;
    a failure's wall time is its cost, not a performance claim."""
    runs, secs = [], []
    reps = TIMING_REPS
    for rep in range(TIMING_REPS):
        if rep >= reps:
            break
        t0 = time.perf_counter()
        optimizer = make_optimizer()
        values = optimizer.optimize()
        secs.append(time.perf_counter() - t0)  # timer closed BEFORE error eval
        runs.append((values, optimizer.iterations(), graph.error(values)))
        if rep == 0 and (runs[0][1] >= MAX_ITERS or runs[0][2] > initial_error):
            reps = 1
    iters = {it for _, it, _ in runs}
    errs = {err for _, _, err in runs}
    assert len(iters) == 1 and len(errs) == 1, \
        f"timing reps disagree: iterations {iters}, errors {errs}"
    secs.sort()
    return runs[0][0], runs[0][1], secs[len(secs) // 2]


def run(outdir: str, label: str, writer) -> None:
    try:
        graph, initial = load(f"{outdir}/{label}.g2o")
        chi2_init = 2.0 * graph.error(initial)
    except Exception as e:  # a bad dump must not kill the sweep (M6 review)
        for solver in ("gtsam_gn", "gtsam_lm"):
            writer.writerow([label, solver, float("nan"), float("nan"), -1,
                             f"load error: {e}", float("nan")])
        return

    gn_params = gtsam.GaussNewtonParams()
    gn_params.setMaxIterations(MAX_ITERS)
    gn_params.setRelativeErrorTol(REL_TOL)
    gn_params.setAbsoluteErrorTol(0.0)
    try:
        values, iters, secs = timed_median(
            graph, chi2_init / 2.0,
            lambda: gtsam.GaussNewtonOptimizer(graph, initial, gn_params))
        row = [label, "gtsam_gn", chi2_init, 2.0 * graph.error(values), iters, "ok", secs]
    except RuntimeError as e:  # indeterminate system etc. -- explicit failure
        row = [label, "gtsam_gn", chi2_init, float("nan"), -1, f"error: {e}", float("nan")]
    writer.writerow(row)

    lm_params = gtsam.LevenbergMarquardtParams()
    lm_params.setMaxIterations(MAX_ITERS)
    lm_params.setRelativeErrorTol(REL_TOL)
    lm_params.setAbsoluteErrorTol(0.0)
    lm_params.setlambdaUpperBound(LAMBDA_UPPER)
    try:
        values, iters, secs = timed_median(
            graph, chi2_init / 2.0,
            lambda: gtsam.LevenbergMarquardtOptimizer(graph, initial, lm_params))
        row = [label, "gtsam_lm", chi2_init, 2.0 * graph.error(values), iters, "ok", secs]
    except RuntimeError as e:  # one dataset must not kill the sweep
        row = [label, "gtsam_lm", chi2_init, float("nan"), -1, f"error: {e}", float("nan")]
    writer.writerow(row)


def main() -> None:
    self_check_chi2_convention()
    outdir = sys.argv[1]
    labels = sys.argv[2:] or sorted(
        os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{outdir}/*.g2o"))
    if not labels:
        sys.exit(f"no .g2o problems found in {outdir} -- run pgo3d_bench first")
    with open(f"{outdir}/gtsam_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "solver", "chi2_init", "chi2_final", "iterations",
                         "message", "seconds_median"])
        for label in labels:
            run(outdir, label, writer)
            print(f"{label}: done")


if __name__ == "__main__":
    main()
