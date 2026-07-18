#!/usr/bin/env python3
"""GTSAM behavior on the invalid-Omega datasets under the MATCHED harness
(m6.md "Losses"): cubicle.g2o and rim.g2o carry ~30% non-SPD
information matrices (probe_m6_omega_validity.py). sparsam refuses them
fail-closed; this probe records what GTSAM 4.2.1 does with the same files
under the same protocol the benchmarks use (anchor prior sigma=1e-3 on the
lowest key, maxIterations=200, relativeErrorTol=1e-12, absoluteErrorTol=0,
lambdaUpperBound=1e12).

Expected output (recorded in m6.md): readG2o ingests both files silently;
cubicle GN returns a worse-than-initial iterate as "ok" and cubicle LM
reports CONVERGENCE (chi2 ~2.7e3 in ~46 iterations); rim GN returns worse-
than-initial, rim LM descends to ~2.2e5 at the cap. Since GTSAM's whitening
of an indefinite matrix is implementation-defined, these are numbers under
an unknowable objective — no parity is computable. WITHOUT the anchor the
runs behave differently (cubicle GN throws IndeterminantLinearSystem) — the
un-anchored variant is what produced the earlier incorrect claim, since corrected.

Usage: python3 python/probe_m6_gtsam_invalid_omega.py [data/pgo3d/cubicle.g2o ...]
Requires numpy<2 and gtsam==4.2.1.
"""

import sys

import gtsam
import numpy as np

MAX_ITERS = 200


def run(path: str) -> None:
    graph, initial = gtsam.readG2o(path, True)
    keys = sorted(gtsam.KeyVector(initial.keys()))
    prior = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-3] * 6))
    graph.add(gtsam.PriorFactorPose3(keys[0], initial.atPose3(keys[0]), prior))
    chi2_init = 2.0 * graph.error(initial)
    print(f"{path}: ingested silently, {initial.size()} poses, chi2_init {chi2_init:.6e}")

    gp = gtsam.GaussNewtonParams()
    gp.setMaxIterations(MAX_ITERS)
    gp.setRelativeErrorTol(1e-12)
    gp.setAbsoluteErrorTol(0.0)
    try:
        gn = gtsam.GaussNewtonOptimizer(graph, initial, gp)
        v = gn.optimize()
        print(f"  GN: 'ok', chi2 {2 * graph.error(v):.6e} after {gn.iterations()} it")
    except RuntimeError as e:
        print(f"  GN raised: {str(e).strip()[:70]}")

    lp = gtsam.LevenbergMarquardtParams()
    lp.setMaxIterations(MAX_ITERS)
    lp.setRelativeErrorTol(1e-12)
    lp.setAbsoluteErrorTol(0.0)
    lp.setlambdaUpperBound(1e12)
    try:
        lm = gtsam.LevenbergMarquardtOptimizer(graph, initial, lp)
        v = lm.optimize()
        print(f"  LM: 'ok', chi2 {2 * graph.error(v):.6e} after {lm.iterations()} it")
    except RuntimeError as e:
        print(f"  LM raised: {str(e).strip()[:70]}")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["data/pgo3d/cubicle.g2o", "data/pgo3d/rim.g2o"]:
        run(p)
