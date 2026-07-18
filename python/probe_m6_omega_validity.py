#!/usr/bin/env python3
"""M6 dataset-validity probe: cubicle.g2o and rim.g2o carry
information matrices that are NOT positive definite as stored. This script
regenerates that claim from the raw files:

- reads every EDGE_SE3:QUAT's 21 upper-triangular entries (row-major — the
  convention probe-pinned for this format, probe_m6_conventions.py),
- attempts a Cholesky factorization of each 6x6,
- reports the non-SPD count. No serialization hypothesis rescues the data:
  SPD is invariant under symmetric permutation (so no coordinate reordering
  can help), and the only other triangular scheme (lower/column-major)
  produces zero diagonals; a stored *covariance* would also have to be SPD.

sparsam's fail-closed reader rejects these files at the offending line;
GTSAM 4.2.1 readG2o ingests them and either throws mid-optimization
(cubicle) or returns a worse-than-initial 'result' (rim) — see m6.md.

Usage: python3 python/probe_m6_omega_validity.py data/pgo3d/cubicle.g2o ...
"""

import sys

import numpy as np


def check(path: str) -> None:
    total, bad, first_bad_line = 0, 0, None
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if not line.startswith("EDGE_SE3:QUAT"):
                continue
            vals = [float(x) for x in line.split()[10:]]
            assert len(vals) == 21, f"{path}:{line_no}: {len(vals)} info entries"
            m = np.zeros((6, 6))
            k = 0
            for a in range(6):
                for b in range(a, 6):
                    m[a, b] = m[b, a] = vals[k]
                    k += 1
            total += 1
            try:
                np.linalg.cholesky(m)
            except np.linalg.LinAlgError:
                bad += 1
                if first_bad_line is None:
                    first_bad_line = line_no
    print(f"{path}: {total} edges, {bad} non-SPD ({100 * bad / max(total, 1):.1f}%), "
          f"first at line {first_bad_line}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        check(p)
