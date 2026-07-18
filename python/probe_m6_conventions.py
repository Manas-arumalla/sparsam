#!/usr/bin/env python3
"""M6 convention probe (docs/design/06 section 3) -- pins, by measurement:
(a) the 6x6 information-block order in EDGE_SE3:QUAT files,
(b) the rotational error coordinates that information refers to
    (so(3) log phi vs quaternion vector part ~ phi/2 => factor 4 in omega),
(c) GTSAM Pose3 tangent order handling inside gtsam.readG2o(is3D=True).

Method: single edge, identity measurement, omega = diag(100,200,300,400,500,600)
(all-distinct so any permutation/scaling is visible). Perturb vertex 1 by pure
translations along x/y/z and pure rotations about x/y/z; compare our chi2
(examples/m6_probe) against 2*gtsam.error on the identical file.

Predictions under the identity mapping + log coordinates on both sides:
  tx: 100*0.01 = 1.0   ty: 2.0   tz: 3.0
  rx: 400*0.01 = 4.0   ry: 5.0   rz: 6.0

Usage: python3 python/probe_m6_conventions.py [path/to/m6_probe]
Requires numpy<2 and gtsam==4.2.1 (as in M5).
"""

import math
import subprocess
import sys
import tempfile

import gtsam
import numpy as np

PROBE_BIN = sys.argv[1] if len(sys.argv) > 1 else "build/examples/m6_probe"
OMEGA_DIAG = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
DELTA = 0.1


def upper_tri(omega):
    return " ".join(f"{omega[a][b]:.17g}" for a in range(6) for b in range(a, 6))


def make_file(vertex1_fields):
    omega = np.diag(OMEGA_DIAG)
    content = (
        "VERTEX_SE3:QUAT 0 0 0 0 0 0 0 1\n"
        f"VERTEX_SE3:QUAT 1 {vertex1_fields}\n"
        f"EDGE_SE3:QUAT 0 1 0 0 0 0 0 0 1 {upper_tri(omega)}\n"
    )
    f = tempfile.NamedTemporaryFile("w", suffix=".g2o", delete=False)
    f.write(content)
    f.close()
    return f.name


def ours(path):
    out = subprocess.run([PROBE_BIN, path], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def gtsams(path):
    graph, initial = gtsam.readG2o(path, True)
    return 2.0 * graph.error(initial)


def main():
    half = DELTA / 2.0
    cases = [
        ("tx", f"{DELTA} 0 0 0 0 0 1"),
        ("ty", f"0 {DELTA} 0 0 0 0 1"),
        ("tz", f"0 0 {DELTA} 0 0 0 1"),
        ("rx", f"0 0 0 {math.sin(half)} 0 0 {math.cos(half)}"),
        ("ry", f"0 0 0 0 {math.sin(half)} 0 {math.cos(half)}"),
        ("rz", f"0 0 0 0 0 {math.sin(half)} {math.cos(half)}"),
    ]
    expected = [d * DELTA * DELTA for d in OMEGA_DIAG]
    print(f"{'case':>4} {'sparsam':>22} {'gtsam(2*err)':>22} {'identity-map prediction':>24}")
    ok = True
    for (name, fields), exp in zip(cases, expected):
        path = make_file(fields)
        a, b = ours(path), gtsams(path)
        match = "OK" if (abs(a - exp) < 1e-9 * exp and abs(b - exp) < 1e-9 * exp) else "  <-- MISMATCH"
        ok &= match == "OK"
        print(f"{name:>4} {a:22.15g} {b:22.15g} {exp:24.15g} {match}")
    print("\nVERDICT:", "identity mapping + log rotational coordinates CONFIRMED on both stacks"
          if ok else "mapping differs -- adjust detail::omegaFromG2o3D and re-run")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
