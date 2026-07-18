# M8 design — BAL bundle adjustment: camera type, Schur backend, Ceres oracle

*(Engineering contracts for M8, written before the implementation. The math lives in
docs/math/07-schur-complement-ba.md. Binding inputs: the M3 backend seam (natural-
layout b() — the M4 lesson), ADR-5 (hand-written dense factorizations only), the
M5/M6/M7 protocol amendments, the dependency policy's bench-only baseline rule.)*

## 1. `BalCamera` — the one core-surface change (journaled here)

`graph/bal_camera.hpp`: the product manifold SE(3) × ℝ³ of doc 07 (7.2).
*(Amended at implementation: originally slated for slam/, but
values.hpp must name the type and graph/ sits below slam/ — the camera is
Values-variable vocabulary, so it lives with the container.)*

- Interface mirrors the group types so the generic Values plumbing just works:
  `kDof = 9`, `Tangent = Eigen::Matrix<double, 9, 1>`,
  `retract(δ) = (pose.retract(δ.head<6>()), intr + δ.tail<3>())`, accessors
  `pose()`, `intrinsics()` (f, k₁, k₂ in BAL order).
- Added to the `Variable` variant in values.hpp — the FIRST variant extension since
  M2; the static_assert (fixed-size members) and `retractVariable`'s group branch
  cover it without special cases. Not a Lie group (no exp/log/Adjoint) — it lives in
  `graph/` (see amendment above), not `lie/`, and never enters the doc-01 gate; its retract IS gated through
  the projection-factor Jacobian gate (perturbations flow through it).

## 2. `SnavelyProjectionFactor` (slam/)

- Keys `{cameraKey, pointKey}` (camera first — J order matches (7.12)/(7.13));
  measurement = observed pixel (u, v); noise = pixel Gaussian (σ = 1 px default per
  doc 07 §6).
- `evaluate` implements (7.3)–(7.6) with the −z convention; Jacobians (7.7)–(7.13).
- Cheirality per the doc 07 §1 correction: NO behind-camera throw —
  Ceres-identical objective for parity; exact P_z = 0 throws; the behind-camera count
  is reported by the bench per dataset.
- Gate registration: 500 visible-geometry configs (cameras/points sampled so P_z < 0
  with margin), plus k = 0 and near-plane batteries (doc 07 §8 row 1) and the hand
  anchors (row 2).

## 3. `io/bal.hpp` — reader contract

- `readBal(std::istream&) → BalProblem { FactorGraph graph; Values values;
  int numCameras, numPoints; }`.
- Key scheme (documented, binding): cameras get keys `0 … nc−1`, points get
  `nc … nc+np−1` — contiguous, deterministic, and the partition the Schur backend
  needs falls out of `key >= nc`.
- Fail-closed per the M5/M6-hardened contract: exact counts (early/late EOF throws),
  non-finite values throw, indices in range, `requireLineEnd`-style trailing-garbage
  checks. Duplicate (cam, pt) observations are legitimate BAL content and load as
  independent factors.
- Rodrigues → `SO3::exp(w)` exactly (the vector is the tangent); BAL's P = RX + t is
  the stored world→camera pose directly (doc 07 §1) — no probe needed for the FILE
  (the model is published with the data), but the Ceres ×2 cost pin (doc 07 §7) IS a
  probe and runs before any dataset row.

## 4. `linear/schur_backend.hpp` — the partitioned M3-seam backend

`SchurBackend(numCameras, numPoints)` (or a key-partition predicate — the BAL key
scheme makes it a threshold) implementing exactly the M3 seam:

- `linearize(graph, values)`: assemble H_cc (9×9 diagonal blocks per camera), H_pp
  (3×3 per point), H_cp (per-observation 9×3 blocks, CSR-by-point layout so forming S
  streams point-by-point), b_c, b_p. Returns the objective (cost — kernels compose
  automatically through the Factor seam, though M8's bench runs kernel-free).
- `b()` in the NATURAL full-variable layout (cameras then points, Values offsets) —
  the M4 permuted-b lesson is a seam contract, honored here from day one.
- `solveDamped(λ, δ)`: damp BOTH diagonals, Jacobi-scale the damped system (doc 07 §5,
  flag `jacobiScaling = true` default — matching Ceres), form S into a camera-graph
  BlockMatrix (pattern = co-visibility, built once at first linearize), factor with
  the M4 BlockCholesky under AMD, back-substitute points, un-scale, emit δ in the
  natural layout. Fail-closed: a non-PD 3×3 point block or a failed S factorization
  returns false (LM's damping path handles it — doc 03 semantics preserved).
- Structure reuse: pattern/ordering/symbolics and all block storage built once; only
  values change across iterations/λ (the M4/M7 seam discipline).
- Explicitly NOT in M8: robust kernels in the BA bench, supernodal S kernels
  (parked list, M8 profiling decides), iterative/PCG solves (out of scope).

## 5. Bench + Ceres oracle

- `bench/ba_bench.cpp`: per Ladybug problem: LM over SchurBackend, gauge prior on
  camera 0 (tight pose prior, documented σ), median-of-5 timing for converged rows /
  single-timed failures (the M6 policy — M8 DOES make timing claims, unlike M7),
  per-iteration histories, final χ².
- `bench/ceres_ba_oracle.cpp` behind a NEW CMake option `SPARSAM_BUILD_BENCH`
  (default OFF — system libceres 2.2.0 links only when the oracle is wanted; core CI
  never touches it; the dependency policy's bench-tier rule). Mirrors Ceres' bundle_adjuster
  defaults on the same problem: Snavely reprojection error, sparse-Schur linear
  solver, Jacobi scaling, matched max iterations/tolerances — EVERY knob recorded in
  m8.md (the M5 λ-ceiling lesson as standing practice), same gauge prior, same
  initial values (the file's).
- Comparison: our χ² vs 2× Ceres cost (the §7 pin), mutually-converged parity ≤ 1%
  (milestone M8), timing reported in full (expect to lose; the account of WHERE — forming S vs
  factoring vs linearization — is the deliverable, doc 07 §9).

## 6. Step order (each step lands green and committed)

1. Math doc (done, e33) + this design doc.
2. `BalCamera` + variant extension + `SnavelyProjectionFactor` + gate + hand anchors
   (doc 07 §8 rows 1–3).
3. `io/bal.hpp` + fail-closed battery + Ladybug-49 load check (row 8).
4. `SchurBackend` + the equivalence money tests (rows 4–6) + synthetic BA recovery
   (row 7).
5. Bench + Ceres oracle (+ row 9 pin) → Ladybug 49/73/138(/318) → m8.md losses-first
   → exit review → local tag `m8-schur-ba`.
