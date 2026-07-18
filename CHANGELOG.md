# Changelog

All notable changes to this project are documented here, per milestone.

## [m8-schur-ba] — 2026-07-17

*(Tagged before m7-robust-gnc: M7's full-grid outlier sweep is still running —
its exit follows. M8's core work interleaved with that sweep; see the development log
e33–e43.)*

- `docs/math/07`: Snavely/BAL projection model (−z convention) with all analytic
  Jacobians (7.7)–(7.13), Schur-complement derivation (damp both diagonals BEFORE
  elimination, D_c = D_p = I), Jacobi scaling of the damped system, BAL io contract,
  the Ceres ×2-cost pin, and a 9-row test contract. Two measured corrections
  journaled at implementation: cheirality (Ladybug's initial values contain
  behind-camera points; Ceres has no check — the factor evaluates the mirror
  formula identically, throwing only on non-finite projection/Jacobian) and the
  λ=0 fixture note (monocular similarity gauge + k₂ near-unobservability make the
  raw synthetic singular — measured spectrum committed).
- `graph/bal_camera.hpp`: BalCamera = SE(3) × ℝ³ product manifold (kDof = 9), the
  first Values-variant extension since M2. `slam/snavely_projection_factor.hpp`:
  analytic Jacobians, gate-verified over 800 configs incl. behind-camera geometry.
  `io/bal.hpp`: fail-closed BAL reader (binding key scheme: cameras 0…nc−1, points
  ≥ nc).
- `linear/schur_backend.hpp`: the M3-seam Schur backend — structure built once
  (observer lists, co-visibility BlockPattern, AMD, M4 BlockCholesky symbolics),
  3×3 point-block inverses via our Cholesky, natural-layout b()/δ. Equivalence vs
  DenseBackend ~1e−16 across λ ∈ {0, 1e−6, 1, 1e6}. Fail-closed hardening from the
  exit review: key-contiguity, post-build graph-swap, and solve-before-linearize
  all throw (one was a genuine ASan-proven heap overflow, review finding A-C1).
- `bench/ba_bench.cpp` + `bench/ceres_ba_oracle.cpp` behind NEW default-OFF
  `SPARSAM_BUILD_BENCH` (system libceres 2.2.0; the oracle is standalone — no
  sparsam headers, raw BAL parse, ×2-pin + hand-anchor self-checks before every
  row, termination message + step counts + every damping/acceptance knob recorded).
- Results (docs/benchmarks/m8.md): **final-χ² parity with Ceres ≤ 0.25% on 4/4
  Ladybug problems (49/73/138/318), ours lower on 3 of 4** — the PLAN exit
  criterion (≤1% on ≥3) met with room. Losses first: Ceres 1.1–3.3× faster
  end-to-end, driven by 2.2–3.5× fewer attempted steps (trust-region damping +
  stricter acceptance vs our λI any-decrease — recorded, not causally isolated);
  per-iteration ours is comparable on the small problems and lower on the large
  ones (318: 552 vs 1091 ms). Jacobi scaling κ improvement measured at 3×10⁵–10⁶×
  (`examples/m8_jacobi_kappa_probe`); linearize-vs-solve split via
  `examples/m8_stage_timing` (solve ≈ 85% of a ladybug-318 iteration).
- `bench/pgo_robust_bench --resume`: reboot-safe sweep continuation (per-config
  seeds make rows order-independent); fresh runs REFUSE an existing CSV;
  `--overwrite` explicit; torn lines fail loudly. Exit-review hardening: header-only
  CSVs and cross-init-mode resumes both refused.
- Dependency gate extended: decomposition CLASS-USE grep over src/ (closes the
  ADR-5 transitive-include gap by tooling), self-tested.
- Exit review (NEW protocol, user standing order): five fresh-eyes adversarial
  agents, 34 findings — every one fixed and tracked with verification evidence in
  **the M8 exit review** (heap overflow, resume traps, unrecorded
  Ceres termination/knobs, precision overclaims, record/timestamp errors). The
  mathematics survived independent re-derivation unscathed.
- Tests 145 → 147; Release + ASan/UBSan green; format + dependency gates (incl. new use
  gate) clean.

## [m6-se3-chordal] — 2026-07-11

- `docs/math/05`: chordal initialization derivation — rotation-averaging relaxation
  with Martinec–Pajdla row decoupling (three 3n systems, one coefficient matrix),
  Davenport q-method SO(3) projection (SVD-free per ADR-5) with a certified-top-
  eigenpair acceptance rule ((λ+tol)I − K ⪰ 0 via our own Cholesky — added at the exit
  review after the trace-gate was proven wrong), exactly-linear translation solve,
  2D first-column embedding.
- `io/`: shared fail-closed core (`pose_graph_common.hpp`) + `readG2o3D`/`writeG2o3D`
  (21-entry Ω, quaternion hygiene w-last→w-first canonical, norm gate); fail-closed
  hardening from the review: unknown tags, negative AND non-integer ids, trailing
  garbage all throw across all three readers. 3D conventions probe-pinned vs GTSAM
  (identity Ω mapping, so(3)-log rotational coordinates; `examples/m6_probe`).
- `init/chordal.hpp`: BlockLs (anchored LS over the M4 stack, one factorization/many
  RHS), ChordalTraits<SE3/SE2>, gauge transport to the caller's anchor pose.
- `bench/`: pgo3d_bench ({odometry, chordal} × {GN, LM}), pgo2d_bench --chordal,
  shared bench_util (runSolverPair, timedReps with the e26 failure-timed-once
  amendment), dimension-sniffing GTSAM oracle from identical initial sets.
- Results (docs/benchmarks/m6.md): odometry init fails on sphere-a/torus/cube where
  **chordal-init GN converges in 5–7 iterations** (torus/cube at χ²/dof ≈ 1.0; cube:
  79-minute failure → ~2-minute convergence); χ² parity with GTSAM ≤ 0.214% on all
  seven mutually-converged pairs; M5's hard-set plateaus beaten 49×/146×/5331× AND
  converged. Losses recorded: m3500c chordal collapse at σ_R=0.3 (norm-decay probe
  committed); GN diverges from good inits on m3500b/MIT (both stacks); our linear
  algebra loses ~3–5× per iteration to GTSAM on fill-heavy 3D (M8 trigger); cubicle/
  rim carry ~30% indefinite Ω as stored — sparsam refuses, GTSAM silently ingests
  (probe committed; milestone M6 criterion amended).
- Exit review: 30 findings across five adversarial angles — projection acceptance bug
  (structured-matrix counterexamples now committed tests; no committed digit affected,
  verified to ≥13 significant digits), an off-protocol GTSAM probe behind a false
  cubicle claim (corrected with the reproduced on-protocol behavior), overstated
  precision claims, untested assembly branches (two surviving mutants — now covered),
  io fail-closed holes, reproducibility gaps (probes now committed). the development log.
- Tests 110→112 (certificate counterexamples, real noisy-recovery with odometry
  comparison, 3D writer round-trip, trailing-garbage/non-integer-id batteries).

## [m5-pgo2d] — 2026-07-11

- `io/pose_graph_2d.hpp`: fail-closed g2o (VERTEX_SE2/EDGE_SE2) + TORO (VERTEX2/EDGE2)
  readers — malformed lines, unknown tags, negative ids, duplicate/missing vertices all
  throw with line numbers; only blank lines and `#` comments skipped. Gauge-neutral
  (anchoring is the harness's job: `anchorFirstPose`, σ=1e-3, lowest key). Minimal g2o
  writer (Ω round-trips exactly as LLᵀ) so TORO problems reach g2o-only baselines.
- `bench/pgo2d_bench.cpp` (always built): GN+LM over SparseBackend(AMD), median-of-5
  timing with bitwise-χ² rep agreement enforced, per-iteration history CSVs, full-pose
  (x y θ) trajectory dumps, fail-loud output streams. GTSAM oracle
  (`python/bench_m5_gtsam.py`, pip wheel 4.2.1, numpy<2): matched gauge + criteria
  including **lambdaUpperBound=1e12 = our maxLambda**, χ²-convention (error = ½χ²)
  self-checked, labels glob the bench output.
- Results (docs/benchmarks/m5.md): **M3500 final-χ² parity 0.009%** vs GTSAM (both
  converged; criterion ≤0.5%), ours 1.7–2.1× faster (0.078 vs 0.133 s median-of-5);
  **M10000 (10k poses, TORO) converges χ²/dof ≈ 1.2 in ~1 s** where GTSAM stalls ~6
  orders higher; sparsam GN converges M3500a outright; hard-set plateaus 1.8–24× lower
  under matched criteria. Losses recorded: our LM plateaus on M3500 where GTSAM's LM
  converges; the first M5 publication used GTSAM's default λ cap and overstated our
  hard-set margins (corrected, correction kept visible).
- Exit review: 25 findings (unmatched λ ceiling, n=1 timing, committed dataset re-dumps
  — removed + gitignored, silent unknown-tag skipping, TORO Ω-placement test blind spot,
  dataset-dependent convention gaps misdocumented, per-iteration history missing, plot
  mislabeling diverged runs) — all fixed. Protocol amendments
  journaled: parity on mutually-converged runs; GTSAM-only baseline, g2o joins
  with Ceres at M8.
- Tests 89→92: full-matrix Ω placement tests for both readers with swapped-Ω power
  checks, unknown-tag/negative-id fail-closed battery, comment handling.

## [m4-sparse-cholesky] — 2026-07-10

- `docs/math/04`: fill-path theorem + elimination game, path-compressed etree, row-subtree
  O(|L|) symbolic factorization, RCM (George–Liu) and AMD (quotient graph, ADD96 bound)
  derivations, left-looking block Cholesky, 10-item contract (amended at exit review).
- `linear/`: BlockPattern, symbolic Cholesky with exact per-pair flop counts,
  RCM + AMD orderings (single-sourced dispatch), BlockMatrix, BlockCholesky
  (zero-allocation factor(), λ folded into accumulation, fail-closed, lifetime-guarded),
  SparseBackend implementing the M3 solver seam (natural-layout b() contract).
- Solvers accept a caller-owned backend (GNC structure-reuse hook, M7).
- Tests 77→86: brute-force AND numeric dense-L oracles, disconnected-pattern fuzz,
  mutation-killer AMD≤RCM assertion, L·Lᵀ reconstruction, backend equivalence
  (which caught the permuted-b() gain-ratio bug), Gershgorin-conditioned fixtures.
- Benchmark: M3500 factor+solve **4.45 ms with AMD** (exit criterion <1 s met >200×;
  natural ordering fails at 1.62 s — 365× spread on identical numeric code);
  chain/grid/random800/M3500 fill table with corrected exact flops; docs/benchmarks/m4.
- Exit review: 15 findings (mutation blind spot, silent-UB assembly path, workspace
  allocation churn falsifying the no-copy claim, wrong "exact" flop formula, doc
  mislabeling the algorithm variant, record date errors) — all fixed.

## [m3-solvers] — 2026-07-07

- `docs/math/03`: GN as iterated MAP linearization; LM as damped GN with Nielsen's
  gain-ratio schedule; convergence criteria incl. the (3.5) plateau rule; documented
  failure exits (GN divergence, LM λ-max stall); gauge-freedom failure mode.
- `nonlinear/solvers.hpp`: GaussNewton + LevenbergMarquardt over the shared
  linearize→solve→retract loop behind the new `linear::DenseBackend` seam (M4 swaps the
  backend type, not the loop); λ warm-start hook (GNC, M7); per-iteration wall time;
  complete histories — rejected rows carry the rejected candidate's χ².
- Toy problems, deterministic across compilers/STLs (hand-rolled Box-Muller): 1D linear
  chain (GN one-step witness) and 60/40/30/20-pose SE(2) circle loops with distinct
  evenly-spaced closures; single-sourced scenarios shared by tests and the benchmark
  example; pinned GN-diverges/LM-recovers regression (`kHardInitSeed`, the development log scan).
- Convergence artifacts: `examples/m3_convergence` → `docs/benchmarks/m3/convergence.csv`
  + `summary.txt` + plot, with `docs/benchmarks/m3.md` written from the committed data
  (params, CPU, regeneration commands per the benchmark protocol).
- M3 exit review: 15 findings (non-portable pins, duplicate closures, accepted=true on
  GN's diverging step in the committed CSV, LM false-convergence stall path, FP-luck
  outcomes at the χ² floor, milestone record claiming never-implemented deliverables) —
  all fixed.

## [m2-factor-graph] — 2026-07-07

- `docs/math/02`: MAP→NLLS, whitening, normal-equations assembly (sign anchor
  `b = −∇½χ²`), Prior/Between Jacobians derived from the doc-01 §1.1 rules.
- ADR-5: dynamic dense Eigen storage allowed; Eigen decompositions banned from core —
  every factorization hand-written; dependency gate extended (incl. Householder/Jacobi).
- `linear/dense_cholesky.hpp` (LLᵀ + triangular solves, fails closed), `graph/` (Key/symbol,
  Values variant manifold container, GaussianNoise, Factor with dimension validation,
  FactorGraph with χ²-returning dense assembly), `slam/` (PriorFactor⟨G⟩, BetweenFactor⟨G⟩).
- `tests/factor_gate.hpp`: the mandatory in the test suite factor-registration Jacobian gate (mixed
  diagonal/correlated noise) + graph-level gradient anchor `b = −∇½χ²`.
- Review: two suite-invisible corruptions (unanchored Sigmas semantics; diagonal-only
  whitenJacobian coverage) found by compiled adversary probes and closed; Release-UB
  validation guards added. the development log.

## [m1-lie-groups] — 2026-07-06

- `docs/math/01-lie-groups.md`: full derivations for SO(2)/SE(2)/SO(3)/SE(3) — conventions
  (right perturbation, translation-first tangents, Hamilton w≥0), exp/log/Adjoint/Jl/Jr
  closed forms, the four downstream derivative rules, small-angle branch policy (corrected
  to ε=1e−2 with 3-term series after conditioning analysis), 13-item test contract.
- `src/sparsam/lie/`: the four groups, header-only, Eigen-dense only. SE(3) includes the
  Barfoot Q block; uniform interface (kDof, kAmbientDim, Tangent, Point, Jacobian,
  exp/log/Adjoint/Jl/Jr/inverses/retract/local) ready for the M2 generic layer.
- `tests/numeric_diff.hpp`: the central-difference core of the Jacobian gate (expression-
  template-proof, fixed-size-asserted).
- 45 property tests: 10⁴-sample identity batteries, numeric-diff batteries across main/
  small-θ/(3,π) regimes, the independent ad-series anchor (validates Q against Σ adⁿ/(n+1)!),
  external hand-computed convention anchors, NaN-safe comparisons, branch-seam checks at the
  correct per-function seams. Green in Release and ASan/UBSan.
- Milestone review: 16 findings (NaN-blind comparison macro, Q-blind/tautological tests,
  dangling-expression risk in the harness, missing regimes, contract drift, ctor guards,
  unpinned CI runner) — all fixed.

## [m0-bootstrap] — 2026-07-05

- CMake skeleton: C++20 `sparsam` static library, GoogleTest v1.15.2 (pinned, shallow, gmock off), shared `sparsam_warnings` target, `SPARSAM_VERSION` single-sourced from `project(VERSION)`, repo-wide PIC.
- CI (GitHub Actions): `{release, sanitize}` build-test matrix + lint job; read-only token, timeouts, concurrency cancellation. Sanitize lane is build-wide ASan/UBSan with `-fno-sanitize-recover=all`.
- Dependency gate (`scripts/check_forbidden_includes.sh`): prefix-tolerant, covers all Eigen sparse/solver modules, fails closed, self-testing (runs in CI).
- Formatting gate (`scripts/check_format.sh`): shared CI/local, clang-format version enforced from `.clang-format-version`.
- Datasets (`scripts/fetch_datasets.sh`): 17 benchmark datasets SHA256-pinned (2D/3D pose graphs, BAL Ladybug); invariant "file exists ⇒ matched pin"; safe `--print-hashes` bootstrap mode; atomic, mtime-aware BAL decompression.
- Milestone review: 16 findings from a 10-angle review + sweep, all fixed.

## [checkpoint-0-plan] — 2026-07-05

- Project inception: research, novelty positioning, milestone plan with binary exit criteria.
- Repo scaffolding: README, docs/DECISIONS, CHANGELOG, .gitignore.
