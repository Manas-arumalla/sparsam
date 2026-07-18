# M7 design — robust kernels, IRLS wiring, GNC, and the outlier bench

*(Engineering contracts for M7, written before the implementation. The math lives in
docs/math/06-robust-gnc.md; this document fixes the seams. Binding inputs: the doc-06
convention (ρ on the whitened norm, unhalved), the M5/M6 protocol amendments, and the
dependency policy.)*

## 1. Where the kernel lives: the Factor layer, not the noise model

Doc 06 §5 sketched "RobustNoise decorates GaussianNoise"; implementation reality:
`GaussianNoise::whiten(r)`/`whitenJacobian(j)` are stateless LINEAR maps, but the
robust weight needs e = ‖W r‖ — a joint function of the whitened residual — and the
Jacobian scaling needs that same e. A noise decorator would need a new joint
`whiten(r, jacs)` interface on every noise model for the benefit of one wrapper.

**Decision: the kernel is an optional Factor member, orthogonal to the noise.**

- `slam/robust_kernel.hpp`: `class RobustKernel { virtual double rho(double e) const;
  virtual double weight(double e) const; }` with `Huber(c)`, `Cauchy(c)`,
  `GemanMcClure(c)` — pure functions of e, immutable, hand-anchored in tests
  (doc 06 §7 rows 1–2). `weight(0)` returns the analytic limit (1.0).
- `Factor` gains `SharedKernel kernel_` (default null = exact current behavior) and:
  - `linearize`: whiten as today, then if kernel: e = ‖r̃‖, s = √weight(e), scale r̃
    and every J̃ᵢ by s. Weights are CONSTANTS at the linearization point — the factor
    gate is unaffected in structure and must pass with kernels attached (gate row 7).
  - `cost(v)`: kernel ? ρ(e) : e² — THE objective the solvers see.
  - `chi2(v)` keeps its raw meaning (e², kernel-blind) for the unweighted record.
- `FactorGraph::cost(v)` = Σ cost (falls back to chi2 sum when no kernels);
  `FactorGraph::chi2(v)` stays raw. The SOLVERS switch from chi2 to cost — one-line
  change in the shared loop; `SolverResult`/history record BOTH (`cost` drives
  accept/convergence per doc 06 §1; `chi2` is bookkeeping). DenseBackend/SparseBackend
  `linearize` returns cost (it already sums whitened-squared — with the kernel scaling
  applied, Σ‖√w r̃‖² = Σ w e² which is NOT ρ(e)... see §2).

## 2. The cost-vs-weighted-χ² trap (pinned before it bites)

`Backend::linearize` returns Σ‖(scaled) r̃ᵢ‖² = Σ wᵢeᵢ² — the IRLS quadratic model —
which is NOT F = Σρ(eᵢ) (e.g. Huber tail: w·e² = c·e vs ρ = 2ce − c²). The accept and
convergence tests must use F, not the backend's by-product. Contract:

- Backends stay kernel-agnostic; their return value keeps meaning "sum of squares of
  whatever linearize produced" (the weighted model cost).
- The solver loop evaluates F via `graph.cost(values)` for the accept test — exactly
  as LM already evaluates `graph.chi2(candidate)` today; GN's candidate-linearize
  shortcut keeps working because accepting on the weighted model would be WRONG under
  kernels. Concretely: GN currently reuses `lin.linearize(candidate)` as both the
  accept number and the next iteration's system; under kernels it additionally calls
  `graph.cost(candidate)` for the accept decision. One extra pass over factors per
  iteration, only when kernels are present — measured, not assumed, in the bench.
- LM's gain-ratio denominator (model decrease) stays the backend quantity — the model
  IS the weighted LS; ρ-model mismatch lands in the gain ratio exactly as intended.

## 3. GNC as a policy object over the caller-owned backend

`nonlinear/gnc.hpp`: `GncParams { kernel = GM | Tls; double c; double muFactor = 1.4;
int maxOuterIterations = 50; double weightStableTol; }` and

```
GncResult { bool converged; int outerIterations; double mu;
            std::vector<double> finalWeights;  // per robust factor, the classifier
            SolverResult lastInner; std::vector<GncIterationRecord> history; }
Gnc<LinearBackend>::optimize(graph, initial, robustFactorIndices)
```

- The GNC loop owns a MUTABLE μ-parameterized kernel (`GncGmKernel`, `GncTlsKernel` —
  same RobustKernel interface plus `setMu`). It attaches the kernel to exactly the
  factors named by `robustFactorIndices` (the bench passes loop closures; odometry and
  the anchor prior are NEVER robustified — doc 06 §5), initializes μ from e_max over
  those factors at the initial values (doc 06 §4 schedules, GM ÷1.4 vs TLS ×1.4
  directions), and between inner solves updates μ and re-attaches.
- ONE caller-owned backend lives across the whole anneal (structure never changes —
  the M4 seam's named trigger). Inner solver: LM by default; GN variant exposed for
  the like-for-like comparison.
- Termination: μ reached its target (GM: μ = 1 clamped; TLS: weights stable per
  Σ|Δw| < tol) then ONE final inner solve at the target kernel; fail-closed on the
  outer budget, non-finite residuals, or e_max = 0 degeneracy (doc 06 §5).
- Classification: `finalWeights` thresholded at ½ by the bench (TLS gives exact 0/1).

## 4. Factor mutability seam

Factors are stored as `shared_ptr<Factor>` in the graph and are currently immutable
after construction. GNC needs to attach/detach kernels. Decision: `Factor::setKernel
(SharedKernel)` — a narrow mutator, documented as harness/GNC-owned (the graph is not
shared across threads; nothing else mutates factors). The alternative (rebuilding the
graph per μ) would invalidate the backend's structure reuse for zero benefit. The
kernel pointer is the ONLY mutable state on Factor.

## 5. Outlier-injection harness (`bench/inject_outliers.hpp` + bench flags)

- Deterministic (DeterministicGaussian + seeded mt19937_64, committed seeds), three
  patterns per Sünderhauf's taxonomy (doc 06 §8):
  - `random`: false closures between uniformly sampled non-adjacent pose pairs;
  - `local`: false closures between pairs within a small index window (perceptual
    aliasing in a corridor);
  - `clustered`: groups of mutually-consistent false closures (the hard case — they
    vote together).
- Injected measurement: random SE(2)/SE(3) pose (tangent sampled uniform in a
  documented range), noise model copied from a median inlier closure (outliers must
  not be detectable by their Ω — that would leak the labels).
- The harness emits: the contaminated graph, the ground-truth outlier index set (for
  precision/recall), and a `<label>_injection.csv` (seed, pattern, ratio, indices).
- `pgo_robust_bench` (new, 2D+3D via the io seam): per (dataset, pattern, ratio,
  method ∈ {vanilla, huber, cauchy, gnc-gm, gnc-tls}) row: final cost F, raw χ² over
  TRUE inliers (the ground-truth quality metric — computable because the harness knows the
  truth), precision/recall, wall time under the M6 timing policy. Chordal init used
  where M6 showed odometry fails; init mode recorded per row. NOTE: chordal init runs
  on the CONTAMINATED graph (outliers poison the rotation LS too — expected, reported;
  a robust-chordal variant is out of scope, parked).
- GTSAM baseline: Huber under identical injections (same injected files re-dumped);
  the pinned wheel has no GNC — scope note in m7.md, not hidden.

## 6. Step order (each step green + committed locally, the working ritual; no pushes)

1. Math doc (done, e28) + this design doc.
2. `robust_kernel.hpp` (Huber/Cauchy/GM + GNC-GM/TLS μ-kernels) + doc 06 §7 rows 1–2,
   4–6 unit anchors.
3. Factor kernel seam + cost/chi2 split + solver switch to cost + gate row 7 +
   IRLS fixed-point test (row 3). Full suite green — the no-kernel path must be
   bit-identical (regression: rerun one committed benchmark row and diff).
4. GNC policy object + synthetic recovery tests (rows 8–9).
5. Injection harness + robust bench + GTSAM-Huber oracle extension.
6. Experiments (M3500, INTEL, sphere-a × 3 patterns × ratios), m7.md losses-first,
   exit review, local tag `m7-robust-gnc`.

## 7. Record-keeping notes

- SolverResult gains `cost` alongside `chi2` in history rows — the CSV schema grows
  two columns (`cost_final`, `cost` per history row); the M5/M6 benches are unaffected
  (no kernels ⇒ cost = chi2; schema shared via bench_util stays backward-readable).
