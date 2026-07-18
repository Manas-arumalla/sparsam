# Decision Log (ADRs)

> Append-only. Reversing a decision gets a new entry, not an edit.

## ADR-1 — 2026-07-05 — Language: C++20 core + pybind11 + Python eval

**Decision:** Core library in C++20; pybind11 bindings; Python only for experiments, plotting, and evo-based evaluation.
**Why:** The target audience (estimation backend roles) works in C++; performance claims vs GTSAM/g2o/Ceres are only meaningful in the same language class; Python-only would cap the project at "educational."
**Alternatives rejected:** Pure Python (not credible for the performance story); Rust (interesting but off-message for the target roles — the baselines and interview stack are C++).

## ADR-2 — 2026-07-05 — Dependency policy: Eigen dense-only core, baselines as oracles

**Decision:** Core may use Eigen *dense fixed-size* types and per-block dense Cholesky only. Sparse storage, symbolic analysis, ordering, block Cholesky, Schur, solvers, and all Jacobians are implemented from scratch. GTSAM/g2o/Ceres live only behind an optional benchmark/test flag. No autodiff anywhere in core.
**Why:** Using Eigen for small dense blocks is what GTSAM itself does — it is not the interesting part. The from-scratch claim covers everything structural and algorithmic. Forbidding Eigen entirely would burn weeks re-implementing BLAS-level kernels that prove nothing about estimation.
**Enforcement:** CI greps `src/` for forbidden includes (`gtsam/`, `g2o/`, `ceres/`, `sophus/`, `Eigen/Sparse`, `cholmod`, `suitesparse`).

## ADR-3 — 2026-07-05 — Name: `sparsam`

**Decision:** `sparsam` — Sparse Smoothing And Mapping; also German for "frugal."
**Why:** Short, memorable, nods to the SAM lineage (square-root SAM / iSAM) without imitating it, and describes the ethos (minimal dependencies).
**Note:** A Ruby Thrift gem shares the name in a different ecosystem; acceptable. Trivial to rename before the first GitHub push if a better name appears. Runners-up: `tangent`, `atlas-fg`, `manifold-sam`.

## ADR-4 — 2026-07-05 — Formulation: Cholesky on the information matrix (H)

**Decision:** Assemble `H = JᵀΣ⁻¹J` in block-sparse form and factor `H = LLᵀ` (g2o-style), rather than QR on the Jacobian (square-root SAM style).
**Why:** Simpler to implement correctly from scratch; the ordering/fill-in story is identical; numerically adequate for the target problems with LM damping and Jacobi scaling (BA). The QR alternative and its conditioning advantage will be documented in `docs/math/04` — knowing the trade-off is part of the portfolio value.
**Revisit trigger:** if BA conditioning on BAL problems becomes a blocker at M8.

## ADR-5 — 2026-07-06 — Dependency policy clarification: dynamic dense storage yes, Eigen factorizations no

**Decision:** Amends ADR-2 in both directions. (a) Dynamic-size dense Eigen types
(`MatrixXd`/`VectorXd`) ARE allowed in core as *storage and arithmetic* — a solver's stacked
delta and the M2/M3 dense `(H, b)` are inherently runtime-sized. (b) Eigen's decomposition
modules are NOT used anywhere in core, not even per-block (tightening ADR-2, which had allowed
per-block dense Cholesky): every factorization in this repo — dense Cholesky (M2/M3), block
Cholesky (M4) — is hand-written. The dependency gate now also bans direct includes of
`Eigen/Dense`, `Eigen/Cholesky`, `Eigen/LU`, `Eigen/QR`, `Eigen/SVD`, `Eigen/Eigenvalues` in
`src/`.
**Why:** (a) preserves the rule's intent (no outsourced structure or solving) without banning
unavoidable containers; (b) makes the from-scratch claim uniform — "all factorizations are
ours" is a cleaner and stronger statement than "except tiny ones".
**Limits:** the include gate cannot prevent *usage* of decomposition types pulled in
transitively (e.g. `Eigen/Geometry` internally includes SVD for umeyama); that residual gap is
covered by review, not tooling.
