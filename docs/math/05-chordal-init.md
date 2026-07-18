# 05 — Chordal initialization for pose-graph SLAM (M6)

*(Derive-first document for M6, written before any implementation. Sources: Carlone,
Tron, Daniilidis, Dellaert, "Initialization Techniques for 3D SLAM: a Survey on Rotation
Estimation and its Use in Pose Graph Optimization" (ICRA 2015) — the pipeline and the
chordal relaxation; Martinec & Pajdla (CVPR 2007) — the row-decoupled linear system;
Hartley, Trumpf, Dai, Li, "Rotation Averaging" (IJCV 2013) — metrics; Davenport's
q-method / Markley & Mortari, "Quaternion Attitude Estimation Using Vector Observations"
— the SVD-free projection; docs/math/01–02 for all group machinery. Structure and
derivations below are ours; closed forms taken from a source are cited at the point of
use, per the dependency policy.)*

## 0. Why this exists — the M5 evidence

M5 (docs/benchmarks/m5.md) showed both sparsam and GTSAM stalling in wrong basins on
every rotation-heavy 2D set (M3500b/c, INTEL, MIT) from odometry initialization, under
matched criteria. The committed plateaus are the baseline this milestone must beat.

The structural reason: in the PGO objective the **translations enter linearly given the
rotations** — the entire nonconvexity lives in the rotation variables. So: estimate the
rotations first by solving a *relaxation* of rotation averaging that is a linear least
squares problem, project the relaxed solution back to the group, then solve the (exactly
linear) translation problem, and hand the result to GN/LM as the initial values.

## 1. Rotation averaging and the chordal relaxation

Given relative rotation measurements `R̃ᵢⱼ` (one per edge, from the between
measurements), rotation averaging seeks absolute rotations `{Rᵢ ∈ SO(3)}` consistent
with them. The **chordal** cost uses the Frobenius (embedding) distance:

```
min_{Rᵢ ∈ SO(3)}  Σ_(i,j)∈E  ‖Rⱼ − Rᵢ R̃ᵢⱼ‖²_F                                (1.1)
```

Chordal vs geodesic (Hartley et al.): `‖R₁ − R₂‖_F = 2√2·sin(θ/2)` where θ is the
geodesic angle between them — a monotone reparameterization per edge, agreeing to first
order (up to scale) at small residuals. Minimizing (1.1) is still nonconvex because of
the SO(3) constraint; the chordal *relaxation* simply **drops it**:

```
min_{Mᵢ ∈ ℝ^{3×3}}  Σ_(i,j)∈E  ‖Mⱼ − Mᵢ R̃ᵢⱼ‖²_F                              (1.2)
```

— an unconstrained linear least squares in the 9n matrix entries.

### 1.1 Row decoupling (Martinec–Pajdla structure)

Look at (1.2) one **row** at a time. Writing `mᵢ⁽ᵃ⁾ ∈ ℝ³` for the a-th row of `Mᵢ`
(as a column vector), row a of `Mⱼ − Mᵢ R̃ᵢⱼ` is

```
(Mⱼ)ₐ,: − (Mᵢ)ₐ,: R̃ᵢⱼ   ⇔   mⱼ⁽ᵃ⁾ − R̃ᵢⱼᵀ mᵢ⁽ᵃ⁾                              (1.3)
```

The Frobenius norm sums rows independently, so (1.2) splits into **three identical
linear problems**, one per row index a, each over `x⁽ᵃ⁾ = (m₁⁽ᵃ⁾, …, m_n⁽ᵃ⁾) ∈ ℝ^{3n}`:

```
min_x  Σ_(i,j)∈E ‖xⱼ − R̃ᵢⱼᵀ xᵢ‖²                                             (1.4)
```

with the **same coefficient matrix** for all three — only the right-hand side differs
(through the gauge anchor, next). Assembling normal equations gives 3×3 blocks:
diagonal `Σ_j (R̃ᵢⱼR̃ᵢⱼᵀ) + deg·I = (deg_out + deg_in)·I` contributions (since
`R̃R̃ᵀ = I`) and off-diagonal `−R̃ᵢⱼ` blocks — an SPD (after anchoring), graph-Laplacian-
like system **with exactly the pose-graph block sparsity**.

### 1.2 Gauge and the right-hand side

(1.4) is invariant to a global rotation. Fix the anchor node (lowest key, matching the
M5 harness convention): `M₀ = I`, i.e. `m₀⁽ᵃ⁾ = eₐ`. Eliminating the anchored variable
moves its coupling terms to the RHS — this is the only place the three subproblems
differ (`eₐ` for a = 1, 2, 3).

### 1.3 Reuse — this is an M4 payoff, not new solver code

The normal equations of (1.4) have 3×3 blocks on the pose-graph sparsity pattern. That
is precisely what the M4 stack factors: **BlockPattern → AMD → symbolic → BlockCholesky,
one symbolic + one numeric factorization, three RHS back-substitutions.** No new linear
algebra is written for chordal initialization; the initializer is a *client* of
`linear/`. *(Implementation note, M6 exit review: the rotation and translation systems
share their sparsity and block sizes, but the implementation builds two independent
BlockLs instances — two orderings/symbolic analyses. Correct, mildly wasteful; sharing
is parked with the M8 linear-algebra work, the development log.)* (Weighting: Carlone et al. report unweighted or scalar-weighted chordal works
well in practice; M6 uses the unweighted form. A per-edge scalar weight is a trivial
hook — journaled as a deliberate simplification, revisit only with evidence.)

### 1.4 The 2D case (SO(2)) — needed to re-test on the M5 hard sets

For `R(θ) = [[c,−s],[s,c]]`, both columns carry the same two numbers, so relaxing entries
independently is wasteful and unnecessary: parameterize each node by its **first column**
`vᵢ = (cᵢ, sᵢ)`. Then, with `w = first column of Rᵢ R̃ᵢⱼ = R̃ᵢⱼ`-rotated `vᵢ` (linear in
`vᵢ`),

```
‖Rⱼ − Rᵢ R̃ᵢⱼ‖²_F = 2‖vⱼ − R(θ̃ᵢⱼ) vᵢ‖²                                       (1.5)
```

(the second column is the first rotated by 90°, contributing an identical term). So 2D
chordal is **one** linear system over ℝ^{2n} with 2×2 blocks, same sparsity, same anchor
treatment (`v₀ = (1,0)`), same M4 machinery. Projection to SO(2) is normalization of
`vᵢ` (the Frobenius-nearest rotation to a 2×2 matrix with column `v` is the one with
column `v/‖v‖`); `v ≈ 0` is fail-closed (§3.3).

## 2. Projection to SO(3) — SVD-free by design (ADR-5)

Each relaxed `Mᵢ` must be replaced by the nearest rotation:

```
Rᵢ = argmin_{R ∈ SO(3)} ‖R − Mᵢ‖²_F = argmax_{R ∈ SO(3)} tr(Rᵀ Mᵢ)           (2.1)
```

(expand the square; `‖R‖²_F = 3` and `‖Mᵢ‖²_F` are constant). The textbook answer is via
SVD (`R = U diag(1,1,det(UVᵀ)) Vᵀ`) — but **ADR-5 bans Eigen decompositions from core**,
and hand-rolling a robust 3×3 SVD is more code than the problem deserves. Instead we use
the classical attitude-determination result:

### 2.1 Davenport's q-method

(2.1) is Wahba's problem with `M` as the attitude-profile matrix (transpose conventions
vary across sources — the identity in test row 5 below is the binding definition, not
any source's notation). Parameterize `R(q)` by a unit quaternion
`q = (w, x, y, z)`; then `tr(R(q)ᵀ M)` is a **quadratic form** `qᵀ K(M) q` in q, with
the symmetric 4×4 matrix (Davenport; adapted to our w-first, Hamilton, w ≥ 0 convention
of doc 01 §4):

```
K(M) = [[ tr(M),        zᵀ                 ],
        [ z,            M + Mᵀ − tr(M)·I₃ ]],    z = (M₃₂−M₂₃, M₁₃−M₃₁, M₂₁−M₁₂) (2.2)
```

*(Derivation: substitute the quaternion rotation matrix R(q) of doc 01 (4.1) into
tr(RᵀM) and collect the quadratic terms; z is the vee of M − Mᵀ. We verified the
collection symbolically once by expanding tr(R(q)ᵀM) − qᵀKq ≡ 0; the gate re-verifies
numerically.)*

Maximizing `qᵀKq` over `‖q‖ = 1` is a symmetric eigenproblem: **the optimal quaternion
is the eigenvector of K(M) for its largest eigenvalue**, and it automatically yields a
*proper* rotation — including when `det(M) < 0`, where the SVD route needs the det
correction. Sign ambiguity `±q` is absorbed by the doc-01 `w ≥ 0` canonicalization.

### 2.2 Computing the top eigenvector without a library

Power iteration on the shifted matrix `K' = K + λI` with `λ = ‖K‖_∞` (Gershgorin bound
⇒ `K' ⪰ 0` and the top eigenvalue of K stays top in K'):

```
q₀ = (1,0,0,0);   qₖ₊₁ = K'qₖ / ‖K'qₖ‖;   stop when ‖qₖ₊₁ − qₖ‖ < ε_proj      (2.3)
```

> **Correction (2026-07-11, M6 exit review — the development log):** this section originally
> accepted any converged iterate with `tr(R(q)ᵀM) > 0` and claimed a non-positive trace
> meant "no usable orientation". Both halves were wrong: every eigenvector of K is a
> fixed point of power iteration, so convergence certifies nothing about *top-ness*;
> and `max_R tr(RᵀM) = σ₁+σ₂±σ₃ > 0` for every `M ≠ 0`, so a non-positive trace never
> means ambiguity — it always means a wrong eigenvector. The review exhibited both
> failure modes: `diag(3,−1,−1)` returned the identity (trace 1) instead of
> `diag(1,−1,−1)` (trace 5), and a family of exact 180° rotations was orthogonal to all
> three original start vectors and got REJECTED. The corrected acceptance rule is a
> certificate: λ is the top eigenvalue of symmetric K **iff** `(λ+tol)·I − K ⪰ 0`,
> checked with our own 4×4 Cholesky; a failed certificate restarts power iteration from
> the converged iterate mixed with a generic direction (which re-injects the missing
> top component). Kept per the "documented, not deleted" rule; the bullets below are
> updated in place to the corrected scheme.

- Convergence is linear with ratio `(λ₂+λ)/(λ₁+λ)`. For `M` near a rotation the spectrum
  of K is approximately `{tr-related gap ≈ 2}` wide — fast in the intended regime.
- **Start-vector failure**: if `q₀` is (numerically) orthogonal to the top eigenspace,
  restart from a perturbed iterate (see the correction above — generic directions, not
  the axis-aligned list originally proposed here).
- **Fail-closed**: no certified top eigenpair within the restart budget, or `‖K'q‖ ≈ 0`
  ⇒ throw. `M = 0` is caught exactly by the Gershgorin-shift guard.
- ε_proj = 1e−14 (unit-norm iterates; two extra iterations are free at 4×4).

### 2.3 Contract for the projection

| # | Property | Check |
|---|---|---|
| 1 | `project(R) = R` for random rotations | to 1e−12 |
| 2 | `project(αR) = R` for α ∈ {0.1, 10} | scale invariance of (2.1) |
| 3 | `project(M)` beats every sampled rotation: `tr(project(M)ᵀM) ≥ tr(RₛᵀM)` over ≥1e3 random `Rₛ` | brute-force optimality witness |
| 4 | `det(M) < 0` inputs (e.g. `diag(1,1,−1)·R`) still yield proper rotations | det = +1 to 1e−12 |
| 5 | `qᵀK(M)q = tr(R(q)ᵀM)` for random q, M | the (2.2) collection, numerically |
| 6 | fail-closed on `M = 0` | throws |

## 3. Translation initialization — exactly linear

Given rotations `{Rᵢ}` and relative translation measurements `t̃ᵢⱼ`:

```
min_{tᵢ}  Σ_(i,j)∈E ‖tⱼ − tᵢ − Rᵢ t̃ᵢⱼ‖²                                      (3.1)
```

This *is* the translation part of the PGO objective with rotations frozen (no
approximation, no relaxation). Normal equations: identity ±blocks (a scaled graph
Laplacian ⊗ I₃) on the same block sparsity; anchor `t₀ = 0`; **same M4 machinery, one
more factor + one solve** (RHS from `Rᵢ t̃ᵢⱼ`). Unweighted, matching §1.3's decision.

The chordal-initialized values are then `Xᵢ = (Rᵢ, tᵢ)` — handed to GN/LM exactly like
any other initial guess. The initializer never touches solver internals.

### 3.1 Pipeline and cost

parse → §1 rotation LS (1 numeric factorization + 3 RHS; 2D: 1 RHS) → §2 projection
(n independent 4×4 eigenproblems) → §3 translation LS (1 factorization + 1 RHS) →
`Values` → GN/LM. Total cost ≈ two sparse factor+solves on the pose-graph pattern —
about the price of **one** GN iteration; negligible against the iterations it saves
(M5 hard sets: 200-iteration caps without it).

### 3.2 Failure modes (documented, fail-closed)

- **Disconnected graph**: the anchored normal matrix is singular ⇒ our Cholesky reports
  non-SPD ⇒ throw (the M4 fail-closed path, no new code).
- **Projection stall / zero block** (§2.2) ⇒ throw.
- Chordal init is a *heuristic* for the nonconvex problem — it carries no optimality
  certificate. The supportable claim is empirical: it moves the M5-style hard sets into the
  refinement basin (the M6 exit experiment), not that it always does.

## 4. SE(3) completion — what M6 adds beyond initialization

- `PriorFactor<SE3>` / `BetweenFactor<SE3>`: **no new derivation** — doc 02 (2.7)–(2.9)
  are group-generic (`Jr⁻¹`, `Ad` from doc 01 §5, translation-first `ξ = (ρ, φ)`); M6
  instantiates the templates and registers both in the Jacobian gate (500 random
  linearization points each, tolerances per doc 01 §8's SE(3) rows: the `Jl⁻¹·t`
  conditioning allows 1e−11 where SE(2) holds 1e−12).
- **3D g2o conventions** (`VERTEX_SE3:QUAT id x y z qx qy qz qw`;
  `EDGE_SE3:QUAT i j x y z qx qy qz qw` + 21 upper-triangular entries of a 6×6 Ω):
  the file stores quaternions **(x,y,z,w)-last** — ours are w-first (doc 01) — and the
  6×6 information is over a **translation-first** error whose rotational coordinates are
  quaternion-based, not our so(3) φ. GTSAM's `Pose3` tangent is `(ω, v)`
  **rotation-first**. The M5 lesson is binding here: **conventions are pinned by probe,
  not folklore.** Before any 3D benchmark row is published, a single-edge synthetic file
  goes through our reader and `gtsam.readG2o(…, is3D=True)` with (a) rotation-only and
  (b) translation-only perturbations, and the χ² ratios pin both the information-block
  ordering and any quaternion-vs-log rotational-coordinate factor (small-angle: factor
  ≈ 2 per rotational coordinate if quaternion vector parts are used, i.e. ≈ 4 in Ω).
  The probe result and the adopted mapping land in the M6 design doc + m6.md, like the
  M5 Pose2-chart probe.
- **io seam**: the 2D reader hardcodes SE2 in five places (M5 review, the development log). The
  seam decision (template-on-group vs shared detail core) is an engineering contract —
  it belongs to the M6 *design* doc, decided **before** `pose_graph_3d` is written. This
  math doc only fixes what the readers must produce: gauge-neutral `{FactorGraph,
  Values}`, fail-closed per the M5-hardened contract (unknown tags, negative ids).

## 5. Test contract (what must exist before M6 exits)

| # | Test | Criterion |
|---|---|---|
| 1 | Projection battery (§2.3, rows 1–6) | as tabled |
| 2 | Noise-free exact recovery, 2D and 3D: random connected graphs (chain + random loop closures), measurements from ground-truth poses, chordal init | recovered poses match ground truth up to gauge: χ²(init) < 1e−18·scale |
| 3 | Noisy recovery: same graphs, calibrated noise | χ²(chordal init) ≪ χ²(odometry init); GN from chordal converges |
| 4 | Disconnected graph | throws (fail-closed) |
| 5 | Jacobian gate: `PriorFactor<SE3>`, `BetweenFactor<SE3>` | analytic vs central difference, 500 pts, doc-01 §8 tolerances |
| 6 | The M6 money experiment: ≥1 3D dataset where odometry-init GN/LM fails and chordal-init GN/LM converges | committed to docs/benchmarks/m6 |
| 7 | M5 regression: chordal init on M3500b/c, INTEL, MIT vs the committed M5 plateaus | table in m6.md — the M5 plateaus are the baseline |

Benchmark rows follow the benchmark protocol as amended through M5: median-of-5 timing, matched
criteria **including every λ knob** (the M5 λ-ceiling lesson is now standing practice),
per-iteration histories, losses first.

## 6. Exit criteria mapping (milestone M6)

- χ² parity with GTSAM on all six 3D datasets (sphere-a, torus, cube, garage, cubicle,
  rim) — parity on mutually-converged runs, per the e19 amendment.
- The odometry-fails / chordal-succeeds experiment committed (test 6 above).
- Chordal re-tested on the M5 rotation-heavy 2D sets (test 7) — this is why §1.4 exists.
