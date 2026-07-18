# 03 — Gauss-Newton and Levenberg-Marquardt on manifolds

*M3 derivation doc. §§1–4 written before the implementation (the dependency policy); amended at the M3
exit review: §2 gained the λ₀ override, §3 the plateau rule (3.5) and
the documented LM stall exit, §4 the exact relinearization/record semantics, §5 the
measured pins — measured values are post-implementation by nature and are marked as such.
Sources: Nocedal & Wright ch. 10; Madsen, Nielsen & Tingleff,* Methods for Non-Linear
Least Squares Problems *(2004) — the LM damping schedule; doc
[02](02-factor-graphs-linearization.md) for `(H, b)`.*

## 1. Gauss-Newton as iterated linearized MAP

At iterate `X`, doc 02 (2.5) gives the quadratic model of `½χ²` in the stacked tangent step:

```
m(δ) = ½χ²(X) − bᵀδ + ½ δᵀHδ ,     H = J̃ᵀJ̃ ,  b = −J̃ᵀr̃                     (3.1)
```

GN minimizes `m`: solve `Hδ = b` (our dense Cholesky at M3 scale), update `X ← X ⊞ δ`,
repeat. `H` is the exact Hessian of the *linearized* problem — GN drops the residual-
curvature term `Σ r̃ₖ·∂²r̃ₖ` of the true Hessian, which vanishes at a zero-residual optimum:
near-quadratic convergence on small-residual problems, but **no descent guarantee far from
the optimum** — `δ` can overshoot where the linearization is invalid. That failure mode is
real on pose graphs with large orientation errors (regression-tested at M3).

## 2. Levenberg-Marquardt: damped GN

Replace the model step by the *damped* system

```
(H + λI) δ = b                                                              (3.2)
```

- `λ → 0`: GN step. `λ` large: `δ ≈ b/λ` — a short gradient-descent step.
- `H + λI` is SPD for any `λ > 0` even when `H` is singular (gauge freedom before a prior
  is anchored) — Cholesky cannot fail with sufficient damping.
- Levenberg form (`λI`) chosen over Marquardt (`λ·diag(H)`) for M3: simpler to reason about,
  adequate for well-scaled pose graphs; the Marquardt variant is revisited at M8 where BA
  intrinsics blocks are badly scaled (noted in ADR-4's Jacobi-scaling plan).

**Gain ratio and the Nielsen schedule.** Accept/reject on the ratio of actual to predicted
decrease:

```
ρ = (χ²(X) − χ²(X ⊞ δ)) / (δᵀ(λδ + b))                                      (3.3)
```

The denominator is the model decrease `2(m(0) − m(δ))` for the damped step, always ≥ 0
(derivation: substitute (3.2) into (3.1); `2(m(0)−m(δ)) = δᵀ(λδ + b)`). Schedule (Nielsen):

```
ρ > 0 (accept):  λ ← λ·max(⅓, 1 − (2ρ−1)³) ,  ν ← 2
ρ ≤ 0 (reject):  λ ← λ·ν ,  ν ← 2ν    (keep X, re-solve with heavier damping)  (3.4)
```

Smooth near-GN behavior when the model is good (ρ ≈ 1), rapid fallback to gradient descent
when it isn't. Initial `λ₀ = max(τ·max(diag H), λ_min)` with `τ = 1e−5` and `λ_min = 1e−12`
(guards an all-zero diagonal, where `λ ← λ·ν` could never leave 0); callers may override λ₀
directly (`LmParams::initialLambda`) — the warm-start hook GNC's repeated inner solves need
at M7. The shrink polynomial `max(⅓, 1 − (2ρ−1)³)` is exposed as a free function
(`nielsenShrinkFactor`) and pinned pointwise by a unit test: the exit-review mutation probe
showed exponent/threshold mutants survive every end-to-end toy.

## 3. Convergence criteria (shared by GN and LM)

Declare convergence when ANY of:

1. `‖b‖∞ < ε₁` — first-order optimality (gradient of ½χ², doc 02 sign anchor), `ε₁ = 1e−10`;
2. `‖δ‖ < ε₂` over an **accepted** step, `ε₂ = 1e−12`. Accepted matters: a heavily damped
   LM step shrinks as `‖b‖/λ`, so testing the raw damped step would classify a stall (λ
   grown through rejections, gradient large) as convergence — found in the exit review;
3. relative χ² decrease `< ε₃` over an accepted step, `ε₃ = 1e−12`;
4. **plateau rule**: a *rejected* (uphill) step whose increase is `< ε₃` relatively, or
   below double-precision resolution absolutely (`10⁻¹⁵`) with a near-zero gradient
   (`‖b‖∞ < √ε₁`), is the rounding floor of the objective — convergence at the previous
   iterate, not divergence:

```
plateau(χ², χ²', ‖b‖∞) := (χ² − χ²')/χ² > −ε₃  ∨  (χ²' − χ² ≤ 10⁻¹⁵ ∧ ‖b‖∞ < √ε₁)   (3.5)
```

Without (3.5), outcomes at the χ² floor are FP-luck: on the noiseless toys (χ² ~ 1e−22,
where every difference is rounding) GN reported "divergence" *at the optimum*, and LM
doubled λ forever and reported a stall on a solved problem — both observed in the exit
review when the toy generator changed the floor's bit pattern.

Failure exits, reported explicitly with `converged = false`: max iterations; (GN) Cholesky
failure or a non-plateau χ² increase — GN has no recovery mechanism and does not backtrack;
(LM) `λ > λ_max = 1e12` with no plateau — a genuine stall where no damping produces an
acceptable step (this exit exists in the implementation and is part of the contract; the
original claim that "LM fails only via max-iterations" was wrong and is corrected here).

## 4. The iteration loop (both solvers, shared shape)

```
(H, b) ← linearize(X)                       # backend seam: M4 swaps this type, not the loop
loop:
  if ‖b‖∞ < ε₁: converged
  solve (H [+ λI]) δ = b                    # our Cholesky; LM retries on failure
  candidate X' = X ⊞ δ                      # Values::retract — never vector addition
  GN: accept iff χ²' ≤ χ² (else plateau (3.5) or recorded divergence)
  LM: accept iff ρ > 0, update λ per (3.4)
  record (iteration, χ²_candidate, λ, accepted, seconds)
  on accept: X ← X', re-linearize (H, b)    # REJECTED steps reuse (H, b) — λ changed, not X
```

Record semantics (the raw material for the committed convergence plots, M3 exit criterion):
row 0 is the initial state; **rejected rows carry the rejected candidate's χ²** — a plot
that shows only retained χ² hides exactly the behavior the history exists to expose;
`seconds` is per-iteration wall time (the M5 harness hook). The linear system lives behind
`linear::DenseBackend` (linearize / solveDamped) so M4's block-sparse backend replaces one
type; GN linearizes at the candidate directly — the χ² for the accept test and the next
iteration's `(H, b)` come from one pass, and on rejection GN returns anyway.

## 5. Test contract (M3, amended at exit — measured values are post-implementation pins)

Scenarios are single-sourced in `tests/toy_problems.hpp` (used by tests AND the benchmark
example) and are **deterministic across compilers and standard libraries** (hand-rolled
Box-Muller over raw mt19937_64 output; sequenced draws — std::normal_distribution and
C++ argument evaluation order are both implementation-defined, found in the exit review).

| # | Check | Criterion |
|---|---|---|
| 1 | GN on the noiseless 60-pose SE(2) loop (odometry + 5 distinct closures), init ~0.3 rad/0.5 m | final χ² < 1e−16, ≤ 10 iterations (measured 6) |
| 2 | LM on the same problem | same, ≤ 15 iterations (measured 12) |
| 3 | Noisy variant | GN/LM agree to 1e−6 rel; value pinned: χ² = 8.2296 ± 0.01, and χ²/dof ∈ (0.1, 3) with dof = 24 |
| 4 | LM-recovers regression (`kHardInitSeed`, provenance: deterministic seed scan) | GN `converged=false` with the divergent row recorded `accepted=false` and χ² > 1e6; LM converged, χ² < 1e−12, ≤ 40 iterations |
| 5 | Gauge-singular graph (no prior, via the generator's `includePrior=false`) | GN reports failure; LM χ² < 1e−16 |
| 6 | History invariants, BOTH solvers: row 0 = initial state; `iterations == history.back().iteration`; accepted rows non-increasing; **rejected rows non-decreasing** (a decreasing candidate must be accepted — kills acceptance-threshold mutants); LM rows λ > 0. ρ-denominator positivity is enforced in-loop by a debug assert + explicit reject (not a silent clamp) | `expectHistoryInvariants` |
| 6b | `nielsenShrinkFactor` pinned pointwise at ρ ∈ {0.1, 0.5, 0.9, 1, 2} | exact values |
| 7 | 1D chain (linear least squares, milestone M3): GN converges in ≤ 2 iterations to χ² < 1e−20 — the §1 quadratic-rate witness; its factors pass the factor gate | `GaussNewton.OneStepOnLinearChain` |
| 8 | Convergence histories written to CSV (with rejected candidates' χ² and per-iteration seconds), plots committed, regeneration commands documented | `docs/benchmarks/m3/` + m3.md |

## 6. Attribution

GN/LM theory: Nocedal & Wright; the (3.3)/(3.4) schedule follows Madsen–Nielsen–Tingleff
(their eq. 2.21). The `2(m(0)−m(δ)) = δᵀ(λδ+b)` identity re-derived here. No implementation
code consulted.
