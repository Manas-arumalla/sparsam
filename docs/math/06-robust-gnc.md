# 06 — Robust estimation: M-estimators, IRLS, and Graduated Non-Convexity (M7)

*(Derive-first document for M7, written before any implementation. Sources: Zhang,
"Parameter estimation techniques: a tutorial with application to conic fitting" (1997)
and Barfoot §5 for classical M-estimation; Black & Rangarajan, "On the unification of
line processes, outlier rejection, and robust statistics" (IJCV 1996) — the
outlier-process duality; Yang, Antonante, Tzoumas, Carlone, "Graduated Non-Convexity for
Robust Spatial Perception" (RA-L 2020, arXiv:1909.08605) — the GNC surrogates and
schedules; Triggs et al., "Bundle Adjustment — A Modern Synthesis" for the
weighted-Hessian approximation. Derivations below are ours in our conventions; closed
forms taken from a source are cited at the point of use, per the dependency policy.)*

## 0. Why this exists — and the convention it must respect

Everything so far minimizes the UNHALVED whitened sum of squares (doc 02):

```
χ²(X) = Σᵢ ‖r̃ᵢ(X)‖²,     r̃ᵢ = Wᵢ rᵢ,   eᵢ := ‖r̃ᵢ‖ ≥ 0                      (6.1)
```

A single wrong loop closure contributes eᵢ² — quadratically unbounded — and drags the
whole MAP solution arbitrarily far (the Gaussian likelihood has exponentially thin
tails; one outlier outweighs any number of inliers). M7 replaces the per-factor cost by
a robust kernel ρ applied to the whitened residual NORM:

```
F(X) = Σᵢ ρ(eᵢ(X)),        ρ(e) = e²  recovers (6.1)                          (6.2)
```

Binding convention: ρ acts on e (not e², not e²/2), and the least-squares case is
ρ(e) = e² UNHALVED — every closed form below is adapted to this so that χ², the
solvers' accept tests, and the benchmark records stay directly comparable. (GTSAM and
most papers use ½e²; halving conventions are where robust-kernel implementations
silently diverge — the kernel unit anchors in §7 pin ours.)

## 1. IRLS: robust minimization as reweighted least squares

Differentiate (6.2) along a tangent direction. With J̃ᵢ = ∂r̃ᵢ/∂δ (doc 02) and
∂eᵢ/∂δ = (r̃ᵢᵀ/eᵢ) J̃ᵢ for eᵢ > 0:

```
∂F/∂δ = Σᵢ ρ'(eᵢ) · (r̃ᵢᵀ/eᵢ) J̃ᵢ = Σᵢ 2wᵢ · r̃ᵢᵀ J̃ᵢ,     wᵢ := ρ'(eᵢ)/(2eᵢ)   (6.3)
```

This is EXACTLY the gradient of the weighted least-squares cost Σᵢ wᵢ‖r̃ᵢ‖² with the
weights held constant. Hence the IRLS scheme: at each outer linearization, evaluate
wᵢ from the current residuals, scale the whitened residual and Jacobian by √wᵢ, and
run the standard GN/LM machinery unchanged:

```
r̃ᵢ ← √wᵢ · r̃ᵢ,   J̃ᵢ ← √wᵢ · J̃ᵢ      (weights constant within the iteration)  (6.4)
```

- ρ(e) = e² gives wᵢ ≡ 1 — the pipeline degenerates to doc 02 exactly.
- A fixed point of IRLS is a stationary point of F: (6.3) vanishes iff the weighted
  normal equations' gradient vanishes with the fixed-point weights.
- **Hessian approximation (deliberate, documented):** the true Hessian of F carries a
  ρ''-term; we keep only the reweighted Gauss–Newton term Σ 2wᵢ J̃ᵢᵀJ̃ᵢ (Triggs' standard
  choice). For non-convex kernels ρ'' < 0 in the tail, so the dropped term can only
  make our approximation MORE positive-definite — LM's damping absorbs the difference.
  No "Triggs correction"; journaled as a deliberate simplification.
- eᵢ = 0: define wᵢ = lim_{e→0} ρ'(e)/(2e) — finite and equal to ρ''(0)/2 for every
  kernel below (= 1 in our convention); implemented as the analytic limit, not a
  division.

χ² bookkeeping (binding): the solvers' accept/convergence tests (doc 03) operate on
the ROBUST cost F, not the raw χ². `linearize` returns F = Σρ(eᵢ); the raw χ² is still
recorded per iteration for the benchmark record (both numbers are recorded; only F
drives decisions).

## 2. The classical kernels (our convention: LS is ρ(e) = e², threshold c > 0)

| Kernel | ρ(e) | w(e) = ρ'(e)/(2e) | tail behavior |
|---|---|---|---|
| L2 (baseline) | e² | 1 | quadratic — not robust |
| **Huber** | e² if e ≤ c; 2c·e − c² else | 1 if e ≤ c; c/e else | linear — bounded influence |
| **Cauchy** | c²·ln(1 + e²/c²) | 1 / (1 + e²/c²) | logarithmic — redescending influence |
| **Geman–McClure** | c²e² / (c² + e²) | c⁴ / (c² + e²)² | bounded ρ — hard redescender |

Derivations (each two lines from ρ' — recorded so the anchors in §7 are checkable):
- Huber: ρ' = 2e (e≤c), 2c (e>c) ⇒ w = 1, c/e. Continuous and C¹ at e = c ✓.
- Cauchy: ρ' = c²·(2e/c²)/(1+e²/c²) = 2e/(1+e²/c²) ⇒ w = 1/(1+e²/c²).
- GM: ρ' = 2ec²·c²/(c²+e²)² ⇒ w = c⁴/(c²+e²)². ρ(∞) = c² — an outlier's influence on
  the gradient vanishes; also the reason plain GM is hopeless from a bad init (the
  cost is flat in the tails — exactly what GNC fixes).

Threshold semantics: c is in WHITENED units (σ-normalized). c = 1 marks residuals at
1σ; the standard practical choice for a χ²-distributed 3/6-dof residual norm is the
95% quantile (2D pose residual, 3 dof: c² = 7.815; 3D, 6 dof: c² = 12.59). The bench
reports c explicitly per experiment — never tuned per dataset (§9 discipline).

## 3. Black–Rangarajan duality — why IRLS is principled, and the bridge to GNC

Every kernel above admits an OUTLIER-PROCESS form (Black & Rangarajan 1996): a joint
cost over the state and per-factor latent weights sᵢ ∈ [0, 1],

```
F(X) = Σᵢ ρ(eᵢ)  =  min_{s∈[0,1]ⁿ} Σᵢ [ sᵢ·eᵢ² + Ψ(sᵢ) ]                       (6.5)
```

where Ψ penalizes down-weighting. Minimizing the bracket over sᵢ at fixed eᵢ recovers
sᵢ* = w(eᵢ) — the IRLS weight — so IRLS is exact alternating minimization of (6.5):
solve-for-X (weighted LS) / solve-for-s (closed form). For Geman–McClure the penalty
is (derived by Legendre-style inversion of s* = c⁴/(c²+e²)², then substituting back):

```
Ψ_GM(s) = c²·(√s − 1)²                                                          (6.6)
```

Check: ∂/∂s [s·e² + c²(√s−1)²] = e² + c²(1 − 1/√s) = 0 ⇒ √s = c²/(c²+e²) ⇒
s* = c⁴/(c²+e²)² ✓, and s*·e² + Ψ(s*) = c²e²/(c²+e²) = ρ_GM(e) ✓.

The duality matters for two reasons: it makes the "weights" interpretable as soft
inlier probabilities (the precision/recall metric of §8 thresholds them), and GNC is
defined by deforming Ψ.

## 4. Graduated Non-Convexity (Yang et al., RA-L 2020)

Redescending kernels give strong robustness but a hopeless landscape: from odometry
init, outlier residuals sit on the flat tail and the optimizer never re-weights them.
GNC fixes this with a SURROGATE FAMILY ρ_μ that starts convex and is annealed toward
the target kernel, alternating (6.5) at each μ.

### 4.1 GNC-GM

Surrogate (Yang et al. eq. 9, adapted to our unhalved convention — μ ≥ 1):

```
ρ_μ(e) = μ c² e² / (μ c² + e²)                                                  (6.7)
w_μ(e) = ( μ c² / (μ c² + e²) )²                                                (6.8)
```

- μ → ∞: ρ_μ(e) → e² (convex LS — every factor an inlier).  μ = 1: ρ₁ = ρ_GM exactly.
- Schedule (from the paper, cited): initialize μ₀ = 2·e_max²/c² where e_max is the
  largest whitened residual norm at the initial values (this makes the FIRST problem
  effectively convex for every observed residual); after each inner convergence,
  μ ← μ / 1.4; stop when μ ≤ 1 (clamp the final solve at exactly μ = 1).
- Derivation of (6.8) from (6.7): ρ_μ' = 2e·(μc²)²/(μc²+e²)² ⇒ w = ρ'/(2e) ✓ — the
  same IRLS machinery, weights parameterized by μ.

### 4.2 GNC-TLS

Target: truncated least squares, ρ_TLS(e) = min(e², c²) — inliers quadratic, outliers
pay a constant. The Black–Rangarajan weights for the TLS surrogate have a CLOSED-FORM
three-branch solution (Yang et al. eq. 14, cited, adapted to our convention):

```
w_μ(e) = 1                                    if e² ≤ c²·μ/(μ+1)
       = c/e · √(μ(μ+1)) − μ                  if c²·μ/(μ+1) < e² < c²·(μ+1)/μ
       = 0                                    if e² ≥ c²·(μ+1)/μ                (6.9)
```

- μ → 0⁺: the middle band covers everything — near-convex. μ → ∞: a hard 0/1 gate at
  e = c — exact TLS. (Note the direction is OPPOSITE to GM's μ.)
- Schedule (paper, cited): μ₀ = c² / (2·e_max² − c²) (clamped positive; if e_max ≤ c
  the problem is outlier-free and GNC degenerates to one LS solve), then μ ← 1.4·μ
  per outer step; stop when the weights stabilize (Σ|Δwᵢ| < ε_w) or μ exceeds a cap.
- TLS weights hit EXACT zeros — outliers are cleanly excluded, which is what makes
  the precision/recall metric crisp (§8).

*(Implementation amendment, the development log: inner solves during the anneal are CAPPED
(default 20 LM iterations) — alternating minimization needs improvement per μ-stage,
not exactness, and Yang et al. likewise run few inner iterations per stage; only the
final stage (μ = 1 / weights stable) runs the full inner budget. The uncapped version
spent 434 s per M3500 row and still exhausted the outer budget because every anneal
stage inherited our LM's known M3500 plateau-crawl.)*

### 4.3 What GNC needs from the existing stack — and gets for free

Each GNC outer step is "re-linearize with new constant weights, run GN/LM to
convergence". The M4 caller-owned-backend seam (`optimize(graph, initial, lin)`)
exists precisely so the μ-loop reuses ONE backend: the graph structure never changes
across μ (weights scale values, not sparsity), so pattern/ordering/symbolics are
built once for the entire anneal. This was parked at M3/M4 with "GNC (M7)" as the
named trigger — this is the trigger firing.

## 5. Implementation contract (details belong to the design doc; the math fixes these)

- **RobustNoise decorates GaussianNoise**: whitening stays Gaussian (WᵀW = Ω); the
  kernel applies AFTER whitening, to e = ‖r̃‖, as the √w scaling of (6.4). Robust
  kernels never touch Jacobian STRUCTURE — the factor gate (doc 02 §6) is unaffected
  because weights are constants at each linearization point (the gate perturbs X, and
  w is re-evaluated consistently on both analytic and numeric sides).
- The robust objective F is what `linearize` returns and what accept/convergence
  tests consume; raw χ² additionally recorded per iteration (complete per-iteration histories).
- GNC is an OUTER loop (policy object) over GN/LM, owning μ, the schedule, per-factor
  weights, and the stopping rule; it must expose the final weights (the inlier
  classification) to the bench.
- Anchor priors are NEVER robustified (the gauge must not be down-weightable).
- Fail-closed: e_max = 0 (all-zero residuals), non-finite residuals, or a μ-schedule
  that fails to terminate within a fixed outer-iteration budget all throw.

## 6. Failure modes (documented up front)

- Huber/Cauchy from odometry init on high-outlier problems: bounded influence is not
  zero influence — expect degradation above ~30–50% outliers (this is the experiment,
  not a surprise).
- GNC with c mis-set: c too small reclassifies inliers as outliers (recall drops);
  c too large admits outliers (precision drops). c is fixed a priori from the χ²
  quantile — no per-dataset tuning, and the sensitivity is reported.
- GNC on a problem whose INLIER graph is disconnected after outlier removal: the
  final weighted system goes singular — surfaced by the existing fail-closed Cholesky
  path; reported as an explicit failure row.
- Redescending kernels + GN (no damping): a large re-weighting step can overshoot;
  the M7 bench runs GNC over LM by default and reports the GN variant separately.

## 7. Test contract (what must exist before M7 exits)

| # | Test | Criterion |
|---|---|---|
| 1 | Kernel anchors, hand-computed: for c = 2, e ∈ {0, 1, 2, 3, 10}: ρ and w for Huber/Cauchy/GM (e.g. Huber ρ(3)=2·2·3−4=8, w=2/3; Cauchy w(2)=1/2; GM ρ(∞)→c²) | exact to 1e−12 |
| 2 | w(0) analytic limit = 1 for all kernels (no division blowup) | exact |
| 3 | IRLS fixed point = analytic minimizer on a 1-dof scalar problem with one planted outlier (weighted-mean closed form) | 1e−10 |
| 4 | (6.5)/(6.6) duality: for random e, min over s of the bracket equals ρ_GM(e), argmin equals w_GM(e) | 1e−12 |
| 5 | GNC-GM surrogate endpoints: ρ_μ → e² (μ = 1e8, relative) and ρ₁ = ρ_GM (exact) | 1e−6 / 1e−12 |
| 6 | GNC-TLS weight branches: hand-computed w at band edges; exact 0/1 outside | 1e−12 |
| 7 | Robust linearization correctness — *amended at implementation: IRLS freezes w at the linearization point, so the correct check is (a) the unscaled Jacobian gate (unchanged, every factor type) plus (b) the EXACT identity linearize(kernel) = √w(‖r̃‖)·linearize(plain); gating the unfrozen derivative would test a Jacobian IRLS deliberately does not use* | identity to 1e−15 |
| 8 | Synthetic contaminated loop-closure chain (fixed seeds, known outlier set): GNC-TLS recovers the exact inlier set; final χ² over TRUE inliers ≈ outlier-free solve | classification exact; χ² 1e−6 rel |
| 9 | Vanilla/Huber/GNC degradation battery on the synthetic chain at 10/30/50/70% outliers | monotone story recorded, GNC flat to ≥70% |

## 8. The benchmark protocol (milestone M7, run under §9 as amended)

Outlier injection on M3500, INTEL, sphere-a (post-chordal-init where applicable —
initialization quality and robustness are SEPARATE axes, so the bench reports both
odometry-init and chordal-init variants): random / local / clustered false loop
closures per Sünderhauf's taxonomy, ratios {10, 20, …, 80}%, fixed seeds committed.
Metrics per (dataset, method, ratio): final χ² over true inliers, ATE proxy via the
committed trajectories, and **precision/recall of inlier classification** (GNC: final
weights thresholded at ½; Huber/Cauchy: w threshold reported as the closest analog).
Baseline: GTSAM's Huber under identical injections (its GNC is not in the pinned
wheel — reported as a scope note, not hidden).

## 9. Exit criteria mapping (milestone M7)

- GNC survives ≥70% random outliers on M3500 (matching the paper's qualitative claim)
  where Huber and vanilla break — committed comparison table + plots.
- Precision/recall curves committed for all three injection patterns.
- All §7 tests green; robust factors in the Jacobian gate; sanitizers green.
