# 02 — Factor graphs, MAP estimation, and linearization

*M2 derivation doc, written before the implementation (the dependency policy). Covers everything
`src/sparsam/graph/`, `src/sparsam/slam/` (first factors), and the dense `(H, b)` assembly
implement. Sources: Dellaert & Kaess,* Factor Graphs for Robot Perception *(2017); Barfoot
ch. 4; conventions and derivative rules from [01-lie-groups.md](01-lie-groups.md) (§0, §1.1).*

## 1. From MAP to nonlinear least squares

State `X = {x₁, …, xₙ}` (each `xᵢ` on a manifold), measurements `Z = {z₁, …, zₘ}`, each
depending on a small subset `Xₖ ⊂ X`. With independent measurements, the posterior factorizes

```
p(X | Z) ∝ p(X) · ∏ₖ p(zₖ | Xₖ)                                              (2.1)
```

— a **factor graph**: variables on one side, factors (measurement likelihoods and priors) on
the other; each factor touches only its own variables. With Gaussian noise
`zₖ = hₖ(Xₖ) ⊞ εₖ`, `εₖ ~ N(0, Σₖ)`, the MAP problem becomes nonlinear least squares:

```
X* = argmax p(X|Z) = argmin ½ Σₖ ‖rₖ(Xₖ)‖²_Σₖ ,   rₖ(Xₖ) = hₖ(Xₖ) ⊟ zₖ       (2.2)
```

where `‖r‖²_Σ = rᵀΣ⁻¹r` (Mahalanobis) and `⊟` is the manifold difference of doc 01 §6. For
group-valued measurements the residual is `r = log(z⁻¹·h(X))` — a tangent vector.

## 2. Whitening

Factor `Σ⁻¹ = WᵀW` (any square root; we use `W = L⁻¹` from our own Cholesky `Σ = LLᵀ`, or
`W = diag(1/σᵢ)` for diagonal models). Then `‖r‖²_Σ = ‖W r‖²` — every factor contributes an
ordinary sum of squares of the **whitened** residual `r̃ = W r` with whitened Jacobians
`J̃ = W J`. The noise model owns `W`; factors expose unwhitened `(r, J)` and the base class
whitens. The total objective and its value at a point:

```
χ²(X) = Σₖ ‖r̃ₖ‖²      (we report χ², minimize ½χ²)                          (2.3)
```

## 3. Linearization and the normal equations

Right-perturb every variable: `xᵢ ⊞ δᵢ` (doc 01 §0). First order,

```
rₖ(X ⊞ δ) ≈ rₖ + Σᵢ∈ₖ Jₖᵢ δᵢ ,   Jₖᵢ = ∂rₖ/∂δᵢ   (analytic, per §4 below)     (2.4)
```

Minimizing `½ Σₖ ‖r̃ₖ + J̃ₖ δ‖²` over the stacked `δ ∈ R^D` (D = Σ dof) gives the normal
equations

```
H δ = b ,   H = Σₖ J̃ₖᵀ J̃ₖ = JᵀΣ⁻¹J ,   b = −Σₖ J̃ₖᵀ r̃ₖ                        (2.5)
```

**Sign convention (binding):** `b` is the *negative* whitened gradient — equivalently
`b = −∇(½χ²)`. The assembly test anchors this against a numeric gradient of ½χ² (a sign
error here silently inverts every update).

**Assembly (scatter).** Variables get contiguous tangent-block offsets (ascending-Key
ordering from `Values`). Each factor contributes to `H` at blocks `(i,j)` for every pair of
its variables and to `b` at each `i`:

```
H[i,i] += J̃ₖᵢᵀ J̃ₖᵢ ,  H[i,j] += J̃ₖᵢᵀ J̃ₖⱼ (i≠j) ,  b[i] −= J̃ₖᵢᵀ r̃ₖ            (2.6)
```

**Sparsity = graph structure.** `H[i,j] ≠ 0` iff some factor connects `xᵢ` and `xⱼ`: the
information matrix's block sparsity pattern *is* the (Markov) adjacency of the factor graph
— conditional independence appears literally as structural zeros. M2 assembles `H` densely
(toy scale); M4 replaces the container, not the math.

## 4. The first factors and their Jacobians

Both derivations are two applications of doc 01 §1.1 rules. `Jr⁻¹` is the SO/SE `JrInv` of
doc 01; `Ad` the Adjoint.

### 4.1 PriorFactor⟨G⟩ — `r = log(Z⁻¹ X) = local(Z, X)`

Right-perturb X: by the log rule (doc 01 §1.1, `D_Y local(X,Y) = Jr⁻¹`),

```
∂r/∂δₓ = Jr⁻¹(r)                                                            (2.7)
```

### 4.2 BetweenFactor⟨G⟩ — `r = log(Z⁻¹ · Xᵢ⁻¹Xⱼ)`, write `h = Xᵢ⁻¹Xⱼ`

Perturb Xⱼ: `Xᵢ⁻¹(Xⱼ exp δⱼ) = h exp(δⱼ)` — a right perturbation of `h`, so as in (2.7):

```
∂r/∂δⱼ = Jr⁻¹(r)                                                            (2.8)
```

Perturb Xᵢ: `(Xᵢ exp δᵢ)⁻¹Xⱼ = exp(−δᵢ) h = h · (h⁻¹ exp(−δᵢ) h) = h · exp(−Ad_{h⁻¹} δᵢ)`,
so the perturbation reaches `h` as `η = −Ad_{h⁻¹} δᵢ` and

```
∂r/∂δᵢ = −Jr⁻¹(r) · Ad_{h⁻¹}                                                (2.9)
```

Both factors are templates over the group G; M2 instantiates and gates G = SE(2) (SE(3)
comes free at M6, gated then).

## 5. Values — the manifold container

`Values` maps `Key → variant⟨SO2, SE2, SO3, SE3, Vector2d, Vector3d⟩`. Vector-space
variables are manifolds with `retract = +`, `dof = rows` (landmarks at M9, calibration
blocks at M8). The container provides: typed `insert`/`at`, total tangent dimension,
ascending-Key block offsets, and `retract(δ)` applying each variable's own ⊞ to its slice
of the stacked step. Solvers touch *only* `chi2`, `linearize…`, and `retract` — never group
internals (doc 01 §6).

## 6. The factor Jacobian gate (M2 form)

The M1 numeric core (`tests/numeric_diff.hpp`) is wrapped with per-argument perturbation:
for a factor `f` at values `V`, for each of its keys `i`, the numeric Jacobian is the
central difference of `δᵢ ↦ f.whitenedResidual(V ⊞ scatter(δᵢ))` at 0. Every factor type
added to `slam/` MUST register with this gate at randomized linearization points — analytic
vs numeric to 1e−6, mandatory (the dependency policy). The gate also cross-checks `b = −∇½χ²` at the
graph level (catches assembly/sign errors no per-factor test sees).

## 7. Test contract (M2)

| # | Check | Tolerance |
|---|---|---|
| 1 | Factor gate: PriorFactor⟨SE2⟩, BetweenFactor⟨SE2⟩ analytic vs numeric Jacobians, 500 random linearization points each | 1e−6 |
| 2 | Whitening: `‖W r‖² == rᵀΣ⁻¹r` for random SPD Σ (own Cholesky vs Eigen-inverse reference, test-only) | 1e−10 rel |
| 3 | Own dense Cholesky: `L Lᵀ = A` and solve vs Eigen reference on random SPD systems (up to 60×60) | 1e−10 rel |
| 4 | `(H, b)` assembly matches an independently hand-assembled reference on a 3-pose graph (explicit index arithmetic in the test) | exact (1e−14) |
| 5 | `b == −∇(½χ²)` by central differences at random points (sign/assembly anchor) | 1e−6 |
| 6 | `chi2` equals Σ‖r̃‖² computed manually | 1e−12 |
| 7 | Values: insert/at type-safety (throws on wrong type/missing key), offsets contiguous ascending-Key, `retract` respects each variable's ⊞ | — |

## 8. Attribution

MAP→NLLS and the assembly view follow Dellaert & Kaess §§1–3 conceptually; all Jacobians
(2.7)–(2.9) derived here from doc 01 §1.1 (verified against central differences in CI). No
implementation code consulted.
