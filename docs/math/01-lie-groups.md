# 01 — Lie groups for state estimation: SO(2), SE(2), SO(3), SE(3)

*M1 derivation doc, written before the implementation (the dependency policy "derive first, code second").
Everything stated here is either derived below or cited; every closed form is independently
validated in CI by the Jacobian gate (analytic vs central differences) and the property tests
in §8. The doc and the gate together are the proof of understanding.*

**Sources.** Solà, Deray, Atchuthan, *A micro Lie theory for state estimation in robotics*
(arXiv:1812.01537) — primary reference for conventions and the SE(2)/SE(3) tangent ordering;
Barfoot, *State Estimation for Robotics* ch. 7 — the SE(3) left-Jacobian `Q` block closed form;
Dellaert & Kaess, *Factor Graphs for Robot Perception* — the ⊞/⊟ viewpoint. Derivations below
were worked independently from the series/integral definitions; where the closing algebra of a
long expansion is standard (the SE(3) `Q` collection of terms), the result is cited rather than
re-expanded, and the numeric gate carries the verification.

---

## 0. Conventions (binding for `src/sparsam/lie/`)

| Choice | Value | Why |
|---|---|---|
| Perturbation side | **Right**: `X ⊞ δ = X·exp(δ^)` | δ lives in the body frame; measurement-model Jacobians come out cleanest; matches GTSAM/Solà practice |
| Tangent ordering | **Translation first**: SE(2) `ξ=(ρx,ρy,θ)`, SE(3) `ξ=(ρ,φ)` | Matches Solà. ⚠ GTSAM orders SE(3) as `(ω,v)` — bench adapters at M5 must permute |
| SO(2) storage | unit complex `(c,s)` | no angle wrap-around, composition = complex multiply |
| SO(3) storage | unit quaternion, **Hamilton** `(w,x,y,z)`, canonicalized `w ≥ 0` | double cover resolved once; Hamilton (not JPL): `q_ab ⊗ q_bc = q_ac` |
| SE(2)/SE(3) storage | `{rotation, translation}` pair | keeps exp/log block-structured |
| Scalar | `double` only | no templating ceremony; this is not a generic library |
| Operators | `retract(X,δ) = X·exp(δ^)`, `local(X,Y) = log(X⁻¹·Y)ᵛ` | consistency: `local(X, retract(X,δ)) = δ` |

Notation: `^` (hat) maps a tangent vector to the Lie-algebra matrix, `ᵛ` (vee) inverts it.
`[v]×` is the 3D skew matrix of `v`; `E = [[0,−1],[1,0]]` is its 2D analogue (`E² = −I`).
`θ = ‖φ‖` for rotation vectors. `I` is the identity of appropriate size.

## 1. Minimal general theory

A Lie group `G` is a smooth manifold with smooth group operations. Its Lie algebra `𝔤` is the
tangent space at the identity; `exp: 𝔤 → G` and (locally) `log: G → 𝔤` connect them. For every
group here, `exp` has a closed form and `log` is well defined on the domain we use (`θ ∈ [0,π]`
for rotations).

**Adjoint.** Conjugation `X exp(ξ^) X⁻¹` is again an exponential: it defines the linear map
`Ad_X` by

```
X exp(ξ^) X⁻¹ = exp((Ad_X ξ)^)                                            (1.1)
```

`Ad` is how a tangent vector transports between the two sides of a group element — the tool for
moving perturbations across compositions. Its differential at identity is `ad_ξ η = [ξ,η]`
(the Lie bracket).

**Left/right Jacobians.** `exp` is not linear in `ξ`; the right Jacobian `Jr` measures how a
tangent increment lands through `exp`:

```
exp((ξ+δ)^) ≈ exp(ξ^) · exp((Jr(ξ)δ)^)          Jr(ξ) = Σₙ≥0 (−ad_ξ)ⁿ/(n+1)!   (1.2)
exp((ξ+δ)^) ≈ exp((Jl(ξ)δ)^) · exp(ξ^)          Jl(ξ) = Σₙ≥0 (ad_ξ)ⁿ/(n+1)!    (1.3)
```

Two identities we enforce by test, both immediate from (1.2)/(1.3):

```
Jl(ξ) = Jr(−ξ)                 (series: ad_{−ξ} = −ad_ξ)                    (1.4)
Jl(ξ) = Ad_{exp(ξ^)} · Jr(ξ)   (move the exp across)                        (1.5)
```

**Why the right convention.** With `X ⊞ δ = X exp(δ^)`, δ is expressed in the local (body)
frame of `X`. State updates in the optimizer, residual linearization, and the ⊞/⊟ manifold
axioms all use this one convention — no silent mixing.

### 1.1 The four derivative rules everything downstream needs

Let `e = log(X)ᵛ` where relevant. All derivatives are w.r.t. right perturbations of each
argument, evaluated at δ=0. Derivations are two-liners from (1.1)–(1.3):

| Operation | Jacobian | Derivation sketch |
|---|---|---|
| `compose(A,B) = AB` | `D_A = Ad_{B⁻¹}`, `D_B = I` | `A exp(δ) B = AB·(B⁻¹exp(δ)B) = AB·exp(Ad_{B⁻¹}δ)`; `A(B exp(δ)) = (AB)exp(δ)` |
| `inverse(A)` | `D_A = −Ad_A` | `(A exp(δ))⁻¹ = A⁻¹·(A exp(−δ)A⁻¹) = A⁻¹exp(−Ad_A δ)` |
| `log(X)` | `D_X = Jr⁻¹(e)` | invert (1.2) to first order |
| `local(X,Y) = log(X⁻¹Y)` | `D_Y = Jr⁻¹(e)`, `D_X = −Jl⁻¹(e)` | for X: `log(exp(−δ)exp(e)) ≈ e − Jl⁻¹(e)δ` by (1.3) |
| `retract(X,δ) = X exp(δ)` | `D_δ = Jr(δ)` (`= I` at δ=0) | (1.2) |
| SO(3) action `R·p` | `D_R = −R[p]×`, `D_p = R` | `R exp(δ)p ≈ R(p + δ×p) = Rp − R[p]×δ` |
| SE(3) action `R·p + t` | `D_T = [R, −R[p]×]`, `D_p = R` | `T exp((ρ,φ)^)p ≈ T(p + ρ + φ×p)` |

These rules make every M2+ factor Jacobian a mechanical chain — the per-group work below is
"only" `exp`, `log`, `Ad`, `Jl/Jr` and their inverses, with numerically safe branches.

## 2. SO(2)

Algebra: `θ^ = θE`. Since `E² = −I`, the exponential series splits into cosine/sine series:

```
exp(θE) = I cosθ + E sinθ = [[cosθ, −sinθ],[sinθ, cosθ]] = R(θ)                (2.1)
```

`log(R) = atan2(s, c)` with `(c,s)` the stored unit complex — exact, no branch issues.
SO(2) is **abelian**: `Ad_R = 1`, `ad = 0`, and from (1.2)/(1.3) `Jl = Jr = 1` exactly.
This group exists mostly to pin the interfaces with a case where everything is trivial.

## 3. SE(2)

Element `T = [[R, t],[0, 1]]`, tangent `ξ = (ρ, θ)`, algebra element

```
ξ^ = [[θE, ρ],[0, 0]]                                                        (3.1)
```

### 3.1 exp — derivation

Powers of (3.1): `(ξ^)ⁿ = [[(θE)ⁿ, (θE)ⁿ⁻¹ρ],[0,0]]` for `n ≥ 1` (check by induction; the
bottom row kills everything else). Summing the series separately per block:

```
exp(ξ^) = [[R(θ), V(θ)ρ],[0,1]],   V(θ) = Σₙ≥0 (θE)ⁿ/(n+1)! = ∫₀¹ R(sθ) ds     (3.2)
```

Evaluating the integral (or the series, again via `E ↔ i`):

```
V(θ) = (sinθ/θ) I + ((1−cosθ)/θ) E                                           (3.3)
```

### 3.2 log

`θ = atan2(R₂₁, R₁₁)`; `ρ = V(θ)⁻¹ t`. Since `V = aI + bE` with `a = sinθ/θ`,
`b = (1−cosθ)/θ`, the complex-number inverse gives

```
V⁻¹ = (aI − bE)/(a² + b²),    a² + b² = 2(1−cosθ)/θ²                          (3.4)
```

### 3.3 Adjoint — derivation

Conjugate the algebra element: `T ξ^ T⁻¹ = [[θE, Rρ − θEt],[0,0]]` (using `RERᵀ = E`, true for
any `R ∈ SO(2)`). Reading off the tangent:

```
Ad_T = [[R, −Et],[0, 1]],   −Et = (t_y, −t_x)ᵀ                               (3.5)
```

### 3.4 Left/right Jacobians — derivation

Bracket: `[ξ₁^, ξ₂^] = [[0, θ₁Eρ₂ − θ₂Eρ₁],[0,0]]` (2D rotations commute, killing the
rotation block), so

```
ad_ξ = [[θE, −Eρ],[0, 0]]                                                    (3.6)
```

Powers: `ad_ξⁿ = [[(θE)ⁿ, (θE)ⁿ⁻¹(−Eρ)],[0,0]]`, `n ≥ 1` — the same telescoping as (3.2).
Summing (1.3):

```
Jl(ρ,θ) = [[V(θ), c(ρ,θ)],[0, 1]]
c(ρ,θ) = ((θ−sinθ)/θ²) ρ − ((1−cosθ)/θ²) Eρ                                  (3.7)
```

*(Cross-check: as θ→0, `c → −½Eρ`, matching the first-order term `½ad_ξ` of the series.)*
`Jr(ξ) = Jl(−ξ)` by (1.4). Inverses via 3×3 block triangular solve (top-left `V⁻¹`, known).

## 4. SO(3)

Tangent `φ = θu`, `‖u‖ = 1`. Storage is a Hamilton unit quaternion `q = (w, v)`.

### 4.1 exp — derivation (Rodrigues)

Key algebra fact: `[φ]׳ = −θ²[φ]×`, so all odd powers reduce to `[φ]×` and all even powers
(≥2) to `[φ]ײ`. Splitting the exponential series along this reduction:

```
exp([φ]×) = I + (sinθ/θ)[φ]× + ((1−cosθ)/θ²)[φ]ײ                            (4.1)
```

Quaternion form, directly from the half-angle rotation representation:

```
exp_q(φ) = (cos(θ/2), sin(θ/2)·u)                                            (4.2)
```

The implementation uses (4.2) (we store quaternions) and provides (4.1) for matrix access.

### 4.2 log — from the stored quaternion

With `q = (w, v)`, `‖v‖ = sin(θ/2)`, `w = cos(θ/2)` (after `w ≥ 0` canonicalization,
`θ ∈ [0, π]`):

```
θ = 2·atan2(‖v‖, w),    φ = θ · v/‖v‖                                        (4.3)
```

`atan2` keeps this stable across the whole domain including near `θ = π` (where `w → 0` —
no cancellation, unlike the trace-based matrix formula). Near `θ = 0` the combined coefficient
`k = 2·atan2(‖v‖,w)/‖v‖` (so `φ = k·v`) is well-conditioned for every `‖v‖ > 0` — `atan(x)/x`
has no cancellation — so only `‖v‖ = 0` exactly needs a guard (`k = 2/w`, giving the correct
zero vector in the limit). At exactly `θ = π` the axis sign is inherently ambiguous (both are
correct); tests must compare `exp(log(R))` to `R`, not `log` to a reference vector, there.

### 4.3 Adjoint

`R exp([φ]×) Rᵀ = exp(R[φ]×Rᵀ) = exp([Rφ]×)` (rotation of a cross-product matrix), so

```
Ad_R = R,    ad_φ = [φ]×                                                     (4.4)
```

### 4.4 Left Jacobian — derivation

From (1.3) with `ad = [φ]×`, `Jl = Σ [φ]×ⁿ/(n+1)!`, which is exactly the term-wise integral
`∫₀¹ exp(s[φ]×) ds`. Integrating Rodrigues (4.1) term by term in `s`:

```
Jl(φ) = I + ((1−cosθ)/θ²)[φ]× + ((θ−sinθ)/θ³)[φ]ײ                           (4.5)
Jr(φ) = Jl(−φ) = I − ((1−cosθ)/θ²)[φ]× + ((θ−sinθ)/θ³)[φ]ײ                  (4.6)
```

Inverse (verify by multiplying against (4.5) and reducing with `[φ]׳ = −θ²[φ]×`; the
half-angle form is the numerically stable one):

```
Jl⁻¹(φ) = I − ½[φ]× + (1/θ² − cot(θ/2)/(2θ))[φ]ײ                            (4.7)
```

`cot(θ/2)` is finite on `(0, π]`; the coefficient's removable 0/0 at θ→0 is handled by the
series branch (§7). Singularity at `θ = 2π` is outside our `log` range — never reached.

## 5. SE(3)

Element `T = [[R, t],[0,1]]`, tangent `ξ = (ρ, φ)`, `ξ^ = [[[φ]×, ρ],[0,0]]`.

### 5.1 exp / log

The same telescoping as SE(2) (bottom row of `ξ^` is zero) gives per-block series, and the
translation block's series is *identical* to (4.5) — the SO(3) left Jacobian:

```
exp(ξ^) = [[exp([φ]×), V(φ)ρ],[0,1]],   V(φ) = Jl(φ)                         (5.1)
log:  φ = log(R),  ρ = Jl⁻¹(φ)·t                                             (5.2)
```

This is not a coincidence: both are `Σ ad-powersⁿ/(n+1)!` with the same generator — worth
knowing, since it means `V, V⁻¹` come for free from §4.4.

### 5.2 Adjoint and ad — derivation

`T ξ^ T⁻¹ = [[[Rφ]×, Rρ − [Rφ]×t],[0,0]]` and `−[Rφ]×t = t×(Rφ) = [t]×Rφ`, so with our
translation-first ordering:

```
Ad_T = [[R, [t]×R],[0, R]]                                                   (5.3)
ad_ξ = [[[φ]×, [ρ]×],[0, [φ]×]]   (from the se(3) bracket)                   (5.4)
```

### 5.3 Left/right Jacobians

`ad_ξ` (5.4) is block upper-triangular, so the series (1.3) is too:

```
Jl(ξ) = [[Jl(φ), Q(ρ,φ)],[0, Jl(φ)]]                                         (5.5)
```

The diagonal blocks reproduce (4.5). The off-diagonal block `Q` accumulates every mixed
`[φ]×…[ρ]×…[φ]×` word of the series; the closed form (Barfoot, *State Estimation for
Robotics*, eq. 7.86, adapted to our ordering) is:

```
Q(ρ,φ) = ½[ρ]×
       + ((θ−sinθ)/θ³) ([φ]×[ρ]× + [ρ]×[φ]× + [φ]×[ρ]×[φ]×)
       − ((1 − θ²/2 − cosθ)/θ⁴) ([φ]ײ[ρ]× + [ρ]×[φ]ײ − 3[φ]×[ρ]×[φ]×)
       − ½( (1 − θ²/2 − cosθ)/θ⁴ − 3(θ − sinθ − θ³/6)/θ⁵ )
            ([φ]×[ρ]×[φ]ײ + [φ]ײ[ρ]×[φ]×)                                   (5.6)
```

We derived the *structure* (5.5) and the series each coefficient must sum; the term collection
(5.6) is cited, and the Jacobian gate validates it numerically across random `(ρ,φ)` including
small-θ branches — an incorrect sign or coefficient cannot survive CI.

Inverses come from the 2×2 block-triangular inverse (no new formulas):

```
Jl⁻¹(ξ) = [[Jl⁻¹(φ), −Jl⁻¹(φ)·Q(ρ,φ)·Jl⁻¹(φ)],[0, Jl⁻¹(φ)]]                  (5.7)
Jr(ξ) = Jl(−ξ),   Q_r(ρ,φ) = Q(−ρ,−φ)                                        (5.8)
```

## 6. retract / local and their consistency

```
retract(X, δ) = X·exp(δ^)          local(X, Y) = log(X⁻¹Y)ᵛ
local(X, retract(X, δ)) = δ        retract(X, local(X, Y)) = Y               (6.1)
```

Their Jacobians are already in the §1.1 table. `Values` (M2) will expose exactly these two
operations — solvers never touch group internals.

## 7. Numerical policy (branches and thresholds)

> **Correction (2026-07-06, before implementation):** this section originally proposed
> `θ < 1e−4` with 2-term series and had sign errors in the last two series rows. A
> conditioning analysis during implementation-readiness showed the closed
> forms of the (5.6) coefficients are far less accurate than assumed; the policy below is the
> corrected one. Kept per the "documented, not deleted" rule.

Every trig coefficient above has a removable singularity at `θ = 0`. Policy: branch on
`θ < ε_branch` with **`ε_branch = 1e−2`**, using **3-term** Taylor expansions. The threshold
is set by the conditioning of the worst closed form, not by series accuracy:

- `(θ − sinθ − θ³/6)/θ⁵` (5.6) cancels three θ³-magnitude terms down to a θ⁵ result: relative
  error ≈ `120·ε_mach/θ⁴` — garbage below θ ≈ 4e−4, and still only ~2.6e−6 at θ = 1e−2.
  The series is ~1e−12-accurate there; the residual seam mismatch (≈2e−8 absolute) is harmless
  downstream (it enters `Q` scaled by `θ²‖ρ‖ ≈ 1e−4`).
- `(1 − θ²/2 − cosθ)/θ⁴` (5.6) must be evaluated as `(2sin²(θ/2) − θ²/2)/θ⁴` — the naive form
  cancels two ~1-magnitude terms and is garbage below θ ≈ 7e−3 even *above* the branch.
- `1/θ² − cot(θ/2)/(2θ)` (4.7) cancels two 1/θ²-magnitude terms: relative error ≈
  `12·ε_mach/θ²` (≈2.6e−7 at θ = 1e−4 — another reason the seam sits at 1e−2, where it is
  ≈2.6e−11).

At `θ = 1e−2` every 3-term series has relative truncation error ≤ ~1e−12 — the seam is
invisible at the Jacobian-gate tolerance (enforced by test 9).

Note: quaternion `exp` (4.2) evaluates its coefficient at **θ/2**, so its *effective* seam
sits at `2·ε_branch`; the seam test must probe `exp` there, and `Jl/Jl⁻¹` (which evaluate at
θ) at `ε_branch`.

| Coefficient | Where | 3-term series branch (θ < 1e−2) |
|---|---|---|
| `sinθ/θ` | (3.3),(4.1) | `1 − θ²/6 + θ⁴/120` |
| `(1−cosθ)/θ²` | (3.3),(4.5) | `½ − θ²/24 + θ⁴/720` |
| `(θ−sinθ)/θ³` | (4.5),(5.6) | `1/6 − θ²/120 + θ⁴/5040` |
| `1/θ² − cot(θ/2)/(2θ)` | (4.7) | `1/12 + θ²/720 + θ⁴/30240` |
| `(1 − θ²/2 − cosθ)/θ⁴` | (5.6) | `−1/24 + θ²/720 − θ⁴/40320` |
| `(θ − sinθ − θ³/6)/θ⁵` | (5.6) | `−1/120 + θ²/5040 − θ⁴/362880` |

Additional rules:
- **Quaternion hygiene**: canonicalize `w ≥ 0` on construction; renormalize after every
  compose (one sqrt — negligible, and it makes the drift bound trivial).
- **SO(2) hygiene**: renormalize `(c,s)` the same way.
- `log` near `θ = π`: quaternion form (4.3) needs no special branch; axis-sign ambiguity at
  exactly π is inherent and tests must be phrased round-trip-wise there.
- No function in `lie/` may allocate; everything is fixed-size Eigen.

## 8. Test contract (what `tests/test_lie_*.cpp` must enforce)

*(Amended at M1 exit after the milestone review — the development log. Amendments: sampling
ranges updated to the corrected `ε_branch`; per-battery sample counts stated explicitly;
the vacuous-for-SE(2)/SE(3) item 4 replaced by the ad-series anchor 4b; items 8b/12/13
added; SE(3) tolerance deviations documented instead of silent.)*

Sampling: fixed-seed `std::mt19937_64` (sequences are reproducible per standard library —
CI pins libstdc++). Batteries: **algebraic identities 10⁴ samples**; **numeric-diff
batteries 2×10³** (main regime) plus **≥200 per special regime**. Regimes per group: main
(`θ ∈ (0, 3)` for Jacobians, `(0, π−0.01)` for roundtrips), near-zero (`θ ∈ [1e−12, 1e−1]`,
straddling `ε_branch = 1e−2`), near-π (`θ ∈ [π−1e−3, π−1e−9]`), the `(3, π)` band for
Jacobians, and exactly-π group elements.

| # | Identity | Tolerance |
|---|---|---|
| 1 | `log(exp(ξ)) = ξ` | 1e−12 abs (1e−9 near π; SE(3) main batch 1e−11 — `Jl⁻¹·t` conditioning) |
| 2 | `exp(log(X)) = X` incl. exactly-π rotations | 1e−12 (1e−9 at exactly π; SE(3) 1e−11) |
| 3 | `exp(Ad_T ξ) = T exp(ξ) T⁻¹` | 1e−10 (SE(3): 1e−9 — `Ad·ξ` amplifies by ‖t‖) |
| 4 | `Jl(ξ) = Jr(−ξ)` — **SO(3) only** (the only group with independent Jl/Jr bodies; for SE(2)/SE(3) `Jr` *is* `Jl(−ξ)`, so this row would be vacuous there) | 1e−14 |
| 4b | `Jl(ξ) = Σₙ adⁿ/(n+1)!` by direct 40-term series accumulation — an independent code path anchoring every closed form **including the SE(3) Q block**, sampled into the `(3, π)` band | 1e−10 |
| 5 | `Jl(ξ) = Ad_{exp ξ}·Jr(ξ)` (1.5) | 1e−10 (SE(3): 1e−9) |
| 6 | `Jr(ξ)·Jr⁻¹(ξ) = I`, same for `Jl` — *note: structurally blind to Q for SE(2)/SE(3), whose inverses are algebraic inverses of the same `Jl`; Q is anchored by 4b and 7* | 1e−10 (SE(3): 1e−9) |
| 7 | `Jr` vs central difference of `δ ↦ log(exp(ξ)⁻¹exp(ξ+δ))`, in main + small-θ + `(3,π)` regimes | 1e−6 |
| 8 | §1.1 compose/inverse/log/action Jacobians vs central differences | 1e−6 |
| 8b | §1.1 `D_X local(X,Y) = −Jl⁻¹(local(X,Y))` vs central differences (the rule every between-factor uses) | 1e−6 |
| 9 | Branch seam: `Jl/Jl⁻¹` at `θ = ε(1 ± 1e−9)`, `exp` at `θ = 2ε(1 ± 1e−9)` (§7 half-angle note) | 5e−8 abs (closed-form conditioning of the (5.6) coefficients, see §7) |
| 10 | `retract`/`local` consistency (6.1), **both identities** | 1e−12 (SE(3): 1e−11) |
| 11 | quaternion / unit-complex norm drift after 10⁴ random composes | 1e−9 |
| 12 | External hand-computed anchors (90° rotations, `V(π/2)·(1,0) = (2/π, 2/π)`, Hamilton quaternion components) — pins conventions that self-referential properties cannot | 1e−14 |
| 13 | NaN-safety: the comparison macro itself must fail on non-finite differences (Eigen's `maxCoeff` ignores NaN) | — |

Item 7/8 use central differences with step `h = 1e−6` (optimal `∛ε_machine`-scale; expected
error `O(h²) = 1e−12` ≪ tolerance). The numeric-diff core written for these tests becomes
the numeric side of the **Jacobian gate**; M2 wraps it in the factor-registration harness
(multi-argument perturbation is M2 scope).

## 9. What is original vs collected

Derived in this doc from the series/integral definitions: (2.1), (3.2)–(3.7), (4.1)–(4.6),
(5.1)–(5.5), (5.7)–(5.8), all §1.1 rules, all §7 series branches. Verified against Solà
(arXiv:1812.01537) for convention consistency. Cited: (4.7) inverse-Jacobian closed form
(standard, re-verified by test 6) and the SE(3) `Q` term collection (5.6) from Barfoot eq. 7.86.
No implementation code was consulted.
