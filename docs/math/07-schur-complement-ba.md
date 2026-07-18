# 07 — Bundle adjustment: the Snavely model, Schur complement, Jacobi scaling (M8)

*(Derive-first document for M8, written before any implementation. Sources: Triggs,
McLauchlan, Hartley, Fitzgibbon, "Bundle Adjustment — A Modern Synthesis" (2000) — the
Schur/elimination structure and scaling; Agarwal, Snavely, Seitz, Szeliski, "Bundle
Adjustment in the Large" (ECCV 2010) — the BAL datasets and the Snavely camera model;
Hartley & Zisserman for projective fundamentals; docs/math/01–04 for all group and
sparse machinery. Derivations are ours in our conventions; the camera model is BAL's,
restated exactly.)*

## 0. The problem and the two structural facts everything rests on

Bundle adjustment jointly refines nc cameras and np 3D points from no observed image
measurements. Two facts drive the whole milestone:

1. **The points outnumber the cameras by orders of magnitude** (Ladybug-49: 49 cameras,
   7776 points, 31843 observations) — solving the full (9nc + 3np) system directly is
   wasteful.
2. **Points are conditionally independent given the cameras**: no factor connects two
   points, so the point-point Hessian block is BLOCK-DIAGONAL with 3×3 blocks —
   invertible in O(np), which is what makes the Schur complement the canonical move.

## 1. The BAL/Snavely camera model — restated exactly, with our conventions

Each BAL camera carries 9 parameters: a Rodrigues rotation vector w ∈ ℝ³, a translation
t ∈ ℝ³, focal length f, and two radial distortion coefficients k₁, k₂. BAL's transform
is WORLD → CAMERA:

```
P = R·X + t,          R = exp([w]×)                                            (7.1)
```

Our reader maps this loss-free onto our own vocabulary: the Rodrigues vector IS the
so(3) tangent, so `SO3::exp(w)` reproduces R exactly (doc 01 §4), and (7.1) is the SE(3)
action of `T_cw = (R, t)` on X. **The camera manifold** is the product

```
BalCamera = SE(3) × ℝ³   (pose T_cw, intrinsics (f, k₁, k₂)),   dof = 9
retract:  (T ⊞ δ₁:₆ , intr + δ₇:₉)      (product manifold, doc 01 §6 per factor)  (7.2)
```

— one 9-dof variable per camera (BAL-standard block structure; H_cc gets 9×9 blocks).
This adds one type to the Values variant (a core-surface change, journaled at
implementation).

Projection, **minding BAL's −z convention** (the camera looks down −z; visible points
have P_z < 0):

```
p = −(P_x, P_y) / P_z                ∈ ℝ²      (perspective division)          (7.3)
ρ(p) = 1 + k₁‖p‖² + k₂‖p‖⁴                     (radial distortion)             (7.4)
u = f · ρ(p) · p                     ∈ ℝ²      (predicted pixel)               (7.5)
r = u − u_obs                                  (residual; noise = pixel σ)     (7.6)
```

> **Correction (2026-07-12, at implementation — the development log):** this section
> originally declared behind-camera evaluation a throw, asserting "BAL data is clean".
> Measured: Ladybug-49's INITIAL values already contain behind-camera points, and
> Ceres' SnavelyReprojectionError carries no cheirality check — it optimizes through
> the mirror projection. Parity (§9: ≤1% of Ceres) is only meaningful on the IDENTICAL
> objective, so the factor evaluates (7.3)–(7.6) for either sign of P_z; the ONLY
> throw is exact P_z = 0 (a non-finite residual must never silently poison H). The
> behind-camera population is a reported statistic in the bench record instead.
>
> **Amendment (2026-07-17, M8 exit review, review finding A-C4):** an exact-zero check does
> not deliver the stated non-finite contract — P_z = −1e−200 (nonzero) still pushes
> NaN into H via ‖p‖² overflow, and invZ² in (7.8) can overflow while u stays
> finite. The implemented guard is therefore non-finiteness of the residual AND of
> the Jacobians (which subsumes exact P_z = 0); test row 3 reads accordingly.

## 2. Analytic Jacobians (the gate rows for M8)

All by chain rule through (7.3)–(7.5); every piece is elementary and checkable.

**∂u/∂p (2×2):** with s = ‖p‖², ∇_p ρ = (2k₁ + 4k₂ s)·p, product rule on u = f ρ p:

```
∂u/∂p = f [ ρ·I₂ + (2k₁ + 4k₂‖p‖²) · p pᵀ ]                                    (7.7)
```

**∂p/∂P (2×3):** differentiate p = −P_xy / P_z:

```
∂p/∂P = −(1/P_z) · [ I₂ | −P_xy/P_z ]  =  [ −1/P_z, 0, P_x/P_z² ;
                                            0, −1/P_z, P_y/P_z² ]              (7.8)
```

**∂P/∂δ_pose (3×6):** right perturbation of the SE(3) action (doc 01 §1.1, action row,
our (ρ, φ) order): T exp(δ)·X ≈ T·(X + δρ + δφ × X), so

```
∂P/∂δ_pose = [ R | −R·[X]× ]                                                   (7.9)
∂P/∂X      =   R                                                               (7.10)
```

**∂u/∂(f, k₁, k₂) (2×3):** direct from (7.5):

```
∂u/∂f = ρ·p,     ∂u/∂k₁ = f‖p‖²·p,     ∂u/∂k₂ = f‖p‖⁴·p                        (7.11)
```

**Assembled** (the `SnavelyProjectionFactor` rows, whitened by the pixel noise as
usual, doc 02):

```
J_camera (2×9) = [ (∂u/∂p)(∂p/∂P)(∂P/∂δ_pose)  |  ∂u/∂(f,k₁,k₂) ]              (7.12)
J_point  (2×3) =   (∂u/∂p)(∂p/∂P)·R                                            (7.13)
```

Both register with the Jacobian gate (500 random configurations with visible geometry,
plus distortion-off (k=0) and near-plane batteries); the small-angle branches of exp
are already gated at M1.

## 3. The partitioned normal equations

Order the update δ = (δc, δp) (cameras then points). One observation touches exactly
one camera and one point, so each factor contributes one 9×9, one 3×3, and one 9×3
coupling block:

```
H = [ H_cc  H_cp ]        b = [ b_c ]
    [ H_cpᵀ H_pp ]            [ b_p ]                                          (7.14)
```

- H_cc: block-diagonal 9×9 per camera PLUS nothing — no factor connects two cameras
  directly (co-visibility couples them only THROUGH points).
- **H_pp: block-diagonal, 3×3 per point** (structural fact #2). Stored as np dense 3×3
  blocks; inverted individually by our dense Cholesky (ADR-5 hand-written).
- H_cp: one 9×3 block per (camera, point) observation pair — the sparsity is the
  observation bipartite graph.

## 4. The Schur complement — derivation, PSD-ness, damping, complexity

Eliminate δp from (7.14). From the second block-row: δp = H_pp⁻¹ (b_p − H_cpᵀ δc).
Substituting into the first block-row:

```
S δc = b̃,     S = H_cc − H_cp H_pp⁻¹ H_cpᵀ,     b̃ = b_c − H_cp H_pp⁻¹ b_p     (7.15)
back-substitution:  δp = H_pp⁻¹ (b_p − H_cpᵀ δc)                               (7.16)
```

- **Exactness:** (7.15)+(7.16) is Gaussian block-elimination — δ is IDENTICAL to the
  direct solve of (7.14). This is the M8 money test: Schur-vs-direct δ to 1e−10 on
  random synthetic BA systems (the M4 backend-equivalence pattern).
- **PSD:** for H ⪰ 0 with H_pp ≻ 0, S is the Schur complement of H_pp in H, hence
  S ⪰ 0 (standard; equality case = gauge). Gauge handling as always: anchor priors
  (fix camera 0's pose; BAL problems are otherwise gauge-free), never rank tricks.
- **LM damping BEFORE elimination:** damp both diagonals (H_cc + λD_c, H_pp + λD_p
  with D_c = I₉, D_p = I₃ — our doc-03 λI damping; Ceres damps with a clamped scaled
  diagonal instead, a recorded difference, not a bug), THEN form S. Damping after
  elimination would damp a different system than LM's model — the gain-ratio
  bookkeeping (doc 03) would silently lie. (Test: damped Schur == damped direct,
  same 1e−10 bar.) *(D_c/D_p defined explicitly 2026-07-17 — M8 exit review, audit
  A-R9: the symbol previously collided with §5's Jacobi D and was never defined.)*
- **Structure of S:** cameras i, j couple in S iff they co-observe a point
  (Σ_points H_cp,i H_pp⁻¹ H_cpᵀ,j). For Ladybug this is dense-ish — S is a
  (9nc × 9nc) block matrix factored by the M4 BlockCholesky under AMD; at nc ≤ 318
  this is small. Forming S costs Σ_p (deg p)² 9×9-block updates — the dominant cost,
  and the expected place our implementation will differ from Ceres' tuned kernels.
- **Complexity:** forming S is O(Σ_p deg(p)²); factoring S is O((9nc)³) worst-case
  dense — both tiny next to the naive O((9nc+3np)³).

## 5. Jacobi scaling (milestone M8; Ceres' default preconditioning of the same problem)

BAL columns are catastrophically mis-scaled: f ~ 10³ pixels, k₂ ~ 10⁻⁷, rotations ~ 1.
Left-right scale the (already damped) system with the block-Jacobi diagonal:

```
D = diag(H)^{−1/2}   (element-wise on the diagonal),   (D H D) y = D b,  δ = D y (7.17)
```

- Equivalent to reparameterizing δ = D y — the MATH of the solution is unchanged in
  exact arithmetic (test: scaled vs unscaled δ agree to tolerance on well-conditioned
  synthetic problems); in floating point it is the difference between a usable and an
  unusable Cholesky at κ ~ 10¹⁴.
- Applied at the FULL system level (both partitions) before elimination, so S inherits
  the scaling consistently.
- Ceres runs Jacobi scaling by default on BAL — matching it is a matched-criteria
  requirement for the bench, not an optimization (§7 transparency).

## 6. BAL io (fail-closed, per the M5/M6 contract)

Text format: header `nc np no`; then no lines `cam_idx pt_idx u v`; then 9nc camera
parameters (w, t, f, k₁, k₂ — one per line); then 3np point coordinates. Reader
contract: exact counts (EOF early/late throws), finite values, indices in range,
duplicate (cam, pt) observations allowed (real BAL data has them), unit pixel noise by
default (σ = 1 px; BAL publishes no per-observation covariance — documented, matching
Ceres' examples). Gauge: no anchor in the reader (gauge-neutral as always) — the bench
anchors camera 0 with a tight prior and reports it. *(Amendment 2026-07-17, M8 exit
review, review finding A-R8: the bench pins all NINE dof of camera 0 — pose AND intrinsics,
σ = 1e−6, mirrored identically in the Ceres oracle. Intrinsics are observable, not
gauge, so this differs from a pose-only anchor and from unanchored published BAL
runs: final costs are comparable ONLY between our two identically-anchored solvers,
not to third-party BAL numbers. The parity criterion is unaffected.)*

## 7. The Ceres oracle and the ×2 convention pin

Ceres reports cost = ½ Σ‖r‖² — the SAME ½-trap as GTSAM (M5). The bench compares our
χ² against 2× Ceres' final cost, self-checked on a single-observation problem before
any dataset row (the M5 pattern, mandatory). Oracle route: libceres-dev 2.2.0 (system,
C++) behind the optional `SPARSAM_BUILD_BENCH` CMake flag per the dependency policy — the oracle
mirrors Ceres' own bundle_adjuster example configuration (Snavely reprojection error,
sparse Schur, Jacobi scaling, matched iteration/tolerance criteria to the extent its
options allow, every knob recorded per the M5 λ-lesson).

## 8. Test contract (what must exist before M8 exits)

| # | Test | Criterion |
|---|---|---|
| 1 | Projection-factor gate: J_camera and J_point vs central differences, 500 visible-geometry configs + k=0 + near-plane batteries | doc 02 tolerances |
| 2 | Hand anchor: one camera at identity, X = (0, 0, −1), f = 2, k = 0 ⇒ p = (0,0), u = (0,0); X = (0.1, 0, −1) ⇒ u = (0.2, 0); with k₁: u scales by ρ — all by hand | 1e−12 |
| 3 | Cheirality semantics (as corrected above, incl. the 2026-07-17 amendment): non-finite projection/Jacobian throws (covers exact P_z = 0 and P_z underflow); P_z > 0 evaluates the mirror formula, hand-anchored | throws / 1e−12 |
| 4 | Schur == direct: random synthetic BA systems (varied nc/np/observation graphs), δ from SchurBackend vs DenseBackend | 1e−10 relative |
| 5 | Damped Schur == damped direct across λ ∈ {0, 1e−6, 1, 1e6} | 1e−10 |
| 6 | Jacobi scaling: solution invariant on well-conditioned problems; documented κ improvement on a mis-scaled synthetic | 1e−8 / recorded |
| 7 | Synthetic BA recovery: cameras on a ring observing a point cloud, perturbed init, LM over SchurBackend converges to the truth-consistent optimum | χ²/dof ≈ dof-scale |
| 8 | BAL reader fail-closed battery (counts, ranges, non-finite) + Ladybug-49 loads with the documented statistics | exact |
| 9 | Ceres ×2 convention self-check (single observation, hand value) | 1e−9 |

**Fixture note for rows 4–5 (measured 2026-07-12).** The raw synthetic monocular
problem is numerically singular at λ = 0, for two reasons that are properties of
the *problem*, not the backend: (i) the monocular BA gauge is the 7-dof similarity
group — anchoring camera 0 fixes the rigid part, but scaling the scene about
camera 0's optical centre cancels exactly in the perspective division, leaving a
scale null-direction; (ii) k₂ multiplies ‖p‖⁴ ≤ ~0.4 on a small-FOV synthetic and
is near-unobservable (measured spectrum: min eig ~1e−13 against max ~1e6, with
~85 % of the smallest eigenvector's energy in the k₂ coordinates). The
equivalence fixture therefore adds weak (σ = 10) priors at truth on every
variable, giving min eig ≈ 1e−2 (κ ≈ 1e8) so the λ = 0 row is well-posed;
measured Schur-vs-dense agreement is then ~1e−16 across λ ∈ {0, 1e−6, 1, 1e6}.
Real BAL runs are damped (LM) and Jacobi-scaled exactly like Ceres — they never
solve at λ = 0.

## 9. Exit criteria mapping (milestone M8)

- Final cost within 1% of Ceres on ≥3 Ladybug problems (49, 73, 138 fetched; 318 as
  scale allows), same initial values, matched criteria, every solver knob recorded.
- Timing + convergence plots committed; the performance gap vs Ceres reported in full
  with a profile-informed account (where the time goes: forming S vs factoring vs
  linearization) — the M6-measured simplicial-vs-supernodal gap already predicts the
  headline; M8's parked linear-algebra work (contiguous L, supernodes) has its trigger
  here.
