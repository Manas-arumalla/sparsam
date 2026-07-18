# 04 — Block-sparse Cholesky and fill-reducing ordering

*M4 derivation doc, written before the implementation (the dependency policy). This is the layer every
educational factor-graph project outsources (SuiteSparse, Eigen::Sparse) and every
industrial one hides — the reason M4 is the repo's crown jewel. Sources: Davis,* Direct
Methods for Sparse Linear Systems *(SIAM 2006) ch. 4 (elimination tree), ch. 7–8
(ordering); George & Liu (1981) for RCM; Amestoy, Davis & Duff (1996) for AMD; Rose,
Tarjan & Lueker (1976) for the fill-path theorem. Algorithms below are re-derived from
these texts; no implementation code consulted (the dependency policy).*

## 0. Setting and vocabulary

Doc 02 produces `H = J̃ᵀJ̃` — symmetric positive definite (with a prior anchoring the
gauge), and **block-sparse**: variable `i` contributes a `dᵢ×dᵢ` diagonal block (dᵢ = 3
for SE(2), 6 for SE(3), 1–3 for vector landmarks), and off-diagonal block `(i,j)` is
nonzero **iff some factor connects variables i and j**. The block sparsity graph
`G(H) = (V, E)`, `E = {(i,j) : H_ij ≠ 0}`, is exactly the factor graph's variable
adjacency. On M3500: 3500 blocks of 3×3, ~5700 edges → ~0.1% block density.

Everything below happens at the **block level**: symbolic analysis on the block graph
(3500 nodes, not 10500 scalars — a 3× smaller structure with identical theory), numeric
kernels on dense blocks (Eigen fixed-ops inside, ADR-5). A "nonzero" always means a
nonzero *block*.

## 1. Sparse Cholesky and fill-in

Column-Cholesky recurrence, block form (all products dense-block ops):

```
L_jj L_jjᵀ = H_jj − Σ_{k<j} L_jk L_jkᵀ          (dense Cholesky of a dᵢ×dᵢ block)
L_ij      = (H_ij − Σ_{k<j} L_ik L_jkᵀ) L_jj⁻ᵀ   for i > j                     (4.1)
```

`L` can be nonzero where `H` was zero — **fill-in**. From (4.1): `L_ij ≠ 0` if `H_ij ≠ 0`
OR there exists `k < j` with `L_ik ≠ 0` and `L_jk ≠ 0`.

**The elimination game.** Eliminating variable k connects all of k's still-uneliminated
neighbors into a clique (they all receive updates `L_ik L_jkᵀ`). Repeating for k = 1..n
on the graph reproduces exactly the nonzero pattern of L.

**Fill-path theorem (Rose–Tarjan–Lueker).** `L_ij ≠ 0` (i > j) **iff** G(H) contains a
path `i — v₁ — … — vₚ — j` whose interior vertices vₖ are all eliminated before j
(`vₖ < j`). This is the tool for reasoning about orderings: fill is created by paths
through early-eliminated vertices.

**Why ordering matters — the arrow matrix.** Star graph, center c, leaves 1..n−1:
eliminate c first → every leaf pair gets a fill path through c → L is FULL, O(n²) blocks.
Eliminate leaves first → each leaf's only earlier-eliminated path is through no one → zero
fill. Same matrix, orderings differ by O(n²)/O(n). A pose-graph prior anchor or a hub
landmark is exactly such a center. Finding the minimum-fill ordering is NP-hard
(Yannakakis 1981) — hence heuristics (§3).

## 2. Symbolic factorization: the elimination tree

We need `pattern(L)` *before* touching numbers — to allocate once and to know each
column's structure. Brute-forcing the elimination game is O(fill²); the elimination tree
gives O(|L|).

**Definition.** `parent(j) = min { i > j : L_ij ≠ 0 }` — each column's first
sub-diagonal nonzero. The resulting forest (tree, if H is irreducible) encodes all
column dependencies: column j of L only ever updates columns that are its etree
ancestors (from (4.1), an update k→j needs `L_jk ≠ 0`, which puts j among k's ancestors).

**Computing the etree without L (Davis ch. 4).** Process rows i = 1..n. For each
`k ∈ Adj_H(i)` with `k < i`: follow k's current root pointer upward; every root r < i
found on the way gets `parent(r) = i`. With path compression ("virtual forest"), this is
near-linear. Correctness sketch: `H_ik ≠ 0, k < i` means i is an ancestor of k (the
fill path theorem applied to the direct edge), so i must absorb the root of k's current
subtree — and the *first* such absorption is exactly the min in the parent definition.

**Row-subtree theorem (pattern of L, one row at a time).** The nonzeros of row i of L
are exactly the vertices of the subtree paths `k ⇝ i` in the etree, for each
`k ∈ Adj_H(i), k < i` (paths followed toward the root, stopping at i). Algorithm: for
each i, for each such k, walk `k, parent(k), …` marking vertices until hitting one
already marked for row i (or i itself); every newly marked vertex j gives `L_ij ≠ 0`.
Each step discovers one nonzero of L → **O(|L|) total**. Column counts (→ exact
allocation) fall out for free.

Both algorithms operate on the block graph; block dimensions only enter when converting
column counts to storage (Σ dᵢ·dⱼ per column).

## 3. Fill-reducing orderings (both self-implemented; quality is MEASURED, not assumed)

An ordering is a permutation P of the blocks; we factor `PᵀHP`. Any permutation is
*correct* — orderings differ only in fill, so their value is established empirically by
the committed fill-in table (§6), not by trust.

### 3.1 Reverse Cuthill–McKee (RCM) — the bandwidth heuristic

BFS-based: fill paths are short when neighbors are numbered close together.

1. Find a **pseudo-peripheral** start vertex: BFS from any vertex, take a farthest
   vertex, BFS again; repeat while eccentricity grows (George–Liu double-BFS).
2. BFS from it, visiting each level's vertices in order of **increasing degree**;
   the visit order is the Cuthill–McKee ordering.
3. **Reverse** it (Liu/George: reversal never increases, and usually decreases, the
   *profile* fill for envelope methods; empirically also helps general sparse Cholesky).

Expected sweet spot: trajectory-dominated graphs (chains with sparse loop closures —
exactly 2D SLAM odometry), where RCM ≈ banded ordering.

### 3.2 Minimum degree with approximate degrees (AMD)

Greedy elimination-game player: always eliminate the vertex that currently has the
fewest neighbors (least clique growth). Running it literally is too slow (clique
formation densifies the graph), so the standard machinery, re-derived from ADD96/Davis:

- **Quotient graph.** Never materialize cliques. After eliminating p, replace it by an
  **element**: eliminated vertices are deleted; a live vertex's neighborhood is
  `A_i ∪ (∪ L_e for elements e adjacent to i)` — original entries Aᵢ plus the member
  lists of adjacent elements. Same information as the elimination game, linear space.
- **Element absorption.** When the new element p's member list contains everything an
  old adjacent element e had, e is redundant: absorb it (keeps adjacency lists short).
- **Approximate degree (the "A" in AMD).** The true external degree
  `d_i = |A_i ∪ (∪ L_e)|` requires an expensive union. ADD96's bound:

```
d̂_i = min( n − k,  d̂_i^prev + |L_p \ i|,  |A_i \ i| + |L_p \ i| + Σ_{e≠p} |L_e \ L_p| )   (4.2)
```

  where p is the just-formed element and the `|L_e \ L_p|` terms are computed in one
  scan of p's members. `d̂ ≥ d` always (safe over-estimate); it is exact when i touches
  ≤ 2 elements — the common case — which is why AMD's orderings match true minimum
  degree closely at a fraction of the cost.
- **Tie-breaking & mass elimination:** eliminate all vertices indistinguishable from p
  (identical adjacency) together. Full supervariable detection (hash-based) is an
  optimization, staged: the first implementation may run without it (slower on BA-style
  graphs, identical ordering quality class) — if so, that is journaled and revisited
  when M8's problems demand it.

Expected sweet spot: mesh/grid-like and landmark-rich graphs (sphere/torus at M6, BA at
M8), where bandwidth thinking fails and greedy local fill-minimization wins.

### 3.3 What we compare

`natural` (identity), `RCM`, `AMD` — fill-in (|L| blocks and scalar nnz), factor flops,
and wall time, on: chain, 2D grid, random sparse, and the real M3500 (§6). Losses
reported as prominently as wins (the benchmark protocol): RCM is *expected* to beat AMD on the pure
chain; AMD to win on grids; neither claim survives unless the table shows it.

## 4. Numeric block Cholesky (left-looking, allocated once)

*(Amended at the M4 exit review: this section originally said "up-looking" — the derived
and implemented algorithm is LEFT-looking (column gathers its updates from prior columns);
the storage and index-map claims below are also corrected to match the implementation,
with the upgrades journaled.)*

Storage: **block compressed-sparse-column** —
`colPtr[j]`, `rowIdx[nz]` (block row indices, sorted), one contiguous double buffer with
per-block offsets (blocks have heterogeneous sizes — offsets precomputed from the
symbolic column counts). Assembly writes factor contributions through an index map built
once per sparsity pattern (the graph's structure never changes across iterations —
only values — so symbolic analysis, ordering, and allocation happen ONCE per optimize()).

Numeric phase per column j (pattern known):

```
work = H_jj − Σ_{k ∈ struct row j} L_jk L_jkᵀ        # dense block ops
L_jj = denseCholesky(work)                            # M2 kernel, fails closed
for i ∈ pattern(col j), i > j:
    L_ij = (H_ij − Σ_k L_ik L_jkᵀ) · L_jj⁻ᵀ           # dense triangular solve per block
```

Failure = non-SPD diagonal block → the backend reports false exactly like the dense
`choleskyInPlace` (LM damps and retries; the M3 seam is unchanged).

Solves: block forward substitution on L, then block back substitution on Lᵀ, both
walking the same CSC structure; the permutation is applied to b on entry and to δ on
exit (`δ = P y`).

`linear::SparseBackend` implements the M3 backend seam (`linearize`, `solveDamped`,
`b`, `dim`, `maxDiagonal`): damping adds λ to the diagonal blocks inside the numeric
accumulation — the symbolic structure is λ-independent, so LM retries re-run ONLY the
numeric factorization, with zero matrix copies.

**Seam contract addendum (found by the backend-equivalence test):** `b()` must be served
in the NATURAL (Values-offsets) layout — LM's gain ratio dots it against the
natural-order δ, so serving the internally permuted vector silently corrupts ρ. GN is
blind to this class of bug (it consumes only ‖b‖∞, which is permutation-invariant): a
solver-seam implementation is only validated once LM's accept/reject trajectory has been
compared end-to-end.

## 5. Complexity accounting (what the benchmark measures)

- Symbolic: O(|L|) (row-subtree traversal), once per problem.
- Numeric factor: Σ_j (c_j² · b³)-order flops where c_j = column count, b = block size —
  the fill-in table's flop column is computed exactly from the symbolic counts (no
  timing noise), the wall-time column measures reality.
- Solve: O(|L|·b²).
- Dense baseline for the same system: n³b³/3 — the M3500 comparison quantifies the gap
  (expected ~3 orders of magnitude in flops; the measured number goes in the table).

## 6. Test contract (M4)

| # | Check | Criterion |
|---|---|---|
| 1 | Etree matches brute force (parent from an explicitly computed dense-L pattern) | exact, random block graphs (n ≤ 60, mixed dᵢ ∈ {1,2,3,6}, densities 0.02–0.5) |
| 2 | Symbolic pattern == exact nonzero pattern of dense-computed L (structural zeros excluded by construction on random SPD with forced structural zeros) | exact set equality |
| 3 | Numeric: sparse solve == dense reference AND explicit L·Lᵀ reconstruction == damped input, on Gershgorin-conditioned (κ ~ 1e2–1e4, not near-identity) mixed-blocksize systems; permutation plumbing covered end-to-end by items 4/7/8 | 1e-10 rel (solve), 1e-9 rel (reconstruction) |
| 4 | Orderings are valid permutations (bijections); factorization with EVERY ordering yields the same solution | exact / 1e-10 rel |
| 5 | RCM on a pure chain: zero fill (band preserved); star hub deferred by both heuristics while ≥2 leaves remain (position ≥ n−2 — a degree-1 hub may tie-break second-to-last, still fill-free; amended at exit review) + star-optimal fill for both | exact structural assertions |
| 6 | AMD beats natural AND is ≤ RCM on 2D grids (the ≤-RCM half is the mutation killer: collapsing the ADD96 degree bound survived every other test); measured, not assumed | fill(AMD) < fill(natural), fill(AMD) ≤ fill(RCM) |
| 7 | `SparseBackend` end-to-end vs DenseBackend on the M3 toys: GN histories per-iteration; LM histories per-iteration with two documented carve-outs found in testing — (a) below the χ² rounding floor (1e−15 abs) the two backends are different-but-equally-valid roundings and may differ freely (the doc-03 §3.3 plateau lesson), (b) an LM accept decision with ρ ≈ 0 is FP-marginal and may flip between backends on chaotic instances, after which trajectories legitimately diverge — the cross-backend guarantee there is converged-equality + final-χ² agreement, with per-run internal invariants still enforced. The strict linear-algebra equality lives in item 8 | 1e-9 rel + 1e-15 abs |
| 8 | One GN step on a ~500-pose loop: δ identical dense vs sparse (1e-9 rel — the measured cross-implementation rounding is ~4e-10, so 1e-10 was unachievable; amended at exit review). At M3500 scale the dense cross-check is NOT run (0.9 GB dense working set): cross-ordering δ agreement of three independent factorizations covers it | 1e-9 rel |
| 9 | Fill-in table (natural/RCM/AMD × chain/grid/random/M3500: |L| blocks, scalar nnz, exact flops, median-of-5 wall time) committed | `docs/benchmarks/m4.md` |
| 10 | M3500 factor+solve wall time | < 1 s (exit criterion; measured value recorded) |

M3500 enters through a minimal test-side `VERTEX_SE2/EDGE_SE2` g2o reader (numbers only,
no core code — the real `io/` parser with full format handling is M5 scope; journaled).

## 7. Attribution

Fill-path theorem: Rose–Tarjan–Lueker 1976. Etree algorithms and row-subtree
characterization: Liu 1986/1990 as presented in Davis ch. 4 — re-derived above; the
path-compression trick is Davis's. RCM: Cuthill–McKee 1969, reversal per George 1971.
AMD: Amestoy–Davis–Duff 1996 — the quotient-graph representation and the bound (4.2)
follow their paper; implementation is written from this derivation, not from
SuiteSparse. No implementation code consulted.
