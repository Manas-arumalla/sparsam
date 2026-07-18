# M6 design — SE(3) pose graphs, 3D io, chordal initialization

*(Engineering contracts for M6, written before the implementation. The math lives in
docs/math/05-chordal-init.md; this document fixes the seams, conventions, and the
benchmark protocol. The M5 review lessons are binding inputs here: fail-closed io,
probe-pinned conventions, matched λ knobs, median-of-5, never-committed dataset copies.)*

## 1. The io seam decision

The M5 review found `pose_graph_2d.hpp` hardcodes SE2 in five places; the risk named
there is a wholesale copy into `pose_graph_3d.hpp` after which a fail-closed fix applied
to one reader silently never reaches the other.

**Decision: shared detail core + thin per-format readers** (not template-on-group).

- `io/pose_graph_common.hpp` — everything contract-bearing, group/dimension-generic:
  - `PoseGraphT<G> { FactorGraph graph; Values initial; }`; `PoseGraph2D` stays as the
    alias `PoseGraphT<SE2>` (no call sites break; none exist outside the header today).
  - `detail::fail(lineNo, what)`, `detail::checkId(id, lineNo)` (negative-id guard),
    `detail::insertVertex<G>(out, id, pose, lineNo)` (duplicate guard),
    `detail::noiseFromInformation<N>(Ω, lineNo)` (SPD check via our Cholesky, W = Lᵀ),
    `detail::finish(out)` (missing-vertex check), `anchorFirstPose<G>(pg, sigmas)`.
  - The fail-closed **policy** (unknown tags throw; only blank lines and `#` comments
    skipped) is documented here once and each reader's loop implements it.
- `io/pose_graph_2d.hpp`, `io/pose_graph_3d.hpp` — format loops only: tag dispatch,
  field parsing, Ω assembly from the file's entry order, measurement construction.

Why not a single reader templated on the group: the two formats share almost no parsing
— tag strings, vertex arity (4 vs 8 fields), quaternion handling, Ω size (6 vs 21
entries), and a probe-dependent coordinate transform (§3) all differ. A traits-heavy
template for exactly two formats is altitude-smell scaffolding; the part that must
never fork — the fail-closed contract — is what gets shared. Writers: `writeG2o2D`
stays; M6 adds `writeG2o3D` only if a baseline needs re-dumped 3D problems (TORO-style
conversion does not arise — all six datasets are already g2o).

## 2. 3D reader contract (`readG2o3D`)

- Tags: `VERTEX_SE3:QUAT id x y z qx qy qz qw`; `EDGE_SE3:QUAT i j x y z qx qy qz qw`
  followed by the **21** upper-triangular entries of a 6×6 Ω in row-major upper-tri
  order (i11 i12 … i16 i22 … i66). Anything else (including `VERTEX_SE2` — no mixed
  files): throw with the line number.
- Quaternion hygiene at parse: the file order is (x,y,z,w)-last → construct w-first;
  renormalize (doc 01 hygiene) and **fail closed if |‖q‖ − 1| > 1e−3** — that is file
  corruption, not float dust; canonicalize w ≥ 0.
- Ω is stored by the file over a translation-first 6-dof error whose rotational
  coordinates are format-lore until probed (§3). The reader assembles the 6×6 exactly
  as the file orders it; any convention transform decided by the probe is applied in
  ONE named place (`detail::omegaFromG2o3D`) with the probe result cited above it.
- Gauge-NEUTRAL, as in 2D: no anchor injected by the reader.

## 3. Convention probe protocol (binding before any published 3D number)

The M5 Pose2 lesson (GTSAM's chart ≠ SE(2) log, found only by probe) generalizes; for
3D there are three independent traps: (a) the 6×6 Ω block order in the FILE (t-first
vs ω-first), (b) the rotational error coordinates the file's Ω refers to (quaternion
vector part ≈ φ/2 vs log φ — a factor ≈ 4 inside Ω), (c) GTSAM `Pose3`'s tangent order
(ω, v) vs ours (ρ, φ) for any adapter code.

Probe (committed as a small script + recorded in m6.md, like the M5 chart probe):
1. Synthetic single-edge file, identity vertices, identity measurement, Ω = diag with
   six DISTINCT entries.
2. Perturb the second vertex by a pure translation δt = (0.1, 0, 0), then by a pure
   rotation δφ = (0.1, 0, 0), through BOTH our reader and `gtsam.readG2o(…, is3D=True)`.
3. The four χ² values pin (a) and (b) uniquely (distinct diagonal entries make any
   permutation/scaling visible); (c) is pinned by GTSAM's own χ² split.
4. Acceptance: our χ² and GTSAM's agree on the translation probe exactly and on the
   rotation probe up to the documented chart-vs-log factor at these small angles
   (predicted deviation < 1e−3 relative at θ = 0.1; the exact number is recorded).

## 4. Chordal initializer contract (`init/chordal.hpp`)

- API: `Values chordalInit(const FactorGraph& graph, Key anchorKey, const G& anchorPose)`
  templated over G ∈ {SE2, SE3} (the two embeddings of doc 05 §1.1/§1.4).
- Consumes `BetweenFactor<G>` edges from the graph (dynamic_cast walk — same pattern as
  `writeG2o2D`); throws if the graph contains none. Priors and other factor types are
  ignored by the initializer (they belong to the refinement objective, not to rotation
  averaging).
- Internally solves in the identity gauge (anchor node = identity, doc 05 §1.2), then
  **transports the whole solution so the anchor node equals `anchorPose`**:
  `Xᵢ ← T·Xᵢ` with `T = anchorPose · X_anchor⁻¹`. This subtlety is load-bearing: the
  bench's `anchorFirstPose` prior pins the *file's initial* pose of the lowest key; a
  chordal result left in the identity gauge would fight that prior and corrupt every
  comparison against odometry-init runs.
- Linear algebra: `linear::BlockPattern` + `orderingFor(Amd)` + `BlockCholesky` used
  directly — one symbolic + one numeric factorization for rotations (3 RHS in 3D, 1 in
  2D), one more numeric factorization + 1 RHS for translations. No solver-loop code.
- Projection: Davenport q-method per doc 05 §2 (`init/` owns it; 4×4 power iteration,
  Gershgorin shift, fail-closed). SO(2) projection is vector normalization, fail-closed
  at ‖v‖ ≈ 0.
- Fail-closed: disconnected graph surfaces as a non-SPD Cholesky (throw with context);
  projection stalls throw (doc 05 §2.2); empty/edge-free graphs throw.

## 5. Benchmark plan (`bench/pgo3d_bench.cpp` + oracle extension)

Datasets (fetched + SHA256-pinned since M0, `data/pgo3d/`): sphere_bignoise_vertex3
(sphere-a), torus3D, grid3D (cube), parking-garage, cubicle, rim.

- Per dataset, FOUR sparsam rows: {odometry, chordal} × {GN, LM} — the money experiment
  (doc 05 test 6) is these rows side by side. Median-of-5, per-iteration histories,
  x y z qx qy qz qw trajectory dumps (w LAST, matching the g2o field order — full
  poses, M5 lesson). *(Corrected at the M6 exit review, the development log: this line
  originally said w-first, contradicting the implementation and the committed
  artifacts.)*
- **Matched-initial-values design**: the GTSAM oracle runs from the SAME two initial
  value sets (the file's odometry values, and OUR chordal output exported to a g2o
  re-dump — gitignored as in M5). This isolates optimizer-vs-optimizer comparison from
  initializer quality in every row. Optionally one reference row: GTSAM's own
  `InitializePose3` — reported, not matched (it is a different initializer).
- All M5 protocol amendments are baked in from the start: λ ceiling matched at 1e12,
  GN timer excludes error evaluation, glob-driven dataset labels, `numpy<2` pin,
  thermal note if sweeps are long, losses first.
- 2D regression (doc 05 test 7): `pgo2d_bench` gains `--chordal` emitting
  `gn_chordal`/`lm_chordal` rows on M3500b/c, INTEL, MIT; the committed M5 plateaus are
  the baseline the m6.md table quotes against.

## 6. Step order (each step ends green + committed, the working ritual)

1. This design doc + math doc land (derive-first gate satisfied).
2. `PriorFactor<SE3>`/`BetweenFactor<SE3>` instantiated + Jacobian-gated (doc 02 is
   already group-generic; tolerances per doc 01 §8 SE(3) rows).
3. io seam refactor (`pose_graph_common.hpp`, 2D reader thinned — behavior identical,
   92 tests stay green) → `readG2o3D` + fail-closed battery + probe script.
4. `init/chordal.hpp` + doc 05 §5 tests 1–5 (projection battery, exact recovery 2D/3D,
   noisy recovery, disconnected fail-closed).
5. `pgo3d_bench` + oracle extension + probe results → benchmarks on all six datasets +
   2D regression rows → m6.md with losses first.
6. Milestone exit: review, CHANGELOG, tag `m6-se3-chordal`.
