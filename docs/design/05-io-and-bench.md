# M5 design — io/ parsers and the benchmark harness

*(Design doc, written before the implementation. No new math in M5 — the derive-first
rule is satisfied by docs/math/02–04; this document fixes the engineering contracts.)*

## io/ parsers (core)

`src/sparsam/io/pose_graph_2d.hpp`: `readG2o2D` (VERTEX_SE2/EDGE_SE2) and `readToro2D`
(VERTEX2/EDGE2), both returning `{FactorGraph, Values}`.

- **Fail-closed** (M4 review lesson): every line either parses completely or throws with
  the line number; duplicate vertices throw; an edge referencing a missing vertex throws
  at end-of-parse. No silent zero-initialized poses. Unknown tags throw too (M5 review:
  silently skipping 3D/landmark content would hand the optimizer a different problem than
  the file describes) — only blank lines and `#` comments are skipped. Negative ids throw
  rather than wrapping through the unsigned Key.
- **Gauge-NEUTRAL** (M4 review seam decision): the parser returns the file's graph and
  nothing else — no anchor prior injected. Anchoring is the harness's job
  (`anchorFirstPose` helper, same header), because cross-solver comparisons must apply
  the SAME gauge treatment to every solver explicitly (the benchmark protocol "matched problems").
- Information matrices: g2o EDGE_SE2 upper-tri order (I11 I12 I13 I22 I23 I33); TORO
  EDGE2 order (ff fs ss rr fr sr) = ((0,0),(0,1),(1,1),(2,2),(0,2),(1,2)) per the TORO
  documentation. Ω = LLᵀ via our Cholesky ⇒ whitening W = Lᵀ (WᵀW = Ω, doc 02). The TORO
  edge-direction convention is validated EMPIRICALLY (a wrong direction cannot reach
  dof-scale χ² on M10000) and unit-tested with a hand-built Ω.
- `writeG2o2D(graph-agnostic: poses + edges)` — minimal writer so TORO datasets can be
  handed to GTSAM (which reads g2o only) as byte-equivalent problems.
- The M4 `tests/g2o_reader_minimal.hpp` is retired; its users migrate to io/.

## Benchmark harness

`bench/pgo2d_bench.cpp` (no external deps — always built, outside the
`SPARSAM_BUILD_EXAMPLES` flag): loads a dataset (g2o or TORO by extension), anchors the
first pose (σ = 1e-3, documented), runs GN and LM over `SparseBackend(AMD)` with
**median-of-5 timing** (the benchmark protocol; the reps must agree bitwise on χ² or the run aborts),
and emits:
- a results-CSV row per (dataset, solver): χ²_init, χ²_final, iterations, converged,
  message, wall-time median/min/max over the 5 reps;
- a per-iteration history CSV per (dataset, solver): iteration, χ², λ, accepted, seconds
  (rejected rows carry the rejected candidate's χ² — the M3 recording convention);
- trajectory dumps (initial + final **x, y, θ** per pose — full poses so either stack's
  estimate can be re-scored under the other's objective) for the before/after plots.
- The `.g2o` re-dump per dataset feeds the oracle an identical problem for every input
  (not just TORO); the dumps are dataset copies and are **gitignored, never committed**
  (M5 review — same policy as `data/`).

**GTSAM comparison** (`python/bench_m5_gtsam.py`, pip wheel 4.2.1 — decision journaled:
the PLAN's C++ `bench/` adapters behind a CMake flag are deferred; the wheel drives the
same C++ optimizer core, so χ²-parity and whole-solve wall time are fair, and it removes
a heavy build dependency. Revisit if M6+ needs finer timing splits):
- `gtsam.readG2o(path, is3D=False)` + `PriorFactorPose2` with OUR anchor sigmas — the
  matched gauge treatment.
- GaussNewton and LevenbergMarquardt with criteria matched as closely as GTSAM's params
  allow (relativeErrorTol = ε₃, absoluteErrorTol = 0, maxIterations matched, and
  **lambdaUpperBound = 1e12 = our `LmParams.maxLambda`** — GTSAM's 1e5 default caps LM's
  damping seven orders of magnitude earlier and materially changes hard-set plateaus;
  M5 review). λ-initial policies differ by formulation (GTSAM: fixed 1e-5; ours:
  1e-5·max diag H) and are reported, not matched. Stopping rules reported per run
  (the benchmark protocol). Timing is median-of-5 with the timer closed before any error evaluation,
  mirroring the C++ bench. Dataset labels default to globbing the bench's `.g2o` output,
  so the two harnesses cannot drift apart through a hand-synced list. The wheel needs
  `numpy<2`.
- **χ² convention**: GTSAM's `graph.error()` is ½·Σ‖whitened r‖² — parity compares our
  χ² against **2×** GTSAM's error. Getting this factor wrong would double-count every
  comparison; it is unit-checked in the harness on a single-edge problem.
- Exit criterion (milestone M5, as amended in the development log/e20): |χ²_ours − χ²_gtsam| ≤ 0.5%
  on mutually-converged runs; unconverged plateaus reported as such, never as parity.

**Datasets**: M3500 (+a/b/c noise variants), INTEL, MIT (g2o); M10000 (TORO). Every
attempted dataset appears in the results, including failures (§9).

**ATE**: the fetched dataset files carry no ground truth; evo/ATE is deferred until GT
sources are added (recorded in m5.md — χ² parity + before/after trajectories
are the M5 evidence).

**Artifacts**: docs/benchmarks/m5/ (results CSVs, per-iteration history CSVs, trajectory
dumps, PNG), docs/benchmarks/m5.md with machine spec, exact regeneration commands, and
losses reported as prominently as wins. README gains its first results section after the
numbers exist.
