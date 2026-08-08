# sparsam

**Sparse Smoothing And Mapping, built from scratch — and benchmarked against the libraries everyone actually uses.**

*(Also German for "frugal": minimal dependencies, maximal understanding.)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)

I built sparsam to answer one question rigorously: **what does it actually take to build a state-of-the-art SLAM/estimation backend from first principles?** Not to wrap GTSAM. Not to call Eigen's solvers. Every mathematically interesting component — Lie-group operations, analytic Jacobians, block-sparse Cholesky, fill-reducing ordering, the Schur complement, robust kernels, GNC — is derived on paper first, implemented from that derivation, and then measured against GTSAM and Ceres on the standard public benchmarks, with results reported in full, including the cases that favor the baselines.

```
factor graph  ──▶  linearize (analytic Jacobians, manifold-aware)
              ──▶  block-sparse H = JᵀΣ⁻¹J   (own CSR-of-blocks storage)
              ──▶  AMD / RCM ordering        (own quotient-graph implementation)
              ──▶  symbolic + numeric block Cholesky   (own left-looking factorization)
              ──▶  GN / LM / GNC step        (Schur complement for BA)
              ──▶  x ⊞ δ retraction          (never raw vector addition)
```

---

## Headline results

All numbers regenerate from committed scripts and raw CSVs (see [Benchmark methodology](#benchmark-methodology)). Machine: AMD Ryzen 9 8940HX, single-threaded, GCC 13 `-O3`.

**Bundle adjustment vs Ceres 2.2 (BAL Ladybug, sparse Schur both sides):**

| problem | cameras / points / obs | my final χ² | Ceres final χ² | gap | wall clock |
|---|---|---|---|---|---|
| ladybug-49 | 49 / 7.8k / 32k | 27 495.25 | 27 494.86 | +0.0014 % | 1.74 s vs 0.67 s |
| ladybug-73 | 73 / 11k / 46k | 34 863.20 | 34 863.24 | **−0.0001 %** | 1.57 s vs 0.48 s |
| ladybug-138 | 138 / 20k / 85k | 118 969 | 119 267 | **−0.25 %** | 9.9 s vs 4.9 s |
| ladybug-318 | 318 / 42k / 180k | 172 695 | 172 707 | **−0.007 %** | 26.5 s vs 24.0 s |

Final-cost parity within 0.25 % on all four problems — **lower than Ceres on three of them** — from identical initial values and matched, recorded convergence criteria. Ceres wins wall-clock (1.1–3.3×) almost entirely on *step count* (its trust-region damping takes 2.2–3.5× fewer iterations); per-iteration, my Schur backend is comparable on the small problems and measurably faster on the large ones (552 vs 1091 ms/iter on ladybug-318). The full account, including where every remaining millisecond goes, is in [m8.md](docs/benchmarks/m8.md).

**2D/3D pose-graph SLAM vs GTSAM 4.2 (Carlone/Grisetti benchmark suites):**

- **M3500:** final-χ² parity 0.009 %, with my GN/LM **1.7–2.1× faster** end-to-end.
- **M10000:** converges to χ²/dof ≈ 1.2 in about a second where GTSAM's LM stalls six orders of magnitude higher at matched criteria.
- **Chordal initialization (3D):** on sphere/torus/cube, odometry initialization fails outright (cube: a 79-minute failed LM run) while my chordal init → GN converges in 5–7 iterations (cube: ~2 minutes, χ²/dof ≈ 1.0). Parity with GTSAM ≤ 0.214 % on every mutually-converged pair.
- **Sparse Cholesky core:** 4.45 ms factor+solve on M3500 under my own AMD ordering — a 365× spread vs the natural ordering, measured, on my own quotient-graph implementation.

**Robust estimation vs injected outliers (Huber / Cauchy / Geman-McClure / GNC-GM / GNC-TLS):** a full grid of 3 contamination patterns × 8 ratios (10–80 %) × 5 methods on M3500, with false loop closures whose noise models are copied from real inliers so they cannot be detected by their covariance. **GNC-TLS converges on all 24 of its rows** and, at **80 % contamination**, still classifies inliers at precision 0.964 / recall 0.837 (random), 0.992 / **1.000** (local), 0.925 / 0.790 (clustered) — against Huber's 0.435 / 0.493 / 0.271 recall at the same ratios. The same grid on INTEL, where initialization runs on the already-contaminated graph, collapses to near-zero recall — a result reported in full in [m7.md](docs/benchmarks/m7.md), because it shows the limit of robust kernels: they cannot repair an initialization the outliers already poisoned. The 3D study is still being generated.

<p align="center">
  <img src="docs/benchmarks/m8/m8_convergence.png" alt="BA convergence vs Ceres" width="90%">
</p>
<p align="center">
  <img src="docs/benchmarks/m6/trajectories.png" alt="3D pose-graph trajectories" width="90%">
</p>

---

## The dependency policy

The entire value of this project is provable understanding, so the core library obeys a hard rule, enforced by a self-testing automated gate:

- `src/` may use the C++ standard library and **Eigen dense fixed-size types only**.
- Not permitted in core: GTSAM, g2o, Ceres, Sophus, manif, SuiteSparse/CHOLMOD, `Eigen/Sparse`, every Eigen decomposition class (`LLT`, `JacobiSVD`, `SelfAdjointEigenSolver`, …), and any autodiff.
- Sparse storage, symbolic analysis, ordering (RCM and a quotient-graph AMD with the Amestoy–Davis–Duff degree bound), numeric block Cholesky, Schur elimination, all solvers, and **all Jacobians (analytic, by hand)** are written from scratch, from papers and textbooks — Barfoot, Dellaert & Kaess, Solà's micro-Lie theory, Davis's sparse-matrix methods.
- Every factor's analytic Jacobian must register with a mandatory test gate that checks it against central differences at randomized manifold linearization points.
- GTSAM and Ceres appear **only** in `bench/` as comparison oracles, behind an off-by-default CMake flag. The Ceres oracle binary deliberately shares no code with the library — comparisons happen at the CSV level.

The gate itself is tested: `scripts/check_forbidden_includes.sh --self-test` verifies the patterns catch 31 out-of-policy constructs and pass 9 legitimate ones, including decomposition *class use* pulled in through transitive includes.

## Derive first, code second

Every mathematical component has its derivation committed **before** the implementation:

| doc | contents |
|---|---|
| [01 — Lie groups](docs/math/01-lie-groups.md) | SO(2)/SE(2)/SO(3)/SE(3): exp/log, Adjoint, left/right Jacobians, retract/local conventions |
| [02 — Factor graphs](docs/math/02-factor-graphs-linearization.md) | Manifold linearization, whitening, the information-form normal equations |
| [03 — GN & LM](docs/math/03-gauss-newton-lm.md) | Damping, Nielsen adaptation, gain ratio, convergence criteria with explicit plateau semantics |
| [04 — Sparse Cholesky & ordering](docs/math/04-sparse-cholesky-ordering.md) | Elimination trees, symbolic factorization, fill, RCM, quotient-graph AMD |
| [05 — Chordal initialization](docs/math/05-chordal-init.md) | Rotation-averaging relaxation (row-decoupled), certified SVD-free q-method projection to SO(3) |
| [06 — Robust estimation & GNC](docs/math/06-robust-gnc.md) | M-estimation, IRLS, Black–Rangarajan duality, GNC-GM/TLS schedules |
| [07 — Schur complement & BA](docs/math/07-schur-complement-ba.md) | The BAL camera model with analytic Jacobians, damped Schur elimination, Jacobi scaling — including a measured account of why the monocular BA Hessian is gauge-singular |

The design contracts in [docs/design/](docs/design/) record the engineering decisions (module seams, failure semantics, benchmark protocols) and the corrections made when reality disagreed with the plan — those corrections stay in the record with dated amendment banners rather than being silently rewritten.

## Benchmark methodology

Benchmark records live in [docs/benchmarks/](docs/benchmarks/), one per milestone, and every one follows the same rules:

1. **Same initial values and matched convergence criteria** across solvers — every solver parameter on both sides recorded in the committed CSVs, including the ones that favor the baselines. (An early review caught an unmatched λ-ceiling default that had inflated an apparent margin by 10⁴×; the protocol has required exhaustive parameter recording ever since.)
2. **Median-of-5 timing** with machine specs, converged rows only; non-converged runs are timed once and reported as such.
3. **Raw CSVs and regeneration commands committed** — every number in every table regenerates from a committed script against pinned datasets (`scripts/fetch_datasets.sh`, SHA256-verified).
4. **Limitations lead.** Each record opens with the cases that went against me: where Ceres is faster and why, where chordal initialization degrades (m3500c at σ_R = 0.3 — measured, with the diagnostic probe committed), where my LM plateaus and GTSAM's doesn't, which datasets carry invalid information matrices that I reject fail-closed while other systems silently ingest.
5. **Adversarial self-review at every milestone.** Before a milestone closes, the diff gets attacked from independent angles (correctness, benchmark integrity, record accuracy); the findings — including a memory-safety defect behind a satisfiable key-contract and a convergence claim that couldn't be proven from the committed record — get fixed, tested, and documented, not quietly patched.

## Architecture

```
src/sparsam/
  lie/        SO2, SE2, SO3, SE3 — exp/log/Adjoint/Jacobians, retract/local
  graph/      Key, Values (manifold container), Factor, NoiseModel, FactorGraph,
              BalCamera (SE(3)×ℝ³ product manifold for bundle adjustment)
  linear/     BlockSparseMatrix (CSR-of-blocks), symbolic Cholesky, RCM/AMD,
              left-looking numeric block Cholesky, dense & sparse & Schur backends
  nonlinear/  GN, LM, GNC — policy classes over one linearize→solve→retract loop
  slam/       Between/Prior/Snavely-projection factors, robust kernels
  init/       chordal initialization (rotation relaxation + certified projection)
  io/         fail-closed g2o / TORO / BAL parsers (unknown tags throw; silent
              skipping would hand the optimizer a different problem)
```

Design choices that matter:

- **Information form throughout** (H = JᵀΣ⁻¹J, factored H = LLᵀ) with the backend seam at `linearize / b() / solveDamped` — GN, LM, and GNC are written once and run unchanged over the dense, sparse, and Schur backends. The backends are proven equivalent to ~1e−16 by test.
- **State updates are always x ⊞ δ** via retraction. There is no raw vector addition on manifold states anywhere in the codebase.
- **Fail-closed everywhere.** Malformed files, non-PSD information matrices, gapped key sets, non-finite projections, structure misuse after caching — all throw rather than corrupt. Several of these guards exist because adversarial review demonstrated real memory corruption without them.
- **Determinism.** Injected-outlier experiments are seeded per configuration, so any row of any benchmark reproduces independently — which is also what makes the sweep runner resumable and parallelizable.

## Building and testing

```bash
cmake -S . -B build -G Ninja          # Release by default
cmake --build build
ctest --test-dir build                # 147 tests: unit, property, equivalence, regression
bash scripts/check_format.sh          # clang-format gate (pinned version)
bash scripts/check_forbidden_includes.sh   # the dependency-policy gate (+ --self-test)
```

Sanitizer build (ASan + UBSan, the full suite runs clean):

```bash
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSPARSAM_SANITIZE=ON
cmake --build build-san && ctest --test-dir build-san
```

Benchmarks against the baselines:

```bash
./scripts/fetch_datasets.sh                       # SHA256-pinned dataset download
cmake -S . -B build-bench -DSPARSAM_BUILD_BENCH=ON  # links system Ceres (oracle only)
# per-milestone regeneration commands are at the top of each docs/benchmarks/mX.md
```

The test suite is worth a look in its own right: every Lie group is property-tested against its axioms and its numerical Jacobians across magnitude regimes; every factor passes the analytic-vs-central-difference gate at randomized linearization points; the sparse and Schur backends are proven equal to the dense reference across damping values; the robust kernels are pinned to hand-derived anchor values; and the BA fixture encodes the measured gauge/observability analysis from the derivation docs.

## Limitations

- Ceres beats me on wall-clock for bundle adjustment (1.1–3.3×), overwhelmingly via its trust-region step quality rather than per-iteration linear algebra. A damping upgrade is the obvious next lever and is scoped in the changelog.
- My LM can plateau-crawl on plateau-heavy 2D problems where GTSAM's damping escapes; recorded per-dataset in [m5.md](docs/benchmarks/m5.md).
- Chordal initialization degrades under very high rotation noise (m3500c at σ_R = 0.3); the norm-decay diagnostic is committed alongside the result.
- On fill-heavy 3D pose graphs, GTSAM's per-iteration linear algebra is ~3–5× faster than my simplicial block Cholesky (supernodes are the known, unimplemented answer — measured and scoped, not hand-waved).
- The robustness (GNC) benchmark record is still being generated; the implementation and its unit-level proofs are complete, and the record lands when the full sweep does.

## License

MIT — see [LICENSE](LICENSE). If you use the derivation docs or the benchmark protocol in your own work, a citation of this repository is appreciated.
