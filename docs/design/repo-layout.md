# Repo layout and build conventions

*(M0 design doc. Updated as modules land.)*

## Layout

| Path | What lives there | Rules |
|---|---|---|
| `src/sparsam/` | The core library: `lie/`, `graph/`, `linear/`, `nonlinear/`, `slam/`, `init/`, `cov/`, `io/` | Dependency policy enforced by `scripts/check_forbidden_includes.sh` in CI (self-testing, fails closed) |
| `tests/` | GoogleTest suites, one `test_<module>.cpp` per module | Every factor must register with the Jacobian gate (from M2) |
| `scripts/` | Repo tooling: dataset fetching, format + dependency checks shared by automation and local dev | Bash, `set -euo pipefail`, fail closed |
| `data/` | Fetched datasets (gitignored, root-anchored `/data/`) | Only ever produced by `scripts/fetch_datasets.sh`; a file exists at its canonical path only if it matched its SHA256 pin |
| `docs/math/` | Derivations, written before their implementation | The proof of understanding |
| `docs/design/` | Architecture notes per module | This file and successors |
| `docs/benchmarks/` | Per-milestone recorded results + raw CSVs | The benchmark protocol |
| `bench/`, `bindings/`, `examples/`, `python/` | Arrive at M5+, M4+, M3+, M5+ respectively | Baselines only under `bench/` |

## Build

- CMake ≥ 3.22, C++20, no compiler extensions. Single library target `sparsam` (STATIC — it will accumulate .cpp files; see the development log). `CMAKE_POSITION_INDEPENDENT_CODE ON` repo-wide for the future pybind11 module link.
- The version string has one source of truth: `project(VERSION ...)`, injected as the `SPARSAM_VERSION` compile definition into the library and tests.
- Warning policy lives on one `sparsam_warnings` INTERFACE target that every in-repo target links.
- `SPARSAM_BUILD_TESTS` (default ON) — GoogleTest via FetchContent, pinned by tag in `tests/CMakeLists.txt` (shallow clone, gmock disabled).
- `SPARSAM_SANITIZE` — ASan+UBSan applied **build-wide** (including GoogleTest, avoiding mixed-instrumentation false positives) with `-fno-sanitize-recover=all` so UBSan findings actually fail the run.
- Local workflow: `cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build`.

## CI (.github/workflows/ci.yml)

Triggers: pushes to `main` and all pull requests (feature branches get CI by opening a PR). Read-only token, per-job timeouts, superseded runs auto-cancelled.

- **build-test** — a matrix over `{release, sanitize}` configs sharing one job definition, so the two lanes cannot drift.
- **lint** — `scripts/check_format.sh` (same script and same pinned clang-format version as local dev, enforced by the version check inside the script; the pin lives in `.clang-format-version`) plus `scripts/check_forbidden_includes.sh --self-test` followed by the real scan.

## Datasets

`scripts/fetch_datasets.sh` fetches every benchmark dataset in its manifest with SHA256 pins. `--print-hashes` downloads fresh copies to a scratch dir — never into `data/` — and prints pins for new datasets. BAL `.txt` files are regenerated whenever their verified `.bz2` changes.
