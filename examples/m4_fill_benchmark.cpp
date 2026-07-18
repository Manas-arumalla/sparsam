// M4 benchmark (docs/math/04 §6 items 9–10): fill-in + median-of-5
// factor+solve timing for natural/RCM/AMD on chain/grid/random/M3500, and
// the <1 s exit criterion on the real M3500.
//
// Regenerate (the benchmark protocol; needs data/ from scripts/fetch_datasets.sh); exact
// copy-pasteable commands live in docs/benchmarks/m4.md.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <random>
#include <utility>
#include <vector>

#include "sparsam/io/pose_graph_2d.hpp"
#include "sparsam/linear/block_cholesky.hpp"
#include "sparsam/linear/block_matrix.hpp"
#include "sparsam/linear/ordering.hpp"
#include "sparsam/linear/sparse_backend.hpp"
#include "sparsam/linear/symbolic.hpp"

namespace {

using namespace sparsam;
using linear::BlockCholesky;
using linear::BlockMatrix;
using linear::BlockPattern;
using linear::OrderingChoice;
using linear::orderingFor;
using linear::orderingName;
using Edges = std::vector<std::pair<int, int>>;

constexpr OrderingChoice kAll[] = {OrderingChoice::Natural, OrderingChoice::Rcm,
                                   OrderingChoice::Amd};

// Deterministic SPD values on a pattern (Gershgorin-dominant) — timing only
// needs A valid system per structure, not identical values across orderings.
void fillSpd(BlockMatrix& m, const BlockPattern& p, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int j = 0; j < p.numBlocks(); ++j) {
    auto& d = m.diag(j);
    for (int a = 0; a < d.rows(); ++a) {
      for (int b = 0; b <= a; ++b) d(a, b) = d(b, a) = u(rng);
    }
    double nb = 0;
    for (std::size_t idx = 0; idx < p.lowerRows(j).size(); ++idx) {
      auto& blk = m.off(j, static_cast<int>(idx));
      for (int a = 0; a < blk.rows(); ++a) {
        for (int b = 0; b < blk.cols(); ++b) blk(a, b) = u(rng);
      }
      nb += 1.0;
    }
    d.diagonal().array() += 4.0 + 3.0 * (nb + static_cast<double>(p.earlierCols(j).size()));
  }
}

double medianFactorSolveMs(const BlockPattern& permuted) {
  BlockMatrix h(permuted);
  fillSpd(h, permuted, 99);
  BlockCholesky chol(permuted);
  Eigen::VectorXd x0 = Eigen::VectorXd::Ones(permuted.dim());
  std::vector<double> ms;
  for (int rep = 0; rep < 5; ++rep) {
    Eigen::VectorXd x = x0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!chol.factor(h, 0.0)) return -1.0;
    chol.solveInPlace(x);
    ms.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  return ms[2];
}

void row(const char* problem, const BlockPattern& natural, OrderingChoice c) {
  const BlockPattern permuted = permutePattern(natural, orderingFor(c, natural));
  const auto s = linear::symbolicCholesky(permuted);
  const double ms = medianFactorSolveMs(permuted);
  std::printf("%s,%s,%lld,%lld,%lld,%.2f\n", problem, orderingName(c), s.blockCount, s.scalarNnz,
              s.factorFlops, ms);
}

Edges chainEdges(int n) {
  Edges e;
  for (int i = 1; i < n; ++i) e.emplace_back(i - 1, i);
  return e;
}

Edges gridEdges(int rows, int cols) {
  Edges e;
  const auto id = [cols](int r, int c) { return r * cols + c; };
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      if (c + 1 < cols) e.emplace_back(id(r, c), id(r, c + 1));
      if (r + 1 < rows) e.emplace_back(id(r, c), id(r + 1, c));
    }
  }
  return e;
}

Edges randomSparseEdges(int n, double density, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  Edges e = chainEdges(n);
  for (int i = 0; i < n; ++i) {
    for (int j = i + 2; j < n; ++j) {
      if (u(rng) < density) e.emplace_back(i, j);
    }
  }
  return e;
}

int runAll(const char* g2oPath) {
  std::printf("problem,ordering,l_blocks,l_scalar_nnz,factor_flops,factor_solve_ms\n");
  {
    const BlockPattern p(std::vector<int>(1000, 3), chainEdges(1000));
    for (auto c : kAll) row("chain1000", p, c);
  }
  {
    const BlockPattern p(std::vector<int>(900, 3), gridEdges(30, 30));
    for (auto c : kAll) row("grid30x30", p, c);
  }
  {
    const BlockPattern p(std::vector<int>(800, 3), randomSparseEdges(800, 0.004, 77));
    for (auto c : kAll) row("random800", p, c);
  }

  std::ifstream file(g2oPath);
  if (!file) {
    std::fprintf(stderr, "M3500 not found at %s — run scripts/fetch_datasets.sh\n", g2oPath);
    return 1;
  }
  auto problem = io::readG2o2D(file);
  io::anchorFirstPose(problem);  // gauge treatment is harness-side (docs/design/05)
  std::fprintf(stderr, "M3500: %zu variables, %zu factors\n", problem.initial.size(),
               problem.graph.factors().size());

  Eigen::VectorXd deltaRef;
  for (auto c : kAll) {
    linear::SparseBackend backend(c);
    const double chi2 = backend.linearize(problem.graph, problem.initial);
    std::vector<double> ms;
    Eigen::VectorXd delta;
    for (int rep = 0; rep < 5; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      if (!backend.solveDamped(0.0, delta)) {
        std::fprintf(stderr, "factor failed for %s\n", orderingName(c));
        return 1;
      }
      ms.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    const auto& s = backend.symbolic();
    std::printf("m3500,%s,%lld,%lld,%lld,%.2f\n", orderingName(c), s.blockCount, s.scalarNnz,
                s.factorFlops, ms[2]);
    std::fprintf(stderr, "m3500/%s: chi2 %.6e, median factor+solve %.2f ms\n", orderingName(c),
                 chi2, ms[2]);
    // Cross-ordering agreement: three independent factorizations, one δ.
    // Gate at 1e-8: the measured divergence is ~4e-10 and toolchain
    // FMA/vectorization variation needs headroom (M4 review).
    if (deltaRef.size() == 0) {
      deltaRef = delta;
    } else {
      const double diff =
          (delta - deltaRef).cwiseAbs().maxCoeff() / std::max(1.0, deltaRef.cwiseAbs().maxCoeff());
      std::fprintf(stderr, "m3500/%s: delta rel diff vs natural %.2e\n", orderingName(c), diff);
      if (diff > 1e-8) {
        std::fprintf(stderr, "ORDERING DISAGREEMENT — investigate\n");
        return 1;
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return runAll(argc > 1 ? argv[1] : "data/pgo2d/input_M3500_g2o.g2o");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "m4_fill_benchmark: %s\n", e.what());
    return 1;
  }
}
