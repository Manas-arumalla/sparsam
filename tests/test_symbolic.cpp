#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "sparsam/linear/block_pattern.hpp"
#include "sparsam/linear/dense_cholesky.hpp"
#include "sparsam/linear/symbolic.hpp"

// Contract: docs/math/04 §6 items 1–2 — etree and pattern(L) against an
// independent brute-force elimination-game oracle (doc §1), which needs no
// numerics at all: fill is a purely graph-theoretic object.

namespace sparsam::linear {
namespace {

using Edges = std::vector<std::pair<int, int>>;

// Brute-force elimination game on a dense adjacency matrix: eliminating k
// connects all later neighbors pairwise. O(n³), oracle-only.
std::vector<std::vector<bool>> fillPatternBruteForce(int n, const Edges& edges) {
  std::vector<std::vector<bool>> adj(n, std::vector<bool>(n, false));
  for (const auto& [a, b] : edges) {
    if (a == b) continue;
    adj[a][b] = adj[b][a] = true;
  }
  for (int k = 0; k < n; ++k) {
    for (int i = k + 1; i < n; ++i) {
      if (!adj[i][k]) continue;
      for (int j = i + 1; j < n; ++j) {
        if (adj[j][k]) adj[i][j] = adj[j][i] = true;
      }
    }
  }
  return adj;  // lower part = pattern of L (strict)
}

std::vector<int> etreeBruteForce(const std::vector<std::vector<bool>>& fill) {
  const int n = static_cast<int>(fill.size());
  std::vector<int> parent(n, -1);
  for (int j = 0; j < n; ++j) {
    for (int i = j + 1; i < n; ++i) {
      if (fill[i][j]) {
        parent[j] = i;
        break;
      }
    }
  }
  return parent;
}

Edges randomEdges(std::mt19937_64& rng, int n, double density, bool spine = true) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  Edges e;
  // Disconnected multi-root patterns exercise the row-subtree walk's
  // nontrivial termination argument (M4 review: safety lived in a theorem).
  if (spine) {
    for (int i = 1; i < n; ++i) e.emplace_back(i - 1, i);
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (u(rng) < density) e.emplace_back(i, j);
    }
  }
  return e;
}

std::vector<int> randomDims(std::mt19937_64& rng, int n) {
  const int choices[] = {1, 2, 3, 6};
  std::uniform_int_distribution<int> pick(0, 3);
  std::vector<int> dims(n);
  for (auto& d : dims) d = choices[pick(rng)];
  return dims;
}

TEST(Symbolic, MatchesBruteForceOnRandomGraphs) {  // contract items 1–2
  std::mt19937_64 rng(501);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 5 + static_cast<int>(rng() % 56);  // 5..60
    const double density = (trial % 4 == 0) ? 0.5 : (trial % 4 == 1) ? 0.15 : 0.02;
    const Edges edges = randomEdges(rng, n, density, /*spine=*/trial % 4 != 3);
    const BlockPattern p(randomDims(rng, n), edges);

    const auto fill = fillPatternBruteForce(n, edges);
    ASSERT_EQ(eliminationTree(p), etreeBruteForce(fill)) << "n=" << n;

    const SymbolicFactor s = symbolicCholesky(p);
    for (int j = 0; j < n; ++j) {
      std::vector<int> expected;
      for (int i = j + 1; i < n; ++i) {
        if (fill[i][j]) expected.push_back(i);
      }
      ASSERT_EQ(s.lowerRows[static_cast<std::size_t>(j)], expected) << "n=" << n << " col " << j;
    }
  }
}

TEST(Symbolic, ChainHasNoFill) {  // band preserved on a pure chain
  const int n = 40;
  Edges e;
  for (int i = 1; i < n; ++i) e.emplace_back(i - 1, i);
  const BlockPattern p(std::vector<int>(n, 3), e);
  const SymbolicFactor s = symbolicCholesky(p);
  for (int j = 0; j < n; ++j) {
    const auto& rows = s.lowerRows[static_cast<std::size_t>(j)];
    if (j + 1 < n) {
      ASSERT_EQ(rows, std::vector<int>{j + 1});  // exactly the sub-diagonal
    } else {
      ASSERT_TRUE(rows.empty());
    }
    ASSERT_EQ(s.parent[static_cast<std::size_t>(j)], j + 1 < n ? j + 1 : -1);  // etree = path
  }
}

TEST(Symbolic, StarFillDependsOnCenterPosition) {  // doc 04 §1 arrow example
  const int n = 12;
  Edges centerFirst;  // center is block 0 → eliminated first → full fill
  for (int i = 1; i < n; ++i) centerFirst.emplace_back(0, i);
  const SymbolicFactor bad = symbolicCholesky(BlockPattern(std::vector<int>(n, 2), centerFirst));

  Edges centerLast;  // center is block n-1 → eliminated last → zero fill
  for (int i = 0; i + 1 < n; ++i) centerLast.emplace_back(i, n - 1);
  const SymbolicFactor good = symbolicCholesky(BlockPattern(std::vector<int>(n, 2), centerLast));

  // center-first: eliminating 0 cliques all leaves → dense L.
  EXPECT_EQ(bad.blockCount, static_cast<long long>(n) * (n + 1) / 2);
  // center-last: L pattern == H pattern (n-1 off-diagonal blocks + n diagonals).
  EXPECT_EQ(good.blockCount, static_cast<long long>(n) + (n - 1));
  EXPECT_LT(good.factorFlops, bad.factorFlops);
}

TEST(Symbolic, PatternMatchesNumericDenseCholesky) {
  // Independent-premise oracle (M4 review): the brute-force oracle IS the
  // elimination game, so game==numeric-L equivalence was never tested. Here
  // the oracle is an actual dense numeric factorization with random values.
  std::mt19937_64 rng(505);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int trial = 0; trial < 40; ++trial) {
    const int n = 4 + static_cast<int>(rng() % 12);
    const Edges edges = randomEdges(rng, n, 0.2, trial % 3 != 2);
    const BlockPattern p(randomDims(rng, n), edges);
    const int d = p.dim();
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(d, d);
    // Random values ONLY on pattern blocks (structural zeros exact).
    for (int j = 0; j < n; ++j) {
      for (int a = 0; a < p.blockDim(j); ++a) {
        for (int b2 = 0; b2 <= a; ++b2) {
          h(p.offset(j) + a, p.offset(j) + b2) = h(p.offset(j) + b2, p.offset(j) + a) = u(rng);
        }
      }
      for (int i : p.lowerRows(j)) {
        for (int a = 0; a < p.blockDim(i); ++a) {
          for (int b2 = 0; b2 < p.blockDim(j); ++b2) {
            h(p.offset(i) + a, p.offset(j) + b2) = h(p.offset(j) + b2, p.offset(i) + a) = u(rng);
          }
        }
      }
    }
    // Exact Gershgorin dominance: keeps off/diag ratios O(1/deg) so deep fill
    // entries stay far above the detection threshold (a flat +2·dim made
    // depth-k fill decay like (2·dim)^-k and dip below any fixed threshold).
    for (int r = 0; r < d; ++r) {
      h(r, r) += h.row(r).cwiseAbs().sum() - std::abs(h(r, r)) + 1.0;
    }
    ASSERT_TRUE(choleskyInPlace(h));  // h now holds numeric L
    const SymbolicFactor s = symbolicCholesky(p);
    for (int j = 0; j < n; ++j) {
      std::vector<int> numeric;
      for (int i = j + 1; i < n; ++i) {
        const bool nz =
            h.block(p.offset(i), p.offset(j), p.blockDim(i), p.blockDim(j)).cwiseAbs().maxCoeff() >
            1e-13;
        if (nz) numeric.push_back(i);
      }
      // Soundness (always true for correct code): numeric ⊆ symbolic.
      const auto& sym = s.lowerRows[static_cast<std::size_t>(j)];
      for (int i : numeric) {
        ASSERT_TRUE(std::find(sym.begin(), sym.end(), i) != sym.end())
            << "numeric L has a block OUTSIDE the symbolic pattern: n=" << n << " (" << i << ","
            << j << ")";
      }
      // Tightness (generic values): the prediction must equal the numeric
      // pattern — deep-fill decay handled by the Gershgorin scaling above.
      ASSERT_EQ(sym, numeric) << "n=" << n << " col " << j;
    }
  }
}

TEST(Symbolic, ScalarCountsMatchOffsets) {
  std::mt19937_64 rng(502);
  const Edges edges = randomEdges(rng, 30, 0.1);
  const auto dims = randomDims(rng, 30);
  const BlockPattern p(dims, edges);
  int total = 0;
  for (int d : dims) total += d;
  EXPECT_EQ(p.dim(), total);
  EXPECT_EQ(p.offset(0), 0);
  for (int i = 1; i < 30; ++i) {
    EXPECT_EQ(p.offset(i), p.offset(i - 1) + p.blockDim(i - 1));
  }
}

}  // namespace
}  // namespace sparsam::linear
