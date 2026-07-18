#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <utility>
#include <vector>

#include "sparsam/linear/block_pattern.hpp"
#include "sparsam/linear/ordering.hpp"
#include "sparsam/linear/symbolic.hpp"

// Contract: docs/math/04 §6 items 4–6. Orderings can only be BAD, not wrong —
// validity is exact (a bijection), quality is measured through the symbolic
// fill counts of the permuted pattern.

namespace sparsam::linear {
namespace {

using Edges = std::vector<std::pair<int, int>>;

long long fillNnz(const BlockPattern& p, const std::vector<int>& order) {
  return symbolicCholesky(permutePattern(p, order)).scalarNnz;
}

std::vector<int> naturalOrder(int n) {
  std::vector<int> o(n);
  for (int i = 0; i < n; ++i) o[static_cast<std::size_t>(i)] = i;
  return o;
}

void expectPermutation(const std::vector<int>& order, int n) {
  ASSERT_EQ(static_cast<int>(order.size()), n);
  std::vector<bool> seen(static_cast<std::size_t>(n), false);
  for (int v : order) {
    ASSERT_GE(v, 0);
    ASSERT_LT(v, n);
    ASSERT_FALSE(seen[static_cast<std::size_t>(v)]) << "duplicate " << v;
    seen[static_cast<std::size_t>(v)] = true;
  }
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

TEST(Ordering, ValidPermutationsOnRandomGraphs) {  // item 4 (validity half)
  std::mt19937_64 rng(601);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int trial = 0; trial < 50; ++trial) {
    const int n = 5 + static_cast<int>(rng() % 60);
    Edges e;
    for (int i = 1; i < n; ++i) e.emplace_back(i - 1, i);
    for (int i = 0; i < n; ++i) {
      for (int j = i + 2; j < n; ++j) {
        if (u(rng) < 0.08) e.emplace_back(i, j);
      }
    }
    const BlockPattern p(std::vector<int>(n, 3), e);
    expectPermutation(rcmOrdering(p), n);
    expectPermutation(amdOrdering(p), n);
  }
}

TEST(Ordering, ChainStaysFillFreeUnderRcm) {  // item 5 (band preserved)
  const int n = 50;
  Edges e;
  for (int i = 1; i < n; ++i) e.emplace_back(i - 1, i);
  const BlockPattern p(std::vector<int>(n, 3), e);
  const long long noFill = symbolicCholesky(p).scalarNnz;  // natural chain has zero fill
  EXPECT_EQ(fillNnz(p, rcmOrdering(p)), noFill);
  EXPECT_EQ(fillNnz(p, amdOrdering(p)), noFill);  // MD on a chain is also fill-free
}

TEST(Ordering, StarCenterEliminatedLast) {  // item 5 (arrow matrix, doc §1)
  const int n = 15;
  Edges e;  // center = block 0, worst possible natural position
  for (int i = 1; i < n; ++i) e.emplace_back(0, i);
  const BlockPattern p(std::vector<int>(n, 2), e);

  const auto rcm = rcmOrdering(p);
  const auto amd = amdOrdering(p);
  // Both heuristics must avoid the O(n²) fill of eliminating the hub early:
  // zero fill == L pattern has exactly the star's own blocks.
  const long long starNnz =
      symbolicCholesky(BlockPattern(std::vector<int>(n, 2),
                                    [&] {
                                      Edges last;  // star with center indexed last = fill-free
                                      for (int i = 0; i + 1 < n; ++i) last.emplace_back(i, n - 1);
                                      return last;
                                    }()))
          .scalarNnz;
  EXPECT_EQ(fillNnz(p, amd), starNnz);
  EXPECT_EQ(fillNnz(p, rcm), starNnz);
  // AMD defers the hub while it still has ≥ 2 live neighbors (eliminating it
  // any earlier would clique the remaining leaves). Once one leaf remains the
  // hub's degree is 1 and a tie-break may take it second-to-last — still
  // fill-free, so the position bound is n−2, not n−1.
  const auto hubPos = std::find(amd.begin(), amd.end(), 0) - amd.begin();
  EXPECT_GE(hubPos, n - 2);
  // RCM provably lands the hub second-to-last (CM visits it second from a
  // pseudo-peripheral leaf; reversal maps it to n-2) — doc §6 item 5 amended.
  const auto rcmHubPos = std::find(rcm.begin(), rcm.end(), 0) - rcm.begin();
  EXPECT_GE(rcmHubPos, n - 2);
}

TEST(Ordering, OrderingsBeatNaturalOnGrid) {  // item 6, measured not assumed
  const BlockPattern p(std::vector<int>(15 * 15, 3), gridEdges(15, 15));
  const long long natural = fillNnz(p, naturalOrder(15 * 15));
  const long long amd = fillNnz(p, amdOrdering(p));
  const long long rcm = fillNnz(p, rcmOrdering(p));
  EXPECT_LT(amd, natural);
  EXPECT_LT(rcm, natural);
  // Mutation killer (M4 review): collapsing AMD's ADD96 degree bound to |A_i|
  // made AMD WORSE than RCM here while every other test stayed green.
  EXPECT_LE(amd, rcm);
}

TEST(Ordering, HandlesDisconnectedGraphs) {
  Edges e;  // two 10-chains, no bridge
  for (int i = 1; i < 10; ++i) e.emplace_back(i - 1, i);
  for (int i = 11; i < 20; ++i) e.emplace_back(i - 1, i);
  const BlockPattern p(std::vector<int>(20, 3), e);
  expectPermutation(rcmOrdering(p), 20);
  expectPermutation(amdOrdering(p), 20);
}

}  // namespace
}  // namespace sparsam::linear
