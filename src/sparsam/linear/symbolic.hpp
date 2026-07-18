#pragma once

#include <vector>

#include "sparsam/linear/block_pattern.hpp"

// Symbolic Cholesky (docs/math/04 §2): elimination tree via path compression
// and the row-subtree theorem, giving pattern(L) and exact column counts in
// O(|L|). Runs once per problem; the numeric phase (doc §4) reuses it for
// every λ retry and every relinearization — the structure is value-free.

namespace sparsam::linear {

// parent[j] = min{ i > j : L_ij ≠ 0 }, or -1 for roots (doc 04 §2, Davis ch.4).
inline std::vector<int> eliminationTree(const BlockPattern& p) {
  const int n = p.numBlocks();
  std::vector<int> parent(static_cast<std::size_t>(n), -1);
  std::vector<int> ancestor(static_cast<std::size_t>(n), -1);  // path-compressed virtual forest
  for (int i = 0; i < n; ++i) {
    for (int k : p.earlierCols(i)) {
      int j = k;
      while (ancestor[static_cast<std::size_t>(j)] != -1 &&
             ancestor[static_cast<std::size_t>(j)] != i) {
        const int next = ancestor[static_cast<std::size_t>(j)];
        ancestor[static_cast<std::size_t>(j)] = i;  // compress toward the current row
        j = next;
      }
      if (ancestor[static_cast<std::size_t>(j)] == -1) {
        ancestor[static_cast<std::size_t>(j)] = i;
        parent[static_cast<std::size_t>(j)] = i;
      }
    }
  }
  return parent;
}

// pattern(L) with exact counts. lowerRows(j) excludes the diagonal block,
// which is always present in L.
struct SymbolicFactor {
  std::vector<int> parent;                  // elimination tree
  std::vector<std::vector<int>> lowerRows;  // per column j: sorted rows i > j with L_ij ≠ 0
  long long blockCount = 0;                 // Σ (1 + |lowerRows(j)|) — L blocks incl. diagonals
  long long scalarNnz = 0;                  // Σ dᵢ·dⱼ over all L blocks (lower incl. diagonal)
  long long factorFlops = 0;                // exact block-flop count from column counts (doc §5)
};

inline SymbolicFactor symbolicCholesky(const BlockPattern& p) {
  const int n = p.numBlocks();
  SymbolicFactor s;
  s.parent = eliminationTree(p);
  s.lowerRows.assign(static_cast<std::size_t>(n), {});
  std::vector<int> mark(static_cast<std::size_t>(n), -1);
  // Row-subtree theorem (doc 04 §2): row i of L = the etree paths k ⇝ i for
  // every earlier neighbor k of i. Each walk step discovers one L block.
  for (int i = 0; i < n; ++i) {
    mark[static_cast<std::size_t>(i)] = i;
    for (int k : p.earlierCols(i)) {
      for (int j = k; mark[static_cast<std::size_t>(j)] != i;
           j = s.parent[static_cast<std::size_t>(j)]) {
        s.lowerRows[static_cast<std::size_t>(j)].push_back(i);  // appended in ascending i: sorted
        mark[static_cast<std::size_t>(j)] = i;
      }
    }
  }
  for (int j = 0; j < n; ++j) {
    const auto& rows = s.lowerRows[static_cast<std::size_t>(j)];
    const long long dj = p.blockDim(j);
    s.blockCount += 1 + static_cast<long long>(rows.size());
    s.scalarNnz += dj * dj;
    long long colScalars = 0;  // Σ dᵢ over the strict lower column
    for (int i : rows) {
      s.scalarNnz += static_cast<long long>(p.blockDim(i)) * dj;
      colScalars += p.blockDim(i);
    }
    // Exact multiply counts of the ACTUAL left-looking loop (doc 04 §5;
    // corrected at the M4 exit review — the old dj³-per-solve form was only
    // right for uniform block dims): diagonal Cholesky dj³/3 and one dᵢ·dj²
    // triangular solve per off-diagonal block of column j...
    s.factorFlops += dj * dj * dj / 3 + colScalars * dj * dj;
    // ...plus the update products this column RECEIVES, charged at the source
    // below (column k pushes into every later pair of its rows).
  }
  for (int k = 0; k < n; ++k) {
    const auto& rows = s.lowerRows[static_cast<std::size_t>(k)];
    const long long dk = p.blockDim(k);
    for (std::size_t a = 0; a < rows.size(); ++a) {
      const long long dja = p.blockDim(rows[a]);
      s.factorFlops += dja * dja * dk;  // diagonal update L_jk·L_jkᵀ
      for (std::size_t b2 = a + 1; b2 < rows.size(); ++b2) {
        s.factorFlops += static_cast<long long>(p.blockDim(rows[b2])) * dja * dk;
      }
    }
  }
  return s;
}

}  // namespace sparsam::linear
