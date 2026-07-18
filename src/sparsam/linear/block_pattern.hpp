#pragma once

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

// Block sparsity pattern of a symmetric matrix (docs/math/04 §0): n variable
// blocks with heterogeneous dimensions; an undirected edge (i,j) means block
// H_ij ≠ 0. Only the structure lives here — values arrive with the numeric
// phase. Symbolic analysis (etree, fill, ordering) runs on this graph.

namespace sparsam::linear {

class BlockPattern {
 public:
  BlockPattern(std::vector<int> blockDims, const std::vector<std::pair<int, int>>& edges)
      : dims_(std::move(blockDims)), lowerAdj_(dims_.size()), strictUpperByRow_(dims_.size()) {
    const int n = static_cast<int>(dims_.size());
    offsets_.resize(dims_.size() + 1, 0);
    for (int i = 0; i < n; ++i) {
      assert(dims_[static_cast<std::size_t>(i)] > 0);
      offsets_[static_cast<std::size_t>(i) + 1] =
          offsets_[static_cast<std::size_t>(i)] + dims_[static_cast<std::size_t>(i)];
    }
    for (const auto& [a, b] : edges) {
      assert(a >= 0 && a < n && b >= 0 && b < n);
      if (a == b) continue;  // diagonal blocks are always structurally present
      const int lo = std::min(a, b);
      const int hi = std::max(a, b);
      lowerAdj_[static_cast<std::size_t>(lo)].push_back(hi);          // column lo, row hi > lo
      strictUpperByRow_[static_cast<std::size_t>(hi)].push_back(lo);  // row hi, col lo < hi
    }
    for (auto& v : lowerAdj_) dedupSort(v);
    for (auto& v : strictUpperByRow_) dedupSort(v);
  }

  int numBlocks() const { return static_cast<int>(dims_.size()); }
  int dim() const { return offsets_.back(); }  // total scalar dimension
  int blockDim(int i) const { return dims_[static_cast<std::size_t>(i)]; }
  int offset(int i) const { return offsets_[static_cast<std::size_t>(i)]; }

  // Rows i > j with H_ij ≠ 0 (strict lower part of block column j), sorted.
  const std::vector<int>& lowerRows(int j) const { return lowerAdj_[static_cast<std::size_t>(j)]; }
  // Columns k < i with H_ik ≠ 0 (strict lower part of block row i), sorted —
  // the "earlier neighbors" the etree/symbolic algorithms iterate.
  const std::vector<int>& earlierCols(int i) const {
    return strictUpperByRow_[static_cast<std::size_t>(i)];
  }

 private:
  static void dedupSort(std::vector<int>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }

  std::vector<int> dims_;
  std::vector<int> offsets_;
  std::vector<std::vector<int>> lowerAdj_;
  std::vector<std::vector<int>> strictUpperByRow_;
};

}  // namespace sparsam::linear
