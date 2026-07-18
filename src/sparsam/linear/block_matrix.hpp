#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <vector>

#include "sparsam/linear/block_pattern.hpp"

// Values container for a symmetric block-sparse matrix on a fixed
// BlockPattern (docs/math/04 §4): lower-triangular block storage, allocated
// once, overwritten every relinearization. Per-block Eigen matrices — the
// contiguous-buffer layout is a journaled optimization for when profiling
// demands it.

namespace sparsam::linear {

class BlockMatrix {
 public:
  explicit BlockMatrix(BlockPattern&&) = delete;  // pattern must outlive (M4 review)
  explicit BlockMatrix(const BlockPattern& p) : p_(&p) {
    const int n = p.numBlocks();
    diag_.reserve(static_cast<std::size_t>(n));
    off_.resize(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) {
      diag_.emplace_back(Eigen::MatrixXd::Zero(p.blockDim(j), p.blockDim(j)));
      const auto& rows = p.lowerRows(j);
      off_[static_cast<std::size_t>(j)].reserve(rows.size());
      for (int i : rows) {
        off_[static_cast<std::size_t>(j)].emplace_back(
            Eigen::MatrixXd::Zero(p.blockDim(i), p.blockDim(j)));
      }
    }
  }

  const BlockPattern& pattern() const { return *p_; }

  void setZero() {
    for (auto& d : diag_) d.setZero();
    for (auto& col : off_) {
      for (auto& blk : col) blk.setZero();
    }
  }

  Eigen::MatrixXd& diag(int i) { return diag_[static_cast<std::size_t>(i)]; }
  const Eigen::MatrixXd& diag(int i) const { return diag_[static_cast<std::size_t>(i)]; }

  Eigen::MatrixXd& off(int j, int idx) {
    return off_[static_cast<std::size_t>(j)][static_cast<std::size_t>(idx)];
  }
  const Eigen::MatrixXd& off(int j, int idx) const {
    return off_[static_cast<std::size_t>(j)][static_cast<std::size_t>(idx)];
  }

  // Index of block row i within column j's stored rows, or -1 if absent.
  int offIndex(int j, int i) const {
    const auto& rows = p_->lowerRows(j);
    const auto it = std::lower_bound(rows.begin(), rows.end(), i);
    return (it != rows.end() && *it == i) ? static_cast<int>(it - rows.begin()) : -1;
  }

 private:
  const BlockPattern* p_;
  std::vector<Eigen::MatrixXd> diag_;
  std::vector<std::vector<Eigen::MatrixXd>> off_;
};

}  // namespace sparsam::linear
