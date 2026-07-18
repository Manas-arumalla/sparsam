#pragma once

#include <Eigen/Core>
#include <utility>
#include <vector>

#include "sparsam/linear/block_matrix.hpp"
#include "sparsam/linear/block_pattern.hpp"
#include "sparsam/linear/dense_cholesky.hpp"
#include "sparsam/linear/symbolic.hpp"

// Numeric block Cholesky on a fixed (already permuted) pattern
// (docs/math/04 §4): left-looking column algorithm over the symbolic
// structure, dense M2 kernels inside blocks. Symbolic analysis, row lists,
// and ALL storage (including the per-column workspace) are allocated once at
// construction; factor() re-runs numerics with zero allocations — λ is folded
// into the accumulation, so LM retries re-read H but never copy the matrix.

namespace sparsam::linear {

class BlockCholesky {
 public:
  explicit BlockCholesky(const BlockPattern& p) : p_(&p), sym_(symbolicCholesky(p)) {
    work_.resize(static_cast<std::size_t>(p.numBlocks()));
    const int n = p.numBlocks();
    ldiag_.reserve(static_cast<std::size_t>(n));
    loff_.resize(static_cast<std::size_t>(n));
    rowList_.resize(static_cast<std::size_t>(n));
    scatter_.assign(static_cast<std::size_t>(n), -1);
    for (int j = 0; j < n; ++j) {
      ldiag_.emplace_back(Eigen::MatrixXd::Zero(p.blockDim(j), p.blockDim(j)));
      const auto& rows = sym_.lowerRows[static_cast<std::size_t>(j)];
      loff_[static_cast<std::size_t>(j)].reserve(rows.size());
      for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        const int i = rows[idx];
        loff_[static_cast<std::size_t>(j)].emplace_back(
            Eigen::MatrixXd::Zero(p.blockDim(i), p.blockDim(j)));
        work_[static_cast<std::size_t>(j)].emplace_back(
            Eigen::MatrixXd::Zero(p.blockDim(i), p.blockDim(j)));
        rowList_[static_cast<std::size_t>(i)].push_back({j, static_cast<int>(idx)});
      }
      wdiag_.emplace_back(Eigen::MatrixXd::Zero(p.blockDim(j), p.blockDim(j)));
    }
  }

  // The pattern must outlive this object; binding a temporary is a dangling
  // pointer (M4 review) — make it a compile error.
  explicit BlockCholesky(BlockPattern&&) = delete;

  const SymbolicFactor& symbolic() const { return sym_; }

  // Read access to the factor blocks (tests reconstruct L·Lᵀ; M9's marginal
  // covariance recovery reads L directly — seam reserved by the M4 review).
  const Eigen::MatrixXd& diagBlock(int j) const { return ldiag_[static_cast<std::size_t>(j)]; }
  const Eigen::MatrixXd& offBlock(int j, int idx) const {
    return loff_[static_cast<std::size_t>(j)][static_cast<std::size_t>(idx)];
  }

  // Factor PᵀHP + λI = L Lᵀ. h must share pattern(). False on a non-SPD
  // diagonal block (fails closed, like the dense path).
  bool factor(const BlockMatrix& h, double lambda) {
    assert(&h.pattern() == p_ && "BlockCholesky: h built on a different pattern");
    const int n = p_->numBlocks();
    for (int j = 0; j < n; ++j) {
      const auto& rows = sym_.lowerRows[static_cast<std::size_t>(j)];
      auto& work = work_[static_cast<std::size_t>(j)];
      // Scatter: position of block row i within column j.
      for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        scatter_[static_cast<std::size_t>(rows[idx])] = static_cast<int>(idx);
      }
      Eigen::MatrixXd& wdiag = wdiag_[static_cast<std::size_t>(j)];
      wdiag = h.diag(j);
      wdiag.diagonal().array() += lambda;
      for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        const int i = rows[idx];
        const int hIdx = h.offIndex(j, i);
        if (hIdx >= 0) {
          work[idx] = h.off(j, hIdx);
        } else {
          work[idx].setZero();  // fill position: no H contribution
        }
      }
      // Left-looking updates from every column k with L_jk ≠ 0 (row list of j).
      for (const auto& [k, idxJ] : rowList_[static_cast<std::size_t>(j)]) {
        const Eigen::MatrixXd& ljk =
            loff_[static_cast<std::size_t>(k)][static_cast<std::size_t>(idxJ)];
        wdiag.noalias() -= ljk * ljk.transpose();
        const auto& colK = sym_.lowerRows[static_cast<std::size_t>(k)];
        for (std::size_t idx2 = static_cast<std::size_t>(idxJ) + 1; idx2 < colK.size(); ++idx2) {
          // Fill rule guarantees colK[idx2] ∈ rows (doc 04 §1), so scatter hits.
          work[static_cast<std::size_t>(scatter_[static_cast<std::size_t>(colK[idx2])])]
              .noalias() -= loff_[static_cast<std::size_t>(k)][idx2] * ljk.transpose();
        }
      }
      // Diagonal factor + per-block triangular solves: L_ij = W · L_jj⁻ᵀ.
      ldiag_[static_cast<std::size_t>(j)] = wdiag;
      if (!choleskyInPlace(ldiag_[static_cast<std::size_t>(j)])) return false;
      for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        t_ = work[idx].transpose();  // solve L_jj Xᵀ = Wᵀ (t_ reused workspace)
        solveLowerMatrixInPlace(ldiag_[static_cast<std::size_t>(j)], t_);
        loff_[static_cast<std::size_t>(j)][idx] = t_.transpose();
      }
    }
    return true;
  }

  // Solve L Lᵀ x = b in place; x laid out per pattern() scalar offsets.
  void solveInPlace(Eigen::VectorXd& x) const {
    const int n = p_->numBlocks();
    // Forward: y_j = L_jj⁻¹ (b_j − Σ_{k<j} L_jk y_k), updates via row lists.
    // Segments pass through Ref<> — no temporaries (M4 review).
    for (int j = 0; j < n; ++j) {
      auto seg = x.segment(p_->offset(j), p_->blockDim(j));
      for (const auto& [k, idxJ] : rowList_[static_cast<std::size_t>(j)]) {
        seg.noalias() -= loff_[static_cast<std::size_t>(k)][static_cast<std::size_t>(idxJ)] *
                         x.segment(p_->offset(k), p_->blockDim(k));
      }
      solveLowerInPlace(ldiag_[static_cast<std::size_t>(j)], seg);
    }
    // Backward: x_j = L_jjᵀ⁻¹ (y_j − Σ_{i>j} L_ijᵀ x_i), column-oriented.
    for (int j = n - 1; j >= 0; --j) {
      auto seg = x.segment(p_->offset(j), p_->blockDim(j));
      const auto& rows = sym_.lowerRows[static_cast<std::size_t>(j)];
      for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        seg.noalias() -= loff_[static_cast<std::size_t>(j)][idx].transpose() *
                         x.segment(p_->offset(rows[idx]), p_->blockDim(rows[idx]));
      }
      solveLowerTransposeInPlace(ldiag_[static_cast<std::size_t>(j)], seg);
    }
  }

 private:
  const BlockPattern* p_;
  SymbolicFactor sym_;
  std::vector<Eigen::MatrixXd> ldiag_;
  std::vector<std::vector<Eigen::MatrixXd>> loff_;
  std::vector<std::vector<std::pair<int, int>>> rowList_;  // per row j: (col k, idx of j in col k)
  std::vector<int> scatter_;
  std::vector<std::vector<Eigen::MatrixXd>> work_;  // per-column accumulation workspace
  std::vector<Eigen::MatrixXd> wdiag_;
  Eigen::MatrixXd t_;
};

}  // namespace sparsam::linear
