#pragma once

#include <Eigen/Core>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/linear/block_cholesky.hpp"
#include "sparsam/linear/block_matrix.hpp"
#include "sparsam/linear/block_pattern.hpp"
#include "sparsam/linear/ordering.hpp"

// The M4 linear backend (docs/math/04): assembles (H, b) block-sparse in an
// ordering-permuted layout and solves via the from-scratch block Cholesky.
// Implements the exact seam DenseBackend defined at M3 — the nonlinear loop
// is untouched. One backend instance serves one problem structure: pattern,
// ordering, symbolics, and storage are built on the first linearize() and
// reused for every λ retry and relinearization (values change, structure
// doesn't).

namespace sparsam::linear {

class SparseBackend {
 public:
  explicit SparseBackend(OrderingChoice ordering = OrderingChoice::Amd) : choice_(ordering) {}

  double linearize(const FactorGraph& graph, const Values& v) {
    if (!built_) build(graph, v);
    h_->setZero();
    bPerm_.setZero();
    double chi2 = 0.0;
    Eigen::VectorXd r;
    std::vector<Eigen::MatrixXd> jac;
    std::vector<int> pidx;
    for (const auto& f : graph.factors()) {
      f->linearize(v, r, jac);
      chi2 += r.squaredNorm();
      const auto& keys = f->keys();
      pidx.resize(keys.size());
      for (std::size_t a = 0; a < keys.size(); ++a) pidx[a] = permIndex_.at(keys[a]);
      for (std::size_t a = 0; a < keys.size(); ++a) {
        const int pa = pidx[a];
        bPerm_.segment(pattern_->offset(pa), pattern_->blockDim(pa)).noalias() -=
            jac[a].transpose() * r;
        for (std::size_t c = 0; c < keys.size(); ++c) {
          const int pc = pidx[c];
          if (pa > pc) {
            const int slot = h_->offIndex(pc, pa);
            if (slot < 0) {  // fail closed: the graph changed after build()
              throw std::logic_error("SparseBackend: factor edge missing from built structure");
            }
            h_->off(pc, slot).noalias() += jac[a].transpose() * jac[c];
          } else if (pa == pc) {
            h_->diag(pa).noalias() += jac[a].transpose() * jac[c];
          }  // pa < pc: mirrored by the (c, a) visit — H is symmetric
        }
      }
    }
    // Seam contract: b() is in the NATURAL (Values offsets) layout — LM's
    // gain-ratio denominator dots it against the natural-order δ. Serving the
    // permuted vector here silently corrupted ρ (M4 backend-equivalence test
    // caught the accept/reject flips; GN was blind — it only takes ‖b‖∞).
    for (int j = 0; j < pattern_->numBlocks(); ++j) {
      bNat_.segment(naturalOffset_[static_cast<std::size_t>(order_[static_cast<std::size_t>(j)])],
                    pattern_->blockDim(j)) =
          bPerm_.segment(pattern_->offset(j), pattern_->blockDim(j));
    }
    return chi2;
  }

  const Eigen::VectorXd& b() const { return bNat_; }
  int dim() const { return built_ ? pattern_->dim() : 0; }

  // Symbolic counts of the (permuted) factor — the fill table's data source.
  // Only meaningful after the first linearize().
  const SymbolicFactor& symbolic() const {
    if (!built_) throw std::logic_error("SparseBackend::symbolic before linearize");
    return chol_->symbolic();
  }

  double maxDiagonal() const {
    if (!built_) return 0.0;  // match DenseBackend's pre-linearize semantics
    double m = 0.0;
    for (int j = 0; j < pattern_->numBlocks(); ++j) {
      m = std::max(m, h_->diag(j).diagonal().maxCoeff());
    }
    return m;
  }

  bool solveDamped(double lambda, Eigen::VectorXd& delta) {
    if (!chol_->factor(*h_, lambda)) return false;
    y_ = bPerm_;
    chol_->solveInPlace(y_);
    // Un-permute: block at permuted slot j is the variable originally at
    // natural slot order_[j].
    delta.resize(pattern_->dim());
    for (int j = 0; j < pattern_->numBlocks(); ++j) {
      delta.segment(naturalOffset_[static_cast<std::size_t>(order_[static_cast<std::size_t>(j)])],
                    pattern_->blockDim(j)) = y_.segment(pattern_->offset(j), pattern_->blockDim(j));
    }
    return true;
  }

 private:
  void build(const FactorGraph& graph, const Values& v) {
    // Natural block indexing = ascending-Key order (the Values::offsets()
    // contract shared with DenseBackend).
    std::unordered_map<Key, int> naturalIndex;
    std::vector<int> dims;
    naturalOffset_.clear();
    int at = 0;
    int idx = 0;
    for (const auto& [key, var] : v.map()) {
      naturalIndex.emplace(key, idx++);
      dims.push_back(variableDof(var));
      naturalOffset_.push_back(at);
      at += dims.back();
    }
    std::vector<std::pair<int, int>> edges;
    for (const auto& f : graph.factors()) {
      const auto& keys = f->keys();
      for (std::size_t a = 0; a < keys.size(); ++a) {
        for (std::size_t c = a + 1; c < keys.size(); ++c) {
          edges.emplace_back(naturalIndex.at(keys[a]), naturalIndex.at(keys[c]));
        }
      }
    }
    const BlockPattern natural(dims, edges);
    order_ = orderingFor(choice_, natural);
    pattern_ = std::make_unique<BlockPattern>(permutePattern(natural, order_));
    h_ = std::make_unique<BlockMatrix>(*pattern_);
    chol_ = std::make_unique<BlockCholesky>(*pattern_);
    std::vector<int> newIndex(order_.size());
    for (std::size_t k = 0; k < order_.size(); ++k) {
      newIndex[static_cast<std::size_t>(order_[k])] = static_cast<int>(k);
    }
    for (const auto& [key, ni] : naturalIndex) {
      permIndex_.emplace(key, newIndex[static_cast<std::size_t>(ni)]);
    }
    bPerm_.setZero(pattern_->dim());
    bNat_.setZero(pattern_->dim());
    built_ = true;
  }

  OrderingChoice choice_;
  bool built_ = false;
  std::vector<int> order_;          // order_[k] = natural block eliminated k-th
  std::vector<int> naturalOffset_;  // scalar offsets in natural (Values) layout
  std::unordered_map<Key, int> permIndex_;
  std::unique_ptr<BlockPattern> pattern_;  // permuted
  std::unique_ptr<BlockMatrix> h_;
  std::unique_ptr<BlockCholesky> chol_;
  Eigen::VectorXd bPerm_, bNat_, y_;
};

}  // namespace sparsam::linear
