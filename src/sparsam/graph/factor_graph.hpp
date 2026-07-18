#pragma once

#include <Eigen/Core>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "sparsam/graph/factor.hpp"
#include "sparsam/graph/values.hpp"

// FactorGraph: the factors plus dense normal-equations assembly
// (docs/math/02 §3). Dense (H, b) is the M2/M3 form; M4 swaps the container
// for the block-sparse one, not the math.

namespace sparsam {

class FactorGraph {
 public:
  void add(std::shared_ptr<const Factor> f) { factors_.push_back(std::move(f)); }

  template <typename F, typename... Args>
  void emplace(Args&&... args) {
    factors_.push_back(std::make_shared<const F>(std::forward<Args>(args)...));
  }

  std::size_t size() const { return factors_.size(); }
  const std::vector<std::shared_ptr<const Factor>>& factors() const { return factors_; }

  // χ²(X) = Σₖ ‖r̃ₖ‖²  (doc 02 (2.3)) — raw and kernel-blind by contract
  // (design 07 §2: the unweighted record).
  double chi2(const Values& v) const {
    double sum = 0.0;
    for (const auto& f : factors_) sum += f->chi2(v);
    return sum;
  }

  // The robust objective F = Σ ρ(eₖ) (doc 06 (6.2)) — what the solvers
  // minimize; equals chi2 exactly when no factor carries a kernel.
  double cost(const Values& v) const {
    double sum = 0.0;
    for (const auto& f : factors_) sum += f->cost(v);
    return sum;
  }

  // Both records in ONE residual pass (design 07 §2): cost drives the
  // solvers' decisions, χ² is bookkeeping. The χ² accumulation order matches
  // chi2() exactly, so the two are bitwise-consistent.
  void costAndChi2(const Values& v, double& costOut, double& chi2Out) const {
    costOut = 0.0;
    chi2Out = 0.0;
    for (const auto& f : factors_) {
      const double e2 = f->chi2(v);
      chi2Out += e2;
      const auto& k = f->kernel();
      costOut += k ? k->rho(std::sqrt(e2)) : e2;
    }
  }

  bool hasKernels() const {
    for (const auto& f : factors_) {
      if (f->kernel()) return true;
    }
    return false;
  }

  // H δ = b with H = Σ J̃ᵀJ̃, b = −Σ J̃ᵀr̃ (doc 02 (2.5)–(2.6)); variable
  // ordering and offsets from Values::offsets(). Returns χ² at the
  // linearization point (free: Σ‖r̃‖² over the residuals already computed).
  double linearizeDense(const Values& v, Eigen::MatrixXd& h, Eigen::VectorXd& b) const {
    const auto offsets = v.offsets();
    const int dim = v.dim();
    h.setZero(dim, dim);
    b.setZero(dim);
    double chi2 = 0.0;
    Eigen::VectorXd r;
    std::vector<Eigen::MatrixXd> jac;
    std::vector<int> keyOffsets;
    for (const auto& f : factors_) {
      f->linearize(v, r, jac);
      chi2 += r.squaredNorm();
      const auto& keys = f->keys();
      keyOffsets.resize(keys.size());
      for (std::size_t i = 0; i < keys.size(); ++i) keyOffsets[i] = offsets.at(keys[i]);
      for (std::size_t i = 0; i < keys.size(); ++i) {
        const int oi = keyOffsets[i];
        const auto di = jac[i].cols();
        b.segment(oi, di).noalias() -= jac[i].transpose() * r;
        for (std::size_t j = 0; j < keys.size(); ++j) {
          h.block(oi, keyOffsets[j], di, jac[j].cols()).noalias() += jac[i].transpose() * jac[j];
        }
      }
    }
    return chi2;
  }

 private:
  std::vector<std::shared_ptr<const Factor>> factors_;
};

}  // namespace sparsam
