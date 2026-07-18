#pragma once

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sparsam/graph/key.hpp"
#include "sparsam/graph/noise_model.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/slam/robust_kernel.hpp"

// Factor interface (docs/math/02 §§1–4; robust extension docs/math/06 +
// docs/design/07 §1). Subclasses implement evaluate() — UNwhitened residual
// and per-key UNwhitened Jacobians w.r.t. right perturbations of each
// variable; whitening happens here. An OPTIONAL robust kernel applies AFTER
// whitening: linearize scales the whitened system by √w(‖r̃‖) (the IRLS step,
// doc 06 (6.4)) and cost() returns ρ(‖r̃‖) — the objective the solvers see —
// while chi2() keeps its raw unweighted meaning for the unweighted record
// (design 07 §2: the cost-vs-weighted-χ² trap). Every subclass must register
// with the factor Jacobian gate (doc 02 §6, the dependency policy), including with a
// kernel attached (weights are constants at each linearization point).

namespace sparsam {

class Factor {
 public:
  Factor(std::vector<Key> keys, SharedNoise noise)
      : keys_(std::move(keys)), noise_(std::move(noise)) {
    if (!noise_) throw std::invalid_argument("Factor: null noise model");
  }
  virtual ~Factor() = default;

  const std::vector<Key>& keys() const { return keys_; }
  const GaussianNoise& noise() const { return *noise_; }
  int dim() const { return noise_->dim(); }

  // The ONLY mutable state on Factor, and deliberately `mutable`: the graph
  // stores shared_ptr<const Factor>, and the kernel is harness/GNC-owned
  // configuration outside the factor's logical constness (design 07 §4).
  // Null = exact pre-M7 behavior. Single-threaded by project scope.
  void setKernel(SharedKernel kernel) const { kernel_ = std::move(kernel); }
  const SharedKernel& kernel() const { return kernel_; }

  // Unwhitened residual at `v`; if `jacobians` is non-null, fill one matrix
  // per key (dim() × dof(key)), same order as keys().
  virtual Eigen::VectorXd evaluate(const Values& v,
                                   std::vector<Eigen::MatrixXd>* jacobians) const = 0;

  Eigen::VectorXd whitenedResidual(const Values& v) const {
    Eigen::VectorXd r = evaluate(v, nullptr);
    checkResidual(r);
    return noise_->whiten(r);
  }

  // Raw unweighted χ² contribution — kernel-blind by contract (records).
  double chi2(const Values& v) const { return whitenedResidual(v).squaredNorm(); }

  // The objective contribution the solvers minimize: ρ(e) with a kernel,
  // e² without (doc 06 (6.2)).
  double cost(const Values& v) const {
    const double e2 = chi2(v);
    return kernel_ ? kernel_->rho(std::sqrt(e2)) : e2;
  }

  // Whitened residual + whitened per-key Jacobians (doc 02 (2.4)), then the
  // IRLS √w scaling when a kernel is attached (doc 06 (6.4)). Dimension
  // checks turn a mis-sized evaluate() into a throw instead of silent
  // corruption of the scattered (H, b) under NDEBUG.
  void linearize(const Values& v, Eigen::VectorXd& r, std::vector<Eigen::MatrixXd>& jac) const {
    // no jac.clear(): evaluate()'s resize keeps the buffers for reuse
    Eigen::VectorXd unwhitened = evaluate(v, &jac);
    checkResidual(unwhitened);
    if (jac.size() != keys_.size()) throw std::logic_error("Factor: jacobian count != key count");
    for (std::size_t i = 0; i < jac.size(); ++i) {
      if (jac[i].rows() != dim() || jac[i].cols() != v.dof(keys_[i])) {
        throw std::logic_error(
            "Factor: jacobian dimensions disagree with noise dim / variable dof");
      }
      jac[i] = noise_->whitenJacobian(jac[i]);
    }
    r = noise_->whiten(unwhitened);
    if (kernel_) {
      const double s = std::sqrt(kernel_->weight(r.norm()));
      r *= s;
      for (auto& j : jac) j *= s;
    }
  }

 protected:
  std::vector<Key> keys_;
  SharedNoise noise_;
  mutable SharedKernel kernel_;  // null = plain Gaussian (pre-M7 behavior)

 private:
  void checkResidual(const Eigen::VectorXd& r) const {
    if (r.size() != dim()) {
      throw std::logic_error("Factor: residual size disagrees with noise dimension");
    }
  }
};

}  // namespace sparsam
