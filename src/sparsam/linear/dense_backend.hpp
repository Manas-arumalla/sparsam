#pragma once

#include <Eigen/Core>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/linear/dense_cholesky.hpp"

// The linear-system seam between the nonlinear loop and the linear algebra
// (docs/math/03 §4): owns (H, b) for the current linearization and solves the
// (optionally damped) normal equations. M4 replaces this type with the
// block-sparse backend; GN/LM never touch the matrix representation directly.

namespace sparsam::linear {

class DenseBackend {
 public:
  // Assemble (H, b) at v; returns χ² at the linearization point.
  double linearize(const FactorGraph& graph, const Values& v) {
    return graph.linearizeDense(v, h_, b_);
  }

  const Eigen::VectorXd& b() const { return b_; }
  int dim() const { return static_cast<int>(b_.size()); }
  double maxDiagonal() const { return dim() == 0 ? 0.0 : h_.diagonal().maxCoeff(); }

  // Solve (H + λI)δ = b. λ = 0 is the pure GN step. One workspace copy per
  // call (the factorization is destructive); H itself stays valid so LM can
  // retry with a different λ without re-linearizing.
  bool solveDamped(double lambda, Eigen::VectorXd& delta) {
    work_ = h_;
    if (lambda > 0.0) work_.diagonal().array() += lambda;
    if (!choleskyInPlace(work_)) return false;
    delta = b_;
    solveLowerInPlace(work_, delta);
    solveLowerTransposeInPlace(work_, delta);
    return true;
  }

 private:
  Eigen::MatrixXd h_, work_;
  Eigen::VectorXd b_;
};

}  // namespace sparsam::linear
