#pragma once

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <vector>

#include "lie_test_utils.hpp"
#include "numeric_diff.hpp"
#include "sparsam/graph/factor.hpp"
#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"

// The factor Jacobian gate (docs/math/02 §6): every factor type must have its
// analytic per-key Jacobians checked against central differences of the
// whitened residual at randomized linearization points, mandatory (the dependency policy).

namespace sparsam::testing {

// Shared noise sampler: alternates diagonal Sigmas and CORRELATED Covariance
// models so the gate exercises whitenJacobian with non-diagonal W — under
// diagonal W a transposed/asymmetric whitening bug is bit-invisible
// (M2 review).
inline SharedNoise randomNoise(std::mt19937_64& rng, int dim) {
  std::uniform_real_distribution<double> u(0.1, 2.0);
  if (rng() % 2 == 0) {
    Eigen::VectorXd sigmas(dim);
    for (int i = 0; i < dim; ++i) sigmas(i) = u(rng);
    return GaussianNoise::Sigmas(sigmas);
  }
  Eigen::MatrixXd m(dim, dim);
  std::uniform_real_distribution<double> e(-1.0, 1.0);
  for (int i = 0; i < dim * dim; ++i) m(i / dim, i % dim) = e(rng);
  return GaussianNoise::Covariance(m * m.transpose() + 0.1 * Eigen::MatrixXd::Identity(dim, dim));
}

// Numeric Jacobian of the whitened residual w.r.t. right perturbation of one
// variable, holding all others fixed.
inline Eigen::MatrixXd numericFactorJacobian(const Factor& f, const Values& v, Key key,
                                             double h = kNumericDiffStep) {
  const auto offsets = v.offsets();
  const int offset = offsets.at(key);
  const int dof = v.dof(key);
  const int dim = v.dim();
  Eigen::MatrixXd jac(f.dim(), dof);
  for (int c = 0; c < dof; ++c) {
    Eigen::VectorXd delta = Eigen::VectorXd::Zero(dim);
    delta(offset + c) = h;
    const Eigen::VectorXd plus = f.whitenedResidual(v.retract(delta));
    delta(offset + c) = -h;
    const Eigen::VectorXd minus = f.whitenedResidual(v.retract(delta));
    jac.col(c) = (plus - minus) / (2.0 * h);
  }
  return jac;
}

// Gate a factor at one linearization point: analytic vs numeric, per key.
inline void expectFactorGate(const Factor& f, const Values& v, double tol = kTolNumeric) {
  Eigen::VectorXd r;
  std::vector<Eigen::MatrixXd> jac;
  f.linearize(v, r, jac);
  EXPECT_MATRIX_NEAR(r, f.whitenedResidual(v), 1e-14);
  for (std::size_t i = 0; i < f.keys().size(); ++i) {
    EXPECT_MATRIX_NEAR(jac[i], numericFactorJacobian(f, v, f.keys()[i]), tol);
  }
}

// Graph-level sign/assembly anchor (doc 02 §6): b must equal −∇(½χ²).
inline void expectGradientConsistency(const FactorGraph& g, const Values& v,
                                      double tol = kTolNumeric) {
  Eigen::MatrixXd h;
  Eigen::VectorXd b;
  g.linearizeDense(v, h, b);
  const int dim = v.dim();
  Eigen::VectorXd numeric(dim);
  for (int c = 0; c < dim; ++c) {
    Eigen::VectorXd delta = Eigen::VectorXd::Zero(dim);
    delta(c) = kNumericDiffStep;
    const double plus = 0.5 * g.chi2(v.retract(delta));
    delta(c) = -kNumericDiffStep;
    const double minus = 0.5 * g.chi2(v.retract(delta));
    numeric(c) = (plus - minus) / (2.0 * kNumericDiffStep);
  }
  EXPECT_MATRIX_NEAR(b, (-numeric).eval(), tol);
}

}  // namespace sparsam::testing
