#pragma once

#include <Eigen/Core>
#include <cmath>

// Hand-written dense Cholesky (ADR-5: every factorization in this repo is
// ours — Eigen decompositions are banned from core). Left-looking, no
// pivoting, SPD input. O(n³/3); used for the M2 noise models and the M3 dense
// normal-equations solve. The M4 block-sparse Cholesky supersedes it at scale.

namespace sparsam::linear {

// A = L·Lᵀ in place: on success the lower triangle of `a` holds L and the
// strict upper triangle is zeroed. Returns false on a non-positive pivot
// (input not positive definite to working precision).
inline bool choleskyInPlace(Eigen::MatrixXd& a) {
  const Eigen::Index n = a.rows();
  for (Eigen::Index j = 0; j < n; ++j) {
    double d = a(j, j);
    for (Eigen::Index k = 0; k < j; ++k) d -= a(j, k) * a(j, k);
    if (!(d > 0.0) || !std::isfinite(d)) return false;
    const double ljj = std::sqrt(d);
    a(j, j) = ljj;
    for (Eigen::Index i = j + 1; i < n; ++i) {
      double s = a(i, j);
      for (Eigen::Index k = 0; k < j; ++k) s -= a(i, k) * a(j, k);
      a(i, j) = s / ljj;
    }
  }
  a.triangularView<Eigen::StrictlyUpper>().setZero();
  return true;
}

// L y = b (forward substitution), in place.
inline void solveLowerInPlace(const Eigen::MatrixXd& l, Eigen::Ref<Eigen::VectorXd> b) {
  const Eigen::Index n = l.rows();
  for (Eigen::Index i = 0; i < n; ++i) {
    double s = b(i);
    for (Eigen::Index k = 0; k < i; ++k) s -= l(i, k) * b(k);
    b(i) = s / l(i, i);
  }
}

// Lᵀ x = y (back substitution), in place.
inline void solveLowerTransposeInPlace(const Eigen::MatrixXd& l, Eigen::Ref<Eigen::VectorXd> y) {
  const Eigen::Index n = l.rows();
  for (Eigen::Index i = n - 1; i >= 0; --i) {
    double s = y(i);
    for (Eigen::Index k = i + 1; k < n; ++k) s -= l(k, i) * y(k);
    y(i) = s / l(i, i);
  }
}

// Solve A x = b for SPD A via A = LLᵀ. Returns false if A is not SPD.
// `a` is consumed (factored in place); `x` carries b in and x out.
inline bool choleskySolve(Eigen::MatrixXd a, Eigen::VectorXd& x) {
  if (!choleskyInPlace(a)) return false;
  solveLowerInPlace(a, x);
  solveLowerTransposeInPlace(a, x);
  return true;
}

// L Y = B (forward substitution), in place, multiple right-hand sides.
inline void solveLowerMatrixInPlace(const Eigen::MatrixXd& l, Eigen::MatrixXd& b) {
  const Eigen::Index n = l.rows();
  for (Eigen::Index c = 0; c < b.cols(); ++c) {
    for (Eigen::Index i = 0; i < n; ++i) {
      double s = b(i, c);
      for (Eigen::Index k = 0; k < i; ++k) s -= l(i, k) * b(k, c);
      b(i, c) = s / l(i, i);
    }
  }
}

// W = L⁻¹ for lower-triangular L (forward substitution per column). Used by
// GaussianNoise::Covariance: Σ = LLᵀ ⇒ sqrt-information W = L⁻¹.
inline Eigen::MatrixXd lowerInverse(const Eigen::MatrixXd& l) {
  const Eigen::Index n = l.rows();
  Eigen::MatrixXd w = Eigen::MatrixXd::Zero(n, n);
  for (Eigen::Index c = 0; c < n; ++c) {
    w(c, c) = 1.0 / l(c, c);
    for (Eigen::Index i = c + 1; i < n; ++i) {
      double s = 0.0;
      for (Eigen::Index k = c; k < i; ++k) s -= l(i, k) * w(k, c);
      w(i, c) = s / l(i, i);
    }
  }
  return w;
}

}  // namespace sparsam::linear
