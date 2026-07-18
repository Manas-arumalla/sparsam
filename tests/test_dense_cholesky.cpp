#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/LU>  // test-only reference (core bans it; tests may oracle)
#include <random>

#include "lie_test_utils.hpp"
#include "sparsam/linear/dense_cholesky.hpp"

// Contract: docs/math/02 §7 item 3 — our factorization vs an Eigen reference
// (the reference lives in tests only; ADR-5 bans it from core).

namespace sparsam::linear {
namespace {

Eigen::MatrixXd randomSpd(std::mt19937_64& rng, int n) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Eigen::MatrixXd m(n, n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) m(i, j) = u(rng);
  }
  return m * m.transpose() + n * Eigen::MatrixXd::Identity(n, n);
}

TEST(DenseCholesky, FactorizationReconstructs) {
  std::mt19937_64 rng(202);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 60);
    const Eigen::MatrixXd a = randomSpd(rng, n);
    Eigen::MatrixXd l = a;
    ASSERT_TRUE(choleskyInPlace(l));
    // 1e-10 RELATIVE (doc 02 §7 item 3): scale by the matrix magnitude.
    EXPECT_MATRIX_NEAR(l * l.transpose(), a, 1e-10 * a.cwiseAbs().maxCoeff());
    EXPECT_TRUE(l.triangularView<Eigen::StrictlyUpper>().toDenseMatrix().isZero(0.0));
  }
}

TEST(DenseCholesky, SolveMatchesEigenReference) {
  std::mt19937_64 rng(203);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 60);
    const Eigen::MatrixXd a = randomSpd(rng, n);
    Eigen::VectorXd b(n);
    for (int i = 0; i < n; ++i) b(i) = std::uniform_real_distribution<double>(-2, 2)(rng);
    Eigen::VectorXd x = b;
    ASSERT_TRUE(choleskySolve(a, x));
    const Eigen::VectorXd ref = a.fullPivLu().solve(b);
    // 1e-10 RELATIVE (doc 02 §7 item 3): scale by solution / rhs magnitudes.
    EXPECT_MATRIX_NEAR(x, ref, 1e-10 * std::max(1.0, ref.cwiseAbs().maxCoeff()));
    EXPECT_MATRIX_NEAR((a * x).eval(), b, 1e-10 * std::max(1.0, b.cwiseAbs().maxCoeff()));
  }
}

TEST(DenseCholesky, RejectsIndefinite) {
  Eigen::MatrixXd a(2, 2);
  a << 1.0, 2.0, 2.0, 1.0;  // eigenvalues 3, −1
  Eigen::MatrixXd l = a;
  EXPECT_FALSE(choleskyInPlace(l));
  Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(3, 3);
  EXPECT_FALSE(choleskyInPlace(zero));
}

TEST(DenseCholesky, LowerInverse) {
  std::mt19937_64 rng(204);
  for (int trial = 0; trial < 100; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 20);
    Eigen::MatrixXd l = randomSpd(rng, n);
    ASSERT_TRUE(choleskyInPlace(l));
    const Eigen::MatrixXd w = lowerInverse(l);
    EXPECT_MATRIX_NEAR(w * l, Eigen::MatrixXd::Identity(n, n), 1e-10);
  }
}

}  // namespace
}  // namespace sparsam::linear
