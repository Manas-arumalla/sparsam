#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <numbers>
#include <random>

#include "lie_test_utils.hpp"
#include "numeric_diff.hpp"
#include "sparsam/lie/detail.hpp"
#include "sparsam/lie/se3.hpp"

// Test contract: docs/math/01-lie-groups.md §8, SE(3) column. Q (5.6) is
// anchored two independent ways: the ad-series test and central differences.

namespace sparsam {
namespace {

using testing::jlFromAdSeries;
using testing::kAlgebraicSamples;
using testing::kNumericSamples;
using testing::kRegimeSamples;
using testing::kTolAlgebraic;
using testing::kTolExact;
using testing::kTolNearPi;
using testing::kTolNumeric;
using testing::kTolSeam;
using testing::kTolSeries;
using testing::numericGroupJacobian;
using testing::numericGroupToVectorJacobian;
using testing::numericJacobian;
using testing::randomRotationVector;
using testing::randomSe3Tangent;
using testing::randomUnitVector;
using Tangent = SE3::Tangent;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
constexpr double kPi = std::numbers::pi;

// ad_ξ for se(3), doc (5.4): [[φ×, ρ×],[0, φ×]]
Matrix6d adMatrix(const Tangent& xi) {
  Matrix6d ad = Matrix6d::Zero();
  const Eigen::Matrix3d wx = detail::skew(xi.tail<3>());
  ad.topLeftCorner<3, 3>() = wx;
  ad.topRightCorner<3, 3>() = detail::skew(xi.head<3>());
  ad.bottomRightCorner<3, 3>() = wx;
  return ad;
}

TEST(SE3, ExpLogRoundtrip) {
  std::mt19937_64 rng(92);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe3Tangent(rng, 1e-6, kPi - 0.01);
    EXPECT_MATRIX_NEAR(SE3::exp(xi).log(), xi, 1e-11);  // JlInv·t conditioning
  }
  for (int i = 0; i < kRegimeSamples; ++i) {  // near-zero rotations
    const Tangent xi = randomSe3Tangent(rng, 1e-12, 1e-1);
    EXPECT_MATRIX_NEAR(SE3::exp(xi).log(), xi, kTolExact);
  }
  for (int i = 0; i < kRegimeSamples; ++i) {  // near-π rotations
    const Tangent xi = randomSe3Tangent(rng, kPi - 1e-3, kPi - 1e-9);
    EXPECT_MATRIX_NEAR(SE3::exp(xi).log(), xi, kTolNearPi);
  }
}

TEST(SE3, LogExpRoundtripIncludingPi) {
  std::mt19937_64 rng(93);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SE3 t = SE3::exp(randomSe3Tangent(rng, 0, kPi - 0.01));
    EXPECT_MATRIX_NEAR(SE3::exp(t.log()).matrix(), t.matrix(), 1e-11);
  }
  // exactly-π rotations (axis-sign ambiguity → round-trip only)
  for (int i = 0; i < kRegimeSamples; ++i) {
    const Eigen::Vector3d u = randomUnitVector(rng);
    const SE3 t(SO3(Eigen::Quaterniond(0.0, u.x(), u.y(), u.z())), testing::randomVector<3>(rng));
    EXPECT_MATRIX_NEAR(SE3::exp(t.log()).matrix(), t.matrix(), kTolNearPi);
  }
}

TEST(SE3, AdjointIdentity) {  // exp(Ad_T ξ) = T exp(ξ) T⁻¹ with (5.3)
  std::mt19937_64 rng(94);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SE3 t = SE3::exp(randomSe3Tangent(rng, 0, 3));
    const Tangent xi = randomSe3Tangent(rng, 0, 2);
    const SE3 lhs = SE3::exp(t.Adjoint() * xi);
    const SE3 rhs = t * SE3::exp(xi) * t.inverse();
    EXPECT_MATRIX_NEAR(lhs.matrix(), rhs.matrix(), 1e-9);  // Ad·ξ amplification
  }
}

TEST(SE3, JlMatchesAdSeries) {  // independent anchor for Jl INCLUDING the Q block
  std::mt19937_64 rng(95);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe3Tangent(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SE3::Jl(xi), jlFromAdSeries<6>(adMatrix(xi)), kTolSeries);
    EXPECT_MATRIX_NEAR(SE3::Jr(xi), jlFromAdSeries<6>(adMatrix(Tangent(-xi))), kTolSeries);
  }
  // near-π: the regime no other Q check covers
  for (int i = 0; i < kRegimeSamples; ++i) {
    const Tangent xi = randomSe3Tangent(rng, 3.0, kPi - 1e-4);
    EXPECT_MATRIX_NEAR(SE3::Jl(xi), jlFromAdSeries<6>(adMatrix(xi)), kTolSeries);
  }
}

TEST(SE3, JlEqualsAdjointTimesJr) {  // contract item 5 — deep consistency check of Q
  std::mt19937_64 rng(96);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe3Tangent(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SE3::Jl(xi), SE3::exp(xi).Adjoint() * SE3::Jr(xi), 1e-9);
  }
}

TEST(SE3, JacobianInverses) {  // contract item 6. NOTE: structurally Q-blind —
  // the block-triangular inverse cancels ANY Q; Q itself is anchored by
  // JlMatchesAdSeries and JrMatchesNumeric above.
  std::mt19937_64 rng(97);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe3Tangent(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SE3::Jl(xi) * SE3::JlInv(xi), Matrix6d::Identity(), 1e-9);
    EXPECT_MATRIX_NEAR(SE3::Jr(xi) * SE3::JrInv(xi), Matrix6d::Identity(), 1e-9);
  }
}

TEST(SE3, JrMatchesNumeric) {  // contract item 7 — main, small-θ, near-π regimes
  std::mt19937_64 rng(98);
  for (int i = 0; i < kNumericSamples; ++i) {
    const Tangent xi = randomSe3Tangent(rng, 1e-3, 3.0);
    const auto f = [&xi](const Tangent& d) { return SE3::exp(xi).local(SE3::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SE3::Jr(xi), kTolNumeric);
  }
  for (int i = 0; i < 200; ++i) {  // m4/m5 series branches inside Q
    const Tangent xi = randomSe3Tangent(rng, 1e-6, 9e-3);
    const auto f = [&xi](const Tangent& d) { return SE3::exp(xi).local(SE3::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SE3::Jr(xi), kTolNumeric);
  }
  for (int i = 0; i < 200; ++i) {  // the (3, π) band
    const Tangent xi = randomSe3Tangent(rng, 3.0, kPi - 1e-4);
    const auto f = [&xi](const Tangent& d) { return SE3::exp(xi).local(SE3::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SE3::Jr(xi), kTolNumeric);
  }
}

TEST(SE3, OperationJacobiansMatchNumeric) {  // contract item 8, §1.1 rules
  std::mt19937_64 rng(99);
  for (int i = 0; i < kNumericSamples; ++i) {
    const SE3 a = SE3::exp(randomSe3Tangent(rng, 1e-3, 3.0));
    const SE3 b = SE3::exp(randomSe3Tangent(rng, 1e-3, 3.0));
    const Eigen::Vector3d p = testing::randomVector<3>(rng);

    const auto composeA = [&b](const SE3& x) { return x * b; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeA, a), b.inverse().Adjoint(), kTolNumeric);
    const auto composeB = [&a](const SE3& x) { return a * x; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeB, b), Matrix6d::Identity(), kTolNumeric);

    const auto inv = [](const SE3& x) { return x.inverse(); };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(inv, a), -a.Adjoint(), kTolNumeric);

    const auto logf = [](const SE3& x) { return x.log(); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(logf, a), SE3::JrInv(a.log()), kTolNumeric);

    // local: D_X local(X,Y) = −Jl⁻¹(local(X,Y))
    const auto localf = [&b](const SE3& x) { return x.local(b); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(localf, a), -SE3::JlInv(a.local(b)),
                       kTolNumeric);

    // action: D_T = [R, −R[p]×] (§1.1)
    const auto act = [&p](const SE3& x) { return x * p; };
    Eigen::Matrix<double, 3, 6> expected;
    expected.leftCols<3>() = a.rotation().matrix();
    expected.rightCols<3>() = -a.rotation().matrix() * detail::skew(p);
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(act, a), expected, kTolNumeric);
  }
}

TEST(SE3, BranchSeamContinuity) {  // contract item 9
  std::mt19937_64 rng(100);
  for (int i = 0; i < 100; ++i) {
    Tangent lo = randomSe3Tangent(rng, 1.0, 1.0);
    lo.tail<3>() = randomUnitVector(rng);
    Tangent hi = lo;
    // Jl/JlInv coefficients evaluate at θ: seam at kBranchThreshold.
    const double eps = detail::kBranchThreshold;
    lo.tail<3>() *= eps * (1.0 - 1e-9);
    hi.tail<3>() = lo.tail<3>().normalized() * eps * (1.0 + 1e-9);
    EXPECT_MATRIX_NEAR(SE3::Jl(lo), SE3::Jl(hi), kTolSeam);
    EXPECT_MATRIX_NEAR(SE3::JlInv(lo), SE3::JlInv(hi), kTolSeam);
    // The rotation inside exp evaluates sinc at θ/2: seam at 2·threshold.
    Tangent lo2 = lo;
    Tangent hi2 = hi;
    lo2.tail<3>() = lo.tail<3>().normalized() * 2.0 * eps * (1.0 - 1e-9);
    hi2.tail<3>() = lo.tail<3>().normalized() * 2.0 * eps * (1.0 + 1e-9);
    EXPECT_MATRIX_NEAR(SE3::exp(lo2).matrix(), SE3::exp(hi2).matrix(), kTolSeam);
  }
}

TEST(SE3, RetractLocalConsistency) {  // contract item 10
  std::mt19937_64 rng(101);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SE3 x = SE3::exp(randomSe3Tangent(rng, 0, 3));
    const Tangent d = 0.4 * randomSe3Tangent(rng, 0, 1);
    EXPECT_MATRIX_NEAR(x.local(x.retract(d)), d, 1e-11);
    const SE3 y = SE3::exp(randomSe3Tangent(rng, 0, 3));
    EXPECT_MATRIX_NEAR(x.retract(x.local(y)).matrix(), y.matrix(), 1e-11);
  }
}

}  // namespace
}  // namespace sparsam
