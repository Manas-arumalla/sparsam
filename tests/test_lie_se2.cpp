#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

#include "lie_test_utils.hpp"
#include "numeric_diff.hpp"
#include "sparsam/lie/detail.hpp"
#include "sparsam/lie/se2.hpp"

// Test contract: docs/math/01-lie-groups.md §8, SE(2) column.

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
using testing::randomSe2Tangent;
using Tangent = SE2::Tangent;
constexpr double kPi = std::numbers::pi;

// ad_ξ for se(2), doc (3.6): [[θE, −Eρ],[0,0]] with E = [[0,−1],[1,0]]
Eigen::Matrix3d adMatrix(const Tangent& xi) {
  Eigen::Matrix3d ad = Eigen::Matrix3d::Zero();
  ad(0, 1) = -xi(2);
  ad(1, 0) = xi(2);
  ad(0, 2) = xi(1);   // (−Eρ)_x = ρ_y
  ad(1, 2) = -xi(0);  // (−Eρ)_y = −ρ_x
  return ad;
}

TEST(SE2, ExpLogRoundtrip) {
  std::mt19937_64 rng(52);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe2Tangent(rng, -kPi + 1e-6, kPi - 1e-6);
    EXPECT_MATRIX_NEAR(SE2::exp(xi).log(), xi, kTolExact);
  }
  // near-zero batch, straddling the branch threshold
  for (int i = 0; i < kRegimeSamples; ++i) {
    Tangent xi = randomSe2Tangent(rng, -1, 1);
    xi(2) = testing::randomAngle(rng, 1e-12, 1e-1) * (i % 2 == 0 ? 1.0 : -1.0);
    EXPECT_MATRIX_NEAR(SE2::exp(xi).log(), xi, kTolExact);
  }
  // near-π batch: V⁻¹ conditioning as a = sinθ/θ → 0
  for (int i = 0; i < kRegimeSamples; ++i) {
    Tangent xi = randomSe2Tangent(rng, -1, 1);
    xi(2) = testing::randomAngle(rng, kPi - 1e-3, kPi - 1e-9) * (i % 2 == 0 ? 1.0 : -1.0);
    EXPECT_MATRIX_NEAR(SE2::exp(xi).log(), xi, kTolNearPi);
  }
}

TEST(SE2, LogExpRoundtrip) {
  std::mt19937_64 rng(53);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SE2 t = SE2::exp(randomSe2Tangent(rng, -kPi + 1e-6, kPi - 1e-6));
    EXPECT_MATRIX_NEAR(SE2::exp(t.log()).matrix(), t.matrix(), kTolExact);
  }
}

TEST(SE2, AdjointIdentity) {  // exp(Ad_T ξ) = T exp(ξ) T⁻¹, doc (1.1)
  std::mt19937_64 rng(54);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SE2 t = SE2::exp(randomSe2Tangent(rng, -3, 3));
    const Tangent xi = randomSe2Tangent(rng, -2, 2);
    const SE2 lhs = SE2::exp(t.Adjoint() * xi);
    const SE2 rhs = t * SE2::exp(xi) * t.inverse();
    EXPECT_MATRIX_NEAR(lhs.matrix(), rhs.matrix(), kTolAlgebraic);
  }
}

TEST(SE2, JlMatchesAdSeries) {  // contract item 4b: independent series anchor
  std::mt19937_64 rng(55);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe2Tangent(rng, -3, 3);
    EXPECT_MATRIX_NEAR(SE2::Jl(xi), jlFromAdSeries<3>(adMatrix(xi)), kTolSeries);
    EXPECT_MATRIX_NEAR(SE2::Jr(xi), jlFromAdSeries<3>(adMatrix(Tangent(-xi))), kTolSeries);
  }
}

TEST(SE2, JlEqualsAdjointTimesJr) {  // contract item 5, doc (1.5)
  std::mt19937_64 rng(56);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe2Tangent(rng, -3, 3);
    const SE2::Jacobian lhs = SE2::Jl(xi);
    const SE2::Jacobian rhs = SE2::exp(xi).Adjoint() * SE2::Jr(xi);
    EXPECT_MATRIX_NEAR(lhs, rhs, kTolAlgebraic);
  }
}

TEST(SE2, JacobianInverses) {  // contract item 6 (JlInv anchored via the series test above)
  std::mt19937_64 rng(57);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent xi = randomSe2Tangent(rng, -3, 3);
    EXPECT_MATRIX_NEAR(SE2::Jl(xi) * SE2::JlInv(xi), SE2::Jacobian::Identity(), kTolAlgebraic);
    EXPECT_MATRIX_NEAR(SE2::Jr(xi) * SE2::JrInv(xi), SE2::Jacobian::Identity(), kTolAlgebraic);
  }
}

TEST(SE2, JrMatchesNumeric) {  // contract item 7
  std::mt19937_64 rng(58);
  for (int i = 0; i < kNumericSamples; ++i) {
    const Tangent xi = randomSe2Tangent(rng, -3.0, 3.0);
    const auto f = [&xi](const Tangent& d) { return SE2::exp(xi).local(SE2::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SE2::Jr(xi), kTolNumeric);
  }
  // small-θ regime: exercises the series branches of the V coefficients
  for (int i = 0; i < 200; ++i) {
    Tangent xi = randomSe2Tangent(rng, -1, 1);
    xi(2) = testing::randomAngle(rng, 1e-6, 9e-3) * (i % 2 == 0 ? 1.0 : -1.0);
    const auto f = [&xi](const Tangent& d) { return SE2::exp(xi).local(SE2::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SE2::Jr(xi), kTolNumeric);
  }
}

TEST(SE2, OperationJacobiansMatchNumeric) {  // contract item 8, §1.1 rules
  std::mt19937_64 rng(59);
  for (int i = 0; i < kNumericSamples; ++i) {
    const SE2 a = SE2::exp(randomSe2Tangent(rng, -3, 3));
    const SE2 b = SE2::exp(randomSe2Tangent(rng, -3, 3));
    const Eigen::Vector2d p = testing::randomVector<2>(rng);

    const auto composeA = [&b](const SE2& x) { return x * b; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeA, a), b.inverse().Adjoint(), kTolNumeric);
    const auto composeB = [&a](const SE2& x) { return a * x; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeB, b), SE2::Jacobian::Identity(), kTolNumeric);

    const auto inv = [](const SE2& x) { return x.inverse(); };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(inv, a), -a.Adjoint(), kTolNumeric);

    const auto logf = [](const SE2& x) { return x.log(); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(logf, a), SE2::JrInv(a.log()), kTolNumeric);

    // local: D_X local(X,Y) = −Jl⁻¹(local(X,Y))
    const auto localf = [&b](const SE2& x) { return x.local(b); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(localf, a), -SE2::JlInv(a.local(b)),
                       kTolNumeric);

    // action: D = [R, R·E·p]  (T exp(δ)p ≈ T(p + ρ + θEp))
    const auto act = [&p](const SE2& x) { return x * p; };
    Eigen::Matrix<double, 2, 3> expected;
    expected.leftCols<2>() = a.rotation().matrix();
    expected.col(2) = a.rotation() * Eigen::Vector2d(-p.y(), p.x());
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(act, a), expected, kTolNumeric);
  }
}

TEST(SE2, BranchSeamContinuity) {  // contract item 9
  const double eps = detail::kBranchThreshold;
  std::mt19937_64 rng(60);
  for (int i = 0; i < 100; ++i) {
    Tangent lo = randomSe2Tangent(rng, -1, 1);
    Tangent hi = lo;
    lo(2) = eps * (1.0 - 1e-9);
    hi(2) = eps * (1.0 + 1e-9);
    EXPECT_MATRIX_NEAR(SE2::Jl(lo), SE2::Jl(hi), kTolSeam);
    EXPECT_MATRIX_NEAR(SE2::JlInv(lo), SE2::JlInv(hi), kTolSeam);
    EXPECT_MATRIX_NEAR(SE2::exp(lo).matrix(), SE2::exp(hi).matrix(), kTolSeam);
  }
}

TEST(SE2, RetractLocalConsistency) {  // contract item 10
  std::mt19937_64 rng(61);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SE2 x = SE2::exp(randomSe2Tangent(rng, -3, 3));
    const Tangent d = 0.4 * randomSe2Tangent(rng, -1, 1);
    EXPECT_MATRIX_NEAR(x.local(x.retract(d)), d, kTolExact);
    const SE2 y = SE2::exp(randomSe2Tangent(rng, -3, 3));
    EXPECT_MATRIX_NEAR(x.retract(x.local(y)).matrix(), y.matrix(), kTolExact);
  }
}

}  // namespace
}  // namespace sparsam
