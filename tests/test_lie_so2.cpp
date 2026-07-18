#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

#include "lie_test_utils.hpp"
#include "numeric_diff.hpp"
#include "sparsam/lie/so2.hpp"

// Test contract: docs/math/01-lie-groups.md §8, SO(2) column.

namespace sparsam {
namespace {

using testing::kAlgebraicSamples;
using testing::kNumericSamples;
using testing::kTolAlgebraic;
using testing::kTolExact;
using testing::kTolNumeric;
using testing::numericGroupJacobian;
using testing::numericGroupToVectorJacobian;
using testing::numericJacobian;
using Tangent = SO2::Tangent;
constexpr double kPi = std::numbers::pi;

SO2 randomSO2(std::mt19937_64& rng) { return SO2(testing::randomAngle(rng, -3, 3)); }

TEST(SO2, ExpLogRoundtrip) {
  std::mt19937_64 rng(42);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const double theta = testing::randomAngle(rng, -kPi + 1e-6, kPi - 1e-6);
    EXPECT_NEAR(SO2::exp(Tangent(theta)).log()(0), theta, kTolExact);
  }
  // near ±π: atan2 is exact up to the branch cut
  for (int i = 0; i < testing::kRegimeSamples; ++i) {
    const double sign = (i % 2 == 0) ? 1.0 : -1.0;
    const double theta = sign * testing::randomAngle(rng, kPi - 1e-3, kPi - 1e-9);
    EXPECT_NEAR(SO2::exp(Tangent(theta)).log()(0), theta, kTolExact);
  }
}

TEST(SO2, LogExpRoundtrip) {
  std::mt19937_64 rng(43);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SO2 r(testing::randomAngle(rng, -10, 10));
    EXPECT_MATRIX_NEAR(SO2::exp(r.log()).matrix(), r.matrix(), kTolExact);
  }
}

TEST(SO2, AdjointIdentity) {  // exp(Ad_T ξ) = T exp(ξ) T⁻¹ ; abelian so Ad = 1
  std::mt19937_64 rng(44);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SO2 t = randomSO2(rng);
    const Tangent xi(testing::randomAngle(rng, -2, 2));
    const SO2 lhs = SO2::exp(Tangent(t.Adjoint() * xi));
    const SO2 rhs = t * SO2::exp(xi) * t.inverse();
    EXPECT_MATRIX_NEAR(lhs.matrix(), rhs.matrix(), kTolAlgebraic);
  }
}

TEST(SO2, JacobiansTrivial) {
  EXPECT_DOUBLE_EQ(SO2::Jl(Tangent(0.7))(0), 1.0);
  EXPECT_DOUBLE_EQ(SO2::Jr(Tangent(-1.3))(0), 1.0);
  EXPECT_DOUBLE_EQ(SO2::JlInv(Tangent(0.7))(0), 1.0);
  EXPECT_DOUBLE_EQ(SO2::JrInv(Tangent(2.9))(0), 1.0);
}

TEST(SO2, JrMatchesNumeric) {  // contract item 7
  std::mt19937_64 rng(45);
  for (int i = 0; i < kNumericSamples; ++i) {
    const Tangent xi(testing::randomAngle(rng, -3, 3));
    const auto f = [&xi](const Tangent& d) { return SO2::exp(xi).local(SO2::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SO2::Jr(xi), kTolNumeric);
  }
}

TEST(SO2, OperationJacobiansMatchNumeric) {  // contract item 8, §1.1 rules
  std::mt19937_64 rng(46);
  for (int i = 0; i < kNumericSamples; ++i) {
    const SO2 a = randomSO2(rng);
    const SO2 b = randomSO2(rng);
    const Eigen::Vector2d p = testing::randomVector<2>(rng);

    // compose: D_A = Ad_{B⁻¹} = 1, D_B = 1
    const auto composeA = [&b](const SO2& x) { return x * b; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeA, a), b.inverse().Adjoint(), kTolNumeric);
    const auto composeB = [&a](const SO2& x) { return a * x; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeB, b), SO2::Jacobian::Identity(), kTolNumeric);

    // inverse: D = −Ad_A = −1
    const auto inv = [](const SO2& x) { return x.inverse(); };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(inv, a), -a.Adjoint(), kTolNumeric);

    // log: D = Jr⁻¹(log X) = 1
    const auto logf = [](const SO2& x) { return x.log(); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(logf, a), SO2::JrInv(a.log()), kTolNumeric);

    // local: D_X local(X,Y) = −Jl⁻¹(local(X,Y)) = −1
    const auto localf = [&b](const SO2& x) { return x.local(b); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(localf, a), -SO2::JlInv(a.local(b)),
                       kTolNumeric);

    // action: D = R·E·p (doc §1.1 pattern, 2D)
    const auto act = [&p](const SO2& x) { return x * p; };
    const Eigen::Vector2d expected = a * Eigen::Vector2d(-p.y(), p.x());
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(act, a), expected, kTolNumeric);
  }
}

TEST(SO2, RetractLocalConsistency) {  // contract item 10, both identities of (6.1)
  std::mt19937_64 rng(47);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SO2 x = randomSO2(rng);
    const Tangent d(testing::randomAngle(rng, -1, 1));
    EXPECT_NEAR(x.local(x.retract(d))(0), d(0), kTolExact);
    const SO2 y = randomSO2(rng);
    EXPECT_MATRIX_NEAR(x.retract(x.local(y)).matrix(), y.matrix(), kTolExact);
  }
}

TEST(SO2, UnitComplexDriftBounded) {  // contract item 11 analogue
  std::mt19937_64 rng(48);
  SO2 acc;
  for (int i = 0; i < 10000; ++i) acc = acc * SO2(testing::randomAngle(rng, -3, 3));
  // matrix col 0 is (c, s); the class renormalizes on every compose
  EXPECT_NEAR(acc.matrix().col(0).squaredNorm(), 1.0, 1e-9);
}

}  // namespace
}  // namespace sparsam
