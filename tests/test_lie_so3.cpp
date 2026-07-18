#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <numbers>
#include <random>

#include "lie_test_utils.hpp"
#include "numeric_diff.hpp"
#include "sparsam/lie/detail.hpp"
#include "sparsam/lie/so3.hpp"

// Test contract: docs/math/01-lie-groups.md §8, SO(3) column.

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
using testing::randomUnitVector;
using Tangent = SO3::Tangent;
constexpr double kPi = std::numbers::pi;

TEST(SO3, ExpLogRoundtrip) {
  std::mt19937_64 rng(72);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, 1e-6, kPi - 0.01);
    EXPECT_MATRIX_NEAR(SO3::exp(phi).log(), phi, kTolExact);
  }
  // near-zero batch straddling the branch threshold
  for (int i = 0; i < kRegimeSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, 1e-12, 1e-1);
    EXPECT_MATRIX_NEAR(SO3::exp(phi).log(), phi, kTolExact);
  }
  // near-π batch (doc §8: relaxed tolerance)
  for (int i = 0; i < kRegimeSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, kPi - 1e-3, kPi - 1e-9);
    EXPECT_MATRIX_NEAR(SO3::exp(phi).log(), phi, kTolNearPi);
  }
}

TEST(SO3, LogExpRoundtripIncludingPi) {
  std::mt19937_64 rng(73);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SO3 r = SO3::exp(randomRotationVector(rng, 0, kPi));
    EXPECT_MATRIX_NEAR(SO3::exp(r.log()).matrix(), r.matrix(), kTolExact);
  }
  // exactly-π rotations: w = 0, axis sign inherently ambiguous — round-trip only
  for (int i = 0; i < kRegimeSamples; ++i) {
    const Eigen::Vector3d u = randomUnitVector(rng);
    const SO3 r(Eigen::Quaterniond(0.0, u.x(), u.y(), u.z()));
    EXPECT_MATRIX_NEAR(SO3::exp(r.log()).matrix(), r.matrix(), kTolNearPi);
  }
}

TEST(SO3, AdjointIdentity) {  // exp(Ad_R φ) = R exp(φ) R⁻¹, Ad_R = R (4.4)
  std::mt19937_64 rng(74);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SO3 t = SO3::exp(randomRotationVector(rng, 0, 3));
    const Tangent xi = randomRotationVector(rng, 0, 2);
    const SO3 lhs = SO3::exp(t.Adjoint() * xi);
    const SO3 rhs = t * SO3::exp(xi) * t.inverse();
    EXPECT_MATRIX_NEAR(lhs.matrix(), rhs.matrix(), kTolAlgebraic);
  }
}

TEST(SO3, JlEqualsJrOfNegated) {  // contract item 4 — two independent code paths
  std::mt19937_64 rng(75);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SO3::Jl(phi), SO3::Jr(-phi), 1e-14);
  }
}

TEST(SO3, JlMatchesAdSeries) {  // contract item 4b: independent series anchor
  std::mt19937_64 rng(76);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SO3::Jl(phi), jlFromAdSeries<3>(detail::skew(phi)), kTolSeries);
  }
}

TEST(SO3, JlEqualsAdjointTimesJr) {  // contract item 5, doc (1.5)
  std::mt19937_64 rng(77);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SO3::Jl(phi), SO3::exp(phi).Adjoint() * SO3::Jr(phi), kTolAlgebraic);
  }
}

TEST(SO3, JacobianInverses) {  // contract item 6 (both directions, independent bodies)
  std::mt19937_64 rng(78);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const Tangent phi = randomRotationVector(rng, 0, 3);
    EXPECT_MATRIX_NEAR(SO3::Jl(phi) * SO3::JlInv(phi), SO3::Jacobian::Identity(), kTolAlgebraic);
    EXPECT_MATRIX_NEAR(SO3::Jr(phi) * SO3::JrInv(phi), SO3::Jacobian::Identity(), kTolAlgebraic);
    EXPECT_MATRIX_NEAR(SO3::JrInv(phi), SO3::JlInv(Tangent(-phi)), 1e-14);
  }
}

TEST(SO3, JrMatchesNumeric) {  // contract item 7 — main, small-θ, and near-π regimes
  std::mt19937_64 rng(79);
  for (int i = 0; i < kNumericSamples; ++i) {
    const Tangent xi = randomRotationVector(rng, 1e-3, 3.0);
    const auto f = [&xi](const Tangent& d) { return SO3::exp(xi).local(SO3::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SO3::Jr(xi), kTolNumeric);
  }
  for (int i = 0; i < 200; ++i) {  // series branches of the coefficients
    const Tangent xi = randomRotationVector(rng, 1e-6, 9e-3);
    const auto f = [&xi](const Tangent& d) { return SO3::exp(xi).local(SO3::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SO3::Jr(xi), kTolNumeric);
  }
  for (int i = 0; i < 200; ++i) {  // the (3, π) band where pose graphs linearize
    const Tangent xi = randomRotationVector(rng, 3.0, kPi - 1e-4);
    const auto f = [&xi](const Tangent& d) { return SO3::exp(xi).local(SO3::exp(xi + d)); };
    EXPECT_MATRIX_NEAR(numericJacobian(f, Tangent(Tangent::Zero())), SO3::Jr(xi), kTolNumeric);
  }
}

TEST(SO3, OperationJacobiansMatchNumeric) {  // contract item 8, §1.1 rules
  std::mt19937_64 rng(80);
  for (int i = 0; i < kNumericSamples; ++i) {
    const SO3 a = SO3::exp(randomRotationVector(rng, 1e-3, 3.0));
    const SO3 b = SO3::exp(randomRotationVector(rng, 1e-3, 3.0));
    const Eigen::Vector3d p = testing::randomVector<3>(rng);

    const auto composeA = [&b](const SO3& x) { return x * b; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeA, a), b.inverse().Adjoint(), kTolNumeric);
    const auto composeB = [&a](const SO3& x) { return a * x; };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(composeB, b), SO3::Jacobian::Identity(), kTolNumeric);

    const auto inv = [](const SO3& x) { return x.inverse(); };
    EXPECT_MATRIX_NEAR(numericGroupJacobian(inv, a), -a.Adjoint(), kTolNumeric);

    const auto logf = [](const SO3& x) { return x.log(); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(logf, a), SO3::JrInv(a.log()), kTolNumeric);

    // local: D_X local(X,Y) = −Jl⁻¹(local(X,Y))
    const auto localf = [&b](const SO3& x) { return x.local(b); };
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(localf, a), -SO3::JlInv(a.local(b)),
                       kTolNumeric);

    // action: D_R = −R[p]× (§1.1)
    const auto act = [&p](const SO3& x) { return x * p; };
    const Eigen::Matrix3d expected = -a.matrix() * detail::skew(p);
    EXPECT_MATRIX_NEAR(numericGroupToVectorJacobian(act, a), expected, kTolNumeric);
  }
}

TEST(SO3, BranchSeamContinuity) {  // contract item 9
  std::mt19937_64 rng(81);
  for (int i = 0; i < 100; ++i) {
    const Eigen::Vector3d u = randomUnitVector(rng);
    // Jl/JlInv evaluate coefficients at θ: their seam is kBranchThreshold.
    const double eps = detail::kBranchThreshold;
    EXPECT_MATRIX_NEAR(SO3::Jl(eps * (1.0 - 1e-9) * u), SO3::Jl(eps * (1.0 + 1e-9) * u), kTolSeam);
    EXPECT_MATRIX_NEAR(SO3::JlInv(eps * (1.0 - 1e-9) * u), SO3::JlInv(eps * (1.0 + 1e-9) * u),
                       kTolSeam);
    // exp evaluates sinc at θ/2: its effective seam is 2·kBranchThreshold.
    const double eps2 = 2.0 * detail::kBranchThreshold;
    EXPECT_MATRIX_NEAR(SO3::exp(eps2 * (1.0 - 1e-9) * u).matrix(),
                       SO3::exp(eps2 * (1.0 + 1e-9) * u).matrix(), kTolSeam);
  }
}

TEST(SO3, RetractLocalConsistency) {  // contract item 10, both identities of (6.1)
  std::mt19937_64 rng(82);
  for (int i = 0; i < kAlgebraicSamples; ++i) {
    const SO3 x = SO3::exp(randomRotationVector(rng, 0, 3));
    const Tangent d = randomRotationVector(rng, 0, 1);
    EXPECT_MATRIX_NEAR(x.local(x.retract(d)), d, kTolExact);
    const SO3 y = SO3::exp(randomRotationVector(rng, 0, 3));
    EXPECT_MATRIX_NEAR(x.retract(x.local(y)).matrix(), y.matrix(), kTolExact);
  }
}

TEST(SO3, QuaternionNormDriftBounded) {  // contract item 11
  std::mt19937_64 rng(83);
  SO3 acc;
  for (int i = 0; i < 10000; ++i) acc = acc * SO3::exp(randomRotationVector(rng, 0, 3));
  EXPECT_NEAR(acc.quaternion().norm(), 1.0, 1e-9);
  EXPECT_GE(acc.quaternion().w(), 0.0);  // canonicalization invariant
}

}  // namespace
}  // namespace sparsam
