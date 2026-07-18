#include <gtest/gtest.h>

#include <Eigen/Core>
#include <numbers>

#include "lie_test_utils.hpp"
#include "sparsam/lie/se2.hpp"
#include "sparsam/lie/se3.hpp"
#include "sparsam/lie/so2.hpp"
#include "sparsam/lie/so3.hpp"

// External hand-computed ground-truth anchors. Every other test is a
// self-referential property (roundtrip/identity/numeric-diff through the same
// exp/log), so a convention error mirrored in both directions would cancel;
// these literals pin the library to the textbook conventions that GTSAM/g2o
// bench adapters will assume. Derivations: 90° about z; for the SE(2)/SE(3)
// translation, V(π/2)·(1,0) = (2/π, 2/π) worked by hand from doc (3.3)/(4.5).

namespace sparsam {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTol = 1e-14;

TEST(Anchors, SO2QuarterTurn) {
  const SO2 r(kPi / 2);
  Eigen::Matrix2d expected;
  expected << 0, -1, 1, 0;
  EXPECT_MATRIX_NEAR(r.matrix(), expected, kTol);
  EXPECT_MATRIX_NEAR(r * Eigen::Vector2d(1, 0), Eigen::Vector2d(0, 1), kTol);
}

TEST(Anchors, SE2QuarterTurnExp) {
  const SE2 t = SE2::exp(Eigen::Vector3d(1, 0, kPi / 2));
  EXPECT_MATRIX_NEAR(t.translation(), Eigen::Vector2d(2 / kPi, 2 / kPi), kTol);
  EXPECT_NEAR(t.rotation().angle(), kPi / 2, kTol);
}

TEST(Anchors, SO3QuarterTurnAboutZ) {
  const SO3 r = SO3::exp(Eigen::Vector3d(0, 0, kPi / 2));
  Eigen::Matrix3d expected;
  expected << 0, -1, 0, 1, 0, 0, 0, 0, 1;
  EXPECT_MATRIX_NEAR(r.matrix(), expected, kTol);
  EXPECT_MATRIX_NEAR(r * Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 1, 0), kTol);
  // Hamilton quaternion, w >= 0: (cos π/4, 0, 0, sin π/4)
  EXPECT_NEAR(r.quaternion().w(), std::cos(kPi / 4), kTol);
  EXPECT_NEAR(r.quaternion().z(), std::sin(kPi / 4), kTol);
}

TEST(Anchors, SE3QuarterTurnExp) {
  Eigen::Matrix<double, 6, 1> xi;
  xi << 1, 0, 0, 0, 0, kPi / 2;
  const SE3 t = SE3::exp(xi);
  EXPECT_MATRIX_NEAR(t.translation(), Eigen::Vector3d(2 / kPi, 2 / kPi, 0), kTol);
  EXPECT_MATRIX_NEAR(t.rotation().matrix(), SO3::exp(Eigen::Vector3d(0, 0, kPi / 2)).matrix(),
                     kTol);
}

}  // namespace
}  // namespace sparsam
