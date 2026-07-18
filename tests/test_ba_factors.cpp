#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/slam/snavely_projection_factor.hpp"

// SnavelyProjectionFactor contract (docs/math/07 §8 rows 1–3): Jacobian gate
// over visible geometry (+ k = 0 and near-plane batteries), hand anchors in
// the exact BAL model, fail-closed behind-camera.

namespace sparsam {
namespace {

using testing::expectFactorGate;
using testing::randomNoise;
using testing::randomSe3Tangent;

// Sample a camera and a point that is safely visible (P_z < −margin): pick
// the CAMERA-frame point first, then map it back to the world.
struct VisibleConfig {
  BalCamera camera;
  Eigen::Vector3d point;
};

VisibleConfig sampleVisible(std::mt19937_64& rng, double zMin, double zMax, bool withDistortion) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_real_distribution<double> uf(0.5, 3.0);
  const SE3 pose = SE3::exp(randomSe3Tangent(rng, -2, 2));
  const double z = zMin + (zMax - zMin) * (0.5 * (u(rng) + 1.0));
  const Eigen::Vector3d pCam(0.8 * std::abs(z) * u(rng), 0.8 * std::abs(z) * u(rng), z);
  const Eigen::Vector3d x = pose.inverse().rotation() * pCam + pose.inverse().translation();
  Eigen::Vector3d intr(uf(rng), 0.0, 0.0);
  if (withDistortion) {
    intr(1) = 0.2 * u(rng);
    intr(2) = 0.2 * u(rng);
  }
  return {BalCamera(pose, intr), x};
}

void gateBattery(std::uint64_t seed, int count, double zMin, double zMax, bool withDistortion) {
  std::mt19937_64 rng(seed);
  for (int i = 0; i < count; ++i) {
    const auto cfg = sampleVisible(rng, zMin, zMax, withDistortion);
    const SnavelyProjectionFactor f(0, 1, Eigen::Vector2d(0.3, -0.2), randomNoise(rng, 2));
    Values v;
    v.insert(0, cfg.camera);
    v.insert(1, cfg.point);
    expectFactorGate(f, v);
  }
}

TEST(BaFactors, JacobianGateVisible) { gateBattery(1001, 500, -5.0, -0.5, true); }  // row 1
TEST(BaFactors, JacobianGateNoDistortion) { gateBattery(1002, 100, -5.0, -0.5, false); }
TEST(BaFactors, JacobianGateNearPlane) { gateBattery(1003, 100, -0.3, -0.1, true); }
// Behind-camera (P_z > 0): the optimizer evaluates Jacobians there on real
// Ladybug data (doc 07 §1 correction), so the gate must cover the mirror
// branch too (M8 review, test gap T3).
TEST(BaFactors, JacobianGateBehindCamera) { gateBattery(1004, 100, 0.5, 5.0, true); }

TEST(BaFactors, HandAnchors) {  // row 2 — the exact BAL model by hand
  const SharedNoise unit = GaussianNoise::Sigmas(Eigen::Vector2d(1, 1));
  Values v;
  v.insert(0, BalCamera(SE3(), Eigen::Vector3d(2.0, 0.0, 0.0)));  // f = 2, k = 0
  v.insert(1, Eigen::Vector3d(0.0, 0.0, -1.0));
  {  // on-axis: p = (0,0), u = (0,0) ⇒ r = −observed
    const SnavelyProjectionFactor f(0, 1, Eigen::Vector2d(0.5, -0.25), unit);
    const Eigen::VectorXd r = f.evaluate(v, nullptr);
    EXPECT_NEAR(r(0), -0.5, 1e-12);
    EXPECT_NEAR(r(1), 0.25, 1e-12);
  }
  {  // X = (0.1, 0, −1): p = (0.1, 0), u = f·p = (0.2, 0)
    Values v2 = v;
    v2 = Values();
    v2.insert(0, BalCamera(SE3(), Eigen::Vector3d(2.0, 0.0, 0.0)));
    v2.insert(1, Eigen::Vector3d(0.1, 0.0, -1.0));
    const SnavelyProjectionFactor f(0, 1, Eigen::Vector2d(0, 0), unit);
    const Eigen::VectorXd r = f.evaluate(v2, nullptr);
    EXPECT_NEAR(r(0), 0.2, 1e-12);
    EXPECT_NEAR(r(1), 0.0, 1e-12);
  }
  {  // with k₁ = 0.5: s = 0.01, ρ = 1.005 ⇒ u = (0.201, 0)
    Values v3;
    v3.insert(0, BalCamera(SE3(), Eigen::Vector3d(2.0, 0.5, 0.0)));
    v3.insert(1, Eigen::Vector3d(0.1, 0.0, -1.0));
    const SnavelyProjectionFactor f(0, 1, Eigen::Vector2d(0, 0), unit);
    const Eigen::VectorXd r = f.evaluate(v3, nullptr);
    EXPECT_NEAR(r(0), 0.201, 1e-12);
  }
}

TEST(BaFactors, CheiralitySemantics) {  // row 3 as amended (e36 + review finding A-C4)
  const SharedNoise unit = GaussianNoise::Sigmas(Eigen::Vector2d(1, 1));
  const SnavelyProjectionFactor f(0, 1, Eigen::Vector2d(0, 0), unit);
  {  // exact P_z = 0 throws (division by zero → non-finite projection)
    Values v;
    v.insert(0, BalCamera(SE3(), Eigen::Vector3d(1, 0, 0)));
    v.insert(1, Eigen::Vector3d(0.0, 0.0, 0.0));
    EXPECT_THROW(f.evaluate(v, nullptr), std::runtime_error);
  }
  {  // P_z = −1e−200 (nonzero!) overflows ‖p‖² — the non-finite guard must
     // catch it BEFORE NaN reaches H (M8 review finding A-C4: an exact-zero check
     // let this straight through)
    Values v;
    v.insert(0, BalCamera(SE3(), Eigen::Vector3d(1, 0.1, 0.01)));
    v.insert(1, Eigen::Vector3d(0.1, 0.0, -1e-200));
    EXPECT_THROW(f.evaluate(v, nullptr), std::runtime_error);
  }
  {  // Jacobian-side guard: subnormal P_z ⇒ p = P_xy/P_z stays O(1) (u
     // finite) but invZ = 1/P_z overflows in dp/dP — evaluate with Jacobians
     // must throw, without must succeed (residual is finite)
    Values v;
    v.insert(0, BalCamera(SE3(), Eigen::Vector3d(1, 0, 0)));
    v.insert(1, Eigen::Vector3d(1e-310, 0.0, -1e-310));
    EXPECT_NO_THROW(f.evaluate(v, nullptr));
    std::vector<Eigen::MatrixXd> jac;
    EXPECT_THROW(f.evaluate(v, &jac), std::runtime_error);
  }
  {  // behind-camera evaluates the SAME formula Ceres does (mirror image):
     // X = (0.1, 0, 1) ⇒ p = −(0.1,0)/1 = (−0.1, 0), u = f·p = (−0.1, 0)
    Values v;
    v.insert(0, BalCamera(SE3(), Eigen::Vector3d(1, 0, 0)));
    v.insert(1, Eigen::Vector3d(0.1, 0.0, 1.0));
    const Eigen::VectorXd r = f.evaluate(v, nullptr);
    EXPECT_NEAR(r(0), -0.1, 1e-12);
    EXPECT_NEAR(r(1), 0.0, 1e-12);
  }
}

TEST(BaFactors, BalCameraManifoldPlumbing) {  // the variant extension works
  Values v;
  v.insert(0, BalCamera(SE3(), Eigen::Vector3d(2, 0.1, 0.01)));
  EXPECT_EQ(v.dof(0), 9);
  Eigen::VectorXd d = Eigen::VectorXd::Zero(9);
  d(0) = 0.5;   // pose translation-x
  d(6) = 0.25;  // f
  const Values v2 = v.retract(d);
  const auto& cam = v2.at<BalCamera>(0);
  EXPECT_NEAR(cam.pose().translation().x(), 0.5, 1e-12);
  EXPECT_NEAR(cam.f(), 2.25, 1e-12);
  EXPECT_NEAR(cam.k1(), 0.1, 1e-12);
}

}  // namespace
}  // namespace sparsam
