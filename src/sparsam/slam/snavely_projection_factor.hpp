#pragma once

#include <Eigen/Core>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sparsam/graph/bal_camera.hpp"
#include "sparsam/graph/factor.hpp"
#include "sparsam/lie/detail.hpp"

// SnavelyProjectionFactor (docs/math/07 §§1–2, docs/design/08 §2): the BAL
// reprojection residual r = u(camera, X) − u_obs with the −z convention
// (visible points have P_z < 0). Keys: {camera, point} — Jacobian order
// matches (7.12)/(7.13).
//
// Cheirality (amended at implementation): Ladybug-49's INITIAL
// values contain points behind cameras, and Ceres' SnavelyReprojectionError
// has no cheirality check — it optimizes straight through the mirror
// projection. Parity (milestone M8: ≤1% of Ceres) requires the IDENTICAL
// objective, so this factor evaluates the same formula for P_z > 0 and the
// behind-camera count is a REPORTED statistic (bench), not a throw. The
// guard is a non-finite RESIDUAL (which covers exact P_z = 0 and the
// overflow region |P_xy/P_z| ≳ 1e154 — an exact-zero check alone lets
// P_z = −1e−200 push NaN into H silently; M8 exit review, review finding A-C4).
//
//   P = R·X + t              (7.1)   world → camera
//   p = −P_xy / P_z          (7.3)
//   ρ = 1 + k₁‖p‖² + k₂‖p‖⁴  (7.4)
//   u = f·ρ·p                (7.5)

namespace sparsam {

class SnavelyProjectionFactor : public Factor {
 public:
  SnavelyProjectionFactor(Key camera, Key point, const Eigen::Vector2d& observed, SharedNoise noise)
      : Factor({camera, point}, std::move(noise)), observed_(observed) {}

  Eigen::VectorXd evaluate(const Values& v,
                           std::vector<Eigen::MatrixXd>* jacobians) const override {
    const BalCamera& cam = v.at<BalCamera>(keys_[0]);
    const Eigen::Vector3d& x = v.at<Eigen::Vector3d>(keys_[1]);
    const Eigen::Matrix3d r = cam.pose().rotation().matrix();
    const Eigen::Vector3d bigP = r * x + cam.pose().translation();
    const Eigen::Vector2d p = -bigP.head<2>() / bigP.z();
    const double s = p.squaredNorm();
    const double rho = 1.0 + cam.k1() * s + cam.k2() * s * s;
    const Eigen::Vector2d u = cam.f() * rho * p;
    if (!u.allFinite()) {
      throw std::runtime_error(
          "SnavelyProjectionFactor: non-finite projection (P_z = 0 or overflow)");
    }

    if (jacobians != nullptr) {
      // (7.7) du/dp = f[ρI₂ + (2k₁ + 4k₂s)·p pᵀ]
      const Eigen::Matrix2d dudp =
          cam.f() * (rho * Eigen::Matrix2d::Identity() +
                     (2.0 * cam.k1() + 4.0 * cam.k2() * s) * (p * p.transpose()));
      // (7.8) dp/dP
      Eigen::Matrix<double, 2, 3> dpdP;
      const double invZ = 1.0 / bigP.z();
      dpdP << -invZ, 0.0, bigP.x() * invZ * invZ,  //
          0.0, -invZ, bigP.y() * invZ * invZ;
      const Eigen::Matrix<double, 2, 3> dudP = dudp * dpdP;

      jacobians->resize(2);
      Eigen::MatrixXd jc(2, 9);
      jc.block<2, 3>(0, 0) = dudP * r;                       // (7.9) translation part
      jc.block<2, 3>(0, 3) = dudP * (-r * detail::skew(x));  // (7.9) rotation part
      jc.col(6) = rho * p;                                   // (7.11) ∂u/∂f
      jc.col(7) = cam.f() * s * p;                           // ∂u/∂k₁
      jc.col(8) = cam.f() * s * s * p;                       // ∂u/∂k₂
      (*jacobians)[0] = jc;
      (*jacobians)[1] = dudP * r;  // (7.13) point Jacobian
      // Same non-finite contract as the residual: invZ² can overflow while
      // u stays finite (tiny P_xy with tiny P_z).
      if (!jc.allFinite() || !(*jacobians)[1].allFinite()) {
        throw std::runtime_error("SnavelyProjectionFactor: non-finite Jacobian (P_z underflow)");
      }
    }
    return u - observed_;
  }

  const Eigen::Vector2d& observed() const { return observed_; }

 private:
  Eigen::Vector2d observed_;
};

}  // namespace sparsam
