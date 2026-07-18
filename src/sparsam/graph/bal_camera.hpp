#pragma once

#include <Eigen/Core>

#include "sparsam/lie/se3.hpp"

// BalCamera (docs/math/07 (7.2), docs/design/08 §1): the BAL camera as the
// product manifold SE(3) × ℝ³ — world→camera pose T_cw and intrinsics
// (f, k₁, k₂) in BAL order. One 9-dof variable per camera (BAL-standard
// block structure for the Schur system). NOT a Lie group (no exp/log/
// Adjoint) — it lives in graph/ (the Values variable vocabulary; slam/ would
// invert the graph→slam layering since values.hpp must name it), is retracted per-factor (pose ⊞
// δ₁:₆, intr + δ₇:₉), and its geometry is gated through the projection factor's Jacobian gate
// rather than the doc-01 group gate.

namespace sparsam {

class BalCamera {
 public:
  static constexpr int kDof = 9;
  using Tangent = Eigen::Matrix<double, 9, 1>;

  BalCamera() : intr_(Eigen::Vector3d::Zero()) {}
  BalCamera(const SE3& pose, const Eigen::Vector3d& intrinsics) : pose_(pose), intr_(intrinsics) {}

  BalCamera retract(const Tangent& d) const {
    return BalCamera(pose_.retract(d.template head<6>()), intr_ + d.template tail<3>());
  }

  // Product-manifold local and its right-Jacobian inverse — block-diagonal
  // over the factors (SE(3) part per doc 01, vector part identity). These
  // exist so PriorFactor<BalCamera> works unchanged (the M8 gauge anchor);
  // the Jacobian is gated through the factor gate like every other.
  Tangent local(const BalCamera& other) const {
    Tangent d;
    d.head<6>() = pose_.local(other.pose_);
    d.tail<3>() = other.intr_ - intr_;
    return d;
  }
  using Jacobian = Eigen::Matrix<double, 9, 9>;
  static Jacobian JrInv(const Tangent& d) {
    Jacobian j = Jacobian::Identity();
    j.topLeftCorner<6, 6>() = SE3::JrInv(d.head<6>());
    return j;
  }

  const SE3& pose() const { return pose_; }
  const Eigen::Vector3d& intrinsics() const { return intr_; }
  double f() const { return intr_(0); }
  double k1() const { return intr_(1); }
  double k2() const { return intr_(2); }

 private:
  SE3 pose_;
  Eigen::Vector3d intr_;
};

}  // namespace sparsam
