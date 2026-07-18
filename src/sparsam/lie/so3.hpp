#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cassert>
#include <cmath>

#include "sparsam/lie/detail.hpp"

// SO(3): docs/math/01-lie-groups.md §4. Storage is a Hamilton unit quaternion
// canonicalized to w ≥ 0 (double cover resolved once, log domain θ ∈ [0, π]).

namespace sparsam {

class SO3 {
 public:
  static constexpr int kDof = 3;
  static constexpr int kAmbientDim = 3;
  using Tangent = Eigen::Vector3d;
  using Jacobian = Eigen::Matrix3d;
  using Point = Eigen::Vector3d;

  SO3() : q_(Eigen::Quaterniond::Identity()) {}
  explicit SO3(const Eigen::Quaterniond& q) : q_(q.normalized()) {
    assert(q.norm() > 1e-12 && "SO3 from degenerate quaternion");
    canonicalize();
  }

  // (4.2): q = (cos(θ/2), sin(θ/2)·u); sin(θ/2)/θ = sinc(θ/2)/2
  static SO3 exp(const Tangent& phi) {
    const double theta = phi.norm();
    const double halfSincHalf = 0.5 * detail::sinc(0.5 * theta);
    SO3 r;
    r.q_ = Eigen::Quaterniond(std::cos(0.5 * theta), halfSincHalf * phi.x(), halfSincHalf * phi.y(),
                              halfSincHalf * phi.z());
    r.canonicalize();
    return r;
  }

  // (4.3): φ = k·v with k = 2·atan2(‖v‖, w)/‖v‖ — well-conditioned for ‖v‖ > 0
  Tangent log() const {
    const Eigen::Vector3d v = q_.vec();
    const double n = v.norm();
    if (n == 0.0) return Tangent::Zero();
    return (2.0 * std::atan2(n, q_.w()) / n) * v;
  }

  SO3 inverse() const {
    SO3 r;
    r.q_ = q_.conjugate();  // unit quaternion; w unchanged so still canonical
    return r;
  }

  SO3 operator*(const SO3& o) const {
    SO3 r;
    r.q_ = (q_ * o.q_).normalized();  // §7 hygiene: renormalize every compose
    r.canonicalize();
    return r;
  }

  Eigen::Vector3d operator*(const Eigen::Vector3d& p) const { return q_ * p; }

  Jacobian Adjoint() const { return matrix(); }  // (4.4)

  // (4.5): Jl = I + B[φ]× + C[φ]ײ
  static Jacobian Jl(const Tangent& phi) {
    const double theta = phi.norm();
    const Jacobian w = detail::skew(phi);
    return Jacobian::Identity() + detail::oneMinusCosOverTheta2(theta) * w +
           detail::thetaMinusSinOverTheta3(theta) * w * w;
  }

  // (4.6): Jr = I − B[φ]× + C[φ]ײ  (independent path; tested against Jl(−φ))
  static Jacobian Jr(const Tangent& phi) {
    const double theta = phi.norm();
    const Jacobian w = detail::skew(phi);
    return Jacobian::Identity() - detail::oneMinusCosOverTheta2(theta) * w +
           detail::thetaMinusSinOverTheta3(theta) * w * w;
  }

  // (4.7): Jl⁻¹ = I − ½[φ]× + D[φ]ײ
  static Jacobian JlInv(const Tangent& phi) {
    const Jacobian w = detail::skew(phi);
    return Jacobian::Identity() - 0.5 * w + detail::jlInvCoeff(phi.norm()) * w * w;
  }

  static Jacobian JrInv(const Tangent& phi) {
    const Jacobian w = detail::skew(phi);
    return Jacobian::Identity() + 0.5 * w + detail::jlInvCoeff(phi.norm()) * w * w;
  }

  SO3 retract(const Tangent& delta) const { return *this * exp(delta); }
  Tangent local(const SO3& other) const { return (inverse() * other).log(); }

  Eigen::Matrix3d matrix() const { return q_.toRotationMatrix(); }
  const Eigen::Quaterniond& quaternion() const { return q_; }

 private:
  void canonicalize() {
    if (q_.w() < 0.0) q_.coeffs() = -q_.coeffs();
  }

  Eigen::Quaterniond q_;
};

static_assert(SO3::kDof == SO3::Tangent::RowsAtCompileTime);

}  // namespace sparsam
