#pragma once

#include <Eigen/Core>

#include "sparsam/lie/detail.hpp"
#include "sparsam/lie/so3.hpp"

// SE(3): docs/math/01-lie-groups.md §5. Tangent ordering is translation-first
// ξ = (ρ, φ) — doc §0 (GTSAM uses (ω,v); bench adapters must permute).

namespace sparsam {

class SE3 {
 public:
  static constexpr int kDof = 6;
  static constexpr int kAmbientDim = 3;
  using Tangent = Eigen::Matrix<double, 6, 1>;
  using Jacobian = Eigen::Matrix<double, 6, 6>;
  using Point = Eigen::Vector3d;

  SE3() : t_(Eigen::Vector3d::Zero()) {}
  SE3(const SO3& r, const Eigen::Vector3d& t) : r_(r), t_(t) {}

  // (5.1): exp(ρ,φ) = (exp([φ]×), V(φ)ρ) with V = Jl_SO(3)
  static SE3 exp(const Tangent& xi) {
    const Eigen::Vector3d rho = xi.head<3>();
    const Eigen::Vector3d phi = xi.tail<3>();
    return SE3(SO3::exp(phi), SO3::Jl(phi) * rho);
  }

  // (5.2): φ = log(R), ρ = Jl⁻¹(φ)·t
  Tangent log() const {
    const Eigen::Vector3d phi = r_.log();
    Tangent xi;
    xi.head<3>() = SO3::JlInv(phi) * t_;
    xi.tail<3>() = phi;
    return xi;
  }

  SE3 inverse() const {
    const SO3 rinv = r_.inverse();
    return SE3(rinv, -(rinv * t_));
  }

  SE3 operator*(const SE3& o) const { return SE3(r_ * o.r_, r_ * o.t_ + t_); }

  Eigen::Vector3d operator*(const Eigen::Vector3d& p) const { return r_ * p + t_; }

  // (5.3): Ad = [[R, [t]×R],[0,R]]
  Jacobian Adjoint() const {
    const Eigen::Matrix3d r = r_.matrix();
    Jacobian ad = Jacobian::Zero();
    ad.topLeftCorner<3, 3>() = r;
    ad.topRightCorner<3, 3>() = detail::skew(t_) * r;
    ad.bottomRightCorner<3, 3>() = r;
    return ad;
  }

  // (5.5): Jl = [[Jl(φ), Q],[0, Jl(φ)]]
  static Jacobian Jl(const Tangent& xi) {
    const Eigen::Vector3d rho = xi.head<3>();
    const Eigen::Vector3d phi = xi.tail<3>();
    const Eigen::Matrix3d j = SO3::Jl(phi);
    Jacobian out = Jacobian::Zero();
    out.topLeftCorner<3, 3>() = j;
    out.topRightCorner<3, 3>() = Q(rho, phi);
    out.bottomRightCorner<3, 3>() = j;
    return out;
  }

  static Jacobian Jr(const Tangent& xi) { return Jl(-xi); }  // (5.8)

  // (5.7): block-triangular inverse
  static Jacobian JlInv(const Tangent& xi) {
    const Eigen::Vector3d rho = xi.head<3>();
    const Eigen::Vector3d phi = xi.tail<3>();
    const Eigen::Matrix3d ji = SO3::JlInv(phi);
    Jacobian out = Jacobian::Zero();
    out.topLeftCorner<3, 3>() = ji;
    out.topRightCorner<3, 3>() = -ji * Q(rho, phi) * ji;
    out.bottomRightCorner<3, 3>() = ji;
    return out;
  }

  static Jacobian JrInv(const Tangent& xi) { return JlInv(-xi); }

  SE3 retract(const Tangent& delta) const { return *this * exp(delta); }
  Tangent local(const SE3& other) const { return (inverse() * other).log(); }

  Eigen::Matrix4d matrix() const {
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    m.topLeftCorner<3, 3>() = r_.matrix();
    m.topRightCorner<3, 1>() = t_;
    return m;
  }

  const SO3& rotation() const { return r_; }
  const Eigen::Vector3d& translation() const { return t_; }

 private:
  // (5.6): the mixed block of Jl (Barfoot eq. 7.86, adapted to (ρ,φ) ordering).
  // m4 = (1−θ²/2−cosθ)/θ⁴ ≈ −1/24, m5 = (θ−sinθ−θ³/6)/θ⁵ ≈ −1/120.
  // Private: the two same-typed args are trivially swappable at call sites;
  // external code gets Q only through Jl/JlInv, where the order is fixed.
  static Eigen::Matrix3d Q(const Eigen::Vector3d& rho, const Eigen::Vector3d& phi) {
    const double theta = phi.norm();
    const Eigen::Matrix3d px = detail::skew(rho);
    const Eigen::Matrix3d wx = detail::skew(phi);
    const double c2 = detail::thetaMinusSinOverTheta3(theta);
    const double m4 = detail::qCoeffM4(theta);
    const double m5 = detail::qCoeffM5(theta);
    const Eigen::Matrix3d wpx = wx * px;
    const Eigen::Matrix3d pxw = px * wx;
    const Eigen::Matrix3d wpxw = wpx * wx;  // == wx * pxw (associativity)
    return 0.5 * px + c2 * (wpx + pxw + wpxw) - m4 * (wx * wpx + pxw * wx - 3.0 * wpxw) -
           0.5 * (m4 - 3.0 * m5) * (wpxw * wx + wx * wpxw);
  }

  SO3 r_;
  Eigen::Vector3d t_;
};

static_assert(SE3::kDof == SE3::Tangent::RowsAtCompileTime);

}  // namespace sparsam
