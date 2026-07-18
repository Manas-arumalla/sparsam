#pragma once

#include <Eigen/Core>

#include "sparsam/lie/detail.hpp"
#include "sparsam/lie/so2.hpp"

// SE(2): docs/math/01-lie-groups.md §3. Tangent ordering is translation-first
// ξ = (ρx, ρy, θ) — doc §0. All equation references below are to that doc.

namespace sparsam {

class SE2 {
 public:
  static constexpr int kDof = 3;
  static constexpr int kAmbientDim = 2;
  using Tangent = Eigen::Vector3d;
  using Jacobian = Eigen::Matrix3d;
  using Point = Eigen::Vector2d;

  SE2() : t_(Eigen::Vector2d::Zero()) {}
  SE2(const SO2& r, const Eigen::Vector2d& t) : r_(r), t_(t) {}

  // (3.2)–(3.3): exp(ρ,θ) = (R(θ), V(θ)ρ), V = aI + bE
  static SE2 exp(const Tangent& xi) {
    const double theta = xi(2);
    const double a = detail::sinc(theta);
    const double b = theta * detail::oneMinusCosOverTheta2(theta);  // (1−cosθ)/θ
    const Eigen::Vector2d rho = xi.head<2>();
    const Eigen::Vector2d t(a * rho.x() - b * rho.y(), b * rho.x() + a * rho.y());
    return SE2(SO2(theta), t);
  }

  // (3.4): ρ = V⁻¹t, V⁻¹ = (aI − bE)/(a²+b²)
  Tangent log() const {
    const double theta = r_.angle();
    const double a = detail::sinc(theta);
    const double b = theta * detail::oneMinusCosOverTheta2(theta);
    const double denom = a * a + b * b;
    Tangent xi;
    xi(0) = (a * t_.x() + b * t_.y()) / denom;
    xi(1) = (-b * t_.x() + a * t_.y()) / denom;
    xi(2) = theta;
    return xi;
  }

  SE2 inverse() const {
    const SO2 rinv = r_.inverse();
    return SE2(rinv, -(rinv * t_));
  }

  SE2 operator*(const SE2& o) const { return SE2(r_ * o.r_, r_ * o.t_ + t_); }

  Eigen::Vector2d operator*(const Eigen::Vector2d& p) const { return r_ * p + t_; }

  // (3.5): Ad = [[R, −Et],[0,1]], −Et = (t_y, −t_x)
  Jacobian Adjoint() const {
    Jacobian ad = Jacobian::Identity();
    ad.topLeftCorner<2, 2>() = r_.matrix();
    ad(0, 2) = t_.y();
    ad(1, 2) = -t_.x();
    return ad;
  }

  // (3.7): Jl = [[V(θ), c],[0,1]], c = ((θ−sinθ)/θ²)ρ − ((1−cosθ)/θ²)Eρ
  static Jacobian Jl(const Tangent& xi) {
    const double theta = xi(2);
    const double a = detail::sinc(theta);
    const double beta = detail::oneMinusCosOverTheta2(theta);             // (1−cosθ)/θ²
    const double b = theta * beta;                                        // (1−cosθ)/θ
    const double alpha = theta * detail::thetaMinusSinOverTheta3(theta);  // (θ−sinθ)/θ²
    Jacobian j = Jacobian::Identity();
    j(0, 0) = a;
    j(0, 1) = -b;
    j(1, 0) = b;
    j(1, 1) = a;
    j(0, 2) = alpha * xi(0) + beta * xi(1);
    j(1, 2) = alpha * xi(1) - beta * xi(0);
    return j;
  }

  static Jacobian Jr(const Tangent& xi) { return Jl(-xi); }  // (1.4)

  // Block-triangular inverse: [[V⁻¹, −V⁻¹c],[0,1]]
  static Jacobian JlInv(const Tangent& xi) {
    const Jacobian j = Jl(xi);
    const double a = j(0, 0);
    const double b = j(1, 0);
    const double denom = a * a + b * b;
    Jacobian inv = Jacobian::Identity();
    inv(0, 0) = a / denom;
    inv(0, 1) = b / denom;
    inv(1, 0) = -b / denom;
    inv(1, 1) = a / denom;
    inv.topRightCorner<2, 1>() = -inv.topLeftCorner<2, 2>() * j.topRightCorner<2, 1>();
    return inv;
  }

  static Jacobian JrInv(const Tangent& xi) { return JlInv(-xi); }

  SE2 retract(const Tangent& delta) const { return *this * exp(delta); }
  Tangent local(const SE2& other) const { return (inverse() * other).log(); }

  Eigen::Matrix3d matrix() const {
    Eigen::Matrix3d m = Eigen::Matrix3d::Identity();
    m.topLeftCorner<2, 2>() = r_.matrix();
    m.topRightCorner<2, 1>() = t_;
    return m;
  }

  const SO2& rotation() const { return r_; }
  const Eigen::Vector2d& translation() const { return t_; }

 private:
  SO2 r_;
  Eigen::Vector2d t_;
};

static_assert(SE2::kDof == SE2::Tangent::RowsAtCompileTime);

}  // namespace sparsam
