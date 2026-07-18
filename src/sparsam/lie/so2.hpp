#pragma once

#include <Eigen/Core>
#include <cassert>
#include <cmath>

// SO(2): docs/math/01-lie-groups.md §2. Storage is the unit complex (c, s) —
// no angle wrap-around, composition is complex multiplication. Abelian:
// Adjoint = 1 and Jl = Jr = 1 exactly.

namespace sparsam {

class SO2 {
 public:
  static constexpr int kDof = 1;
  static constexpr int kAmbientDim = 2;
  using Tangent = Eigen::Matrix<double, 1, 1>;
  using Jacobian = Eigen::Matrix<double, 1, 1>;
  using Point = Eigen::Vector2d;

  SO2() : c_(1.0), s_(0.0) {}
  explicit SO2(double theta) : c_(std::cos(theta)), s_(std::sin(theta)) {}
  SO2(double c, double s) : c_(c), s_(s) { normalize(); }

  static SO2 exp(const Tangent& theta) { return SO2(theta(0)); }
  Tangent log() const { return Tangent(std::atan2(s_, c_)); }
  double angle() const { return std::atan2(s_, c_); }

  SO2 inverse() const { return SO2(c_, -s_); }

  SO2 operator*(const SO2& o) const {
    return SO2(c_ * o.c_ - s_ * o.s_, s_ * o.c_ + c_ * o.s_);  // ctor renormalizes (§7)
  }

  Point operator*(const Point& p) const {
    return {c_ * p.x() - s_ * p.y(), s_ * p.x() + c_ * p.y()};
  }

  Jacobian Adjoint() const { return Jacobian::Identity(); }
  static Jacobian Jl(const Tangent&) { return Jacobian::Identity(); }
  static Jacobian Jr(const Tangent&) { return Jacobian::Identity(); }
  static Jacobian JlInv(const Tangent&) { return Jacobian::Identity(); }
  static Jacobian JrInv(const Tangent&) { return Jacobian::Identity(); }

  SO2 retract(const Tangent& delta) const { return *this * exp(delta); }
  Tangent local(const SO2& other) const { return (inverse() * other).log(); }

  Eigen::Matrix2d matrix() const {
    Eigen::Matrix2d m;
    m << c_, -s_, s_, c_;
    return m;
  }

 private:
  void normalize() {
    const double n = std::sqrt(c_ * c_ + s_ * s_);
    assert(std::isfinite(n) && n > 1e-12 && "SO2 from degenerate (c, s)");
    c_ /= n;
    s_ /= n;
  }

  double c_, s_;
};

static_assert(SO2::kDof == SO2::Tangent::RowsAtCompileTime);

}  // namespace sparsam
