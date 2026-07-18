#pragma once

#include <Eigen/Core>
#include <cassert>
#include <cmath>

// Small-angle coefficient functions shared by the Lie groups.
// Branch policy, series, and the conditioning analysis behind the stable
// rewrites: docs/math/01-lie-groups.md §7.

namespace sparsam::detail {

// Below this, 3-term Taylor series replace closed forms. The bound comes from
// the worst-conditioned closed form, (θ−sinθ−θ³/6)/θ⁵ (rel. err ~120ε/θ⁴).
inline constexpr double kBranchThreshold = 1e-2;

// sin(θ)/θ
inline double sinc(double theta) {
  const double t2 = theta * theta;
  if (std::abs(theta) < kBranchThreshold) {
    return 1.0 - t2 / 6.0 + t2 * t2 / 120.0;
  }
  return std::sin(theta) / theta;
}

// (1 − cosθ)/θ²
inline double oneMinusCosOverTheta2(double theta) {
  const double t2 = theta * theta;
  if (std::abs(theta) < kBranchThreshold) {
    return 0.5 - t2 / 24.0 + t2 * t2 / 720.0;
  }
  const double s = std::sin(0.5 * theta);  // 1−cosθ = 2sin²(θ/2), no cancellation
  return 2.0 * s * s / t2;
}

// (θ − sinθ)/θ³
inline double thetaMinusSinOverTheta3(double theta) {
  const double t2 = theta * theta;
  if (std::abs(theta) < kBranchThreshold) {
    return 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0;
  }
  return (theta - std::sin(theta)) / (t2 * theta);
}

// 1/θ² − cot(θ/2)/(2θ)   — the [φ]ײ coefficient of Jl⁻¹, doc (4.7).
// Pole at θ = 2π: Jl is singular there, so JlInv does not exist — callers
// must keep rotation tangents below 2π (log() always does; solver steps are
// the caller's responsibility). Debug builds assert.
inline double jlInvCoeff(double theta) {
  const double t2 = theta * theta;
  if (std::abs(theta) < kBranchThreshold) {
    return 1.0 / 12.0 + t2 / 720.0 + t2 * t2 / 30240.0;
  }
  assert(std::abs(theta) < 2.0 * 3.14159265358979323846 - 1e-3 && "JlInv near its 2π pole");
  const double half = 0.5 * theta;
  return 1.0 / t2 - std::cos(half) / (2.0 * theta * std::sin(half));
}

// (1 − θ²/2 − cosθ)/θ⁴   — doc (5.6); stable form (2sin²(θ/2) − θ²/2)/θ⁴
inline double qCoeffM4(double theta) {
  const double t2 = theta * theta;
  if (std::abs(theta) < kBranchThreshold) {
    return -1.0 / 24.0 + t2 / 720.0 - t2 * t2 / 40320.0;
  }
  const double s = std::sin(0.5 * theta);
  return (2.0 * s * s - 0.5 * t2) / (t2 * t2);
}

// (θ − sinθ − θ³/6)/θ⁵   — doc (5.6)
inline double qCoeffM5(double theta) {
  const double t2 = theta * theta;
  if (std::abs(theta) < kBranchThreshold) {
    return -1.0 / 120.0 + t2 / 5040.0 - t2 * t2 / 362880.0;
  }
  return (theta - std::sin(theta) - t2 * theta / 6.0) / (t2 * t2 * theta);
}

// [v]× — 3D cross-product matrix
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d s;
  // clang-format off
  s <<     0, -v.z(),  v.y(),
       v.z(),      0, -v.x(),
      -v.y(),  v.x(),      0;
  // clang-format on
  return s;
}

}  // namespace sparsam::detail
