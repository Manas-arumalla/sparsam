#pragma once

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <random>

// Shared sampling helpers, tolerances, and comparison macro for the Lie
// property tests (docs/math/01-lie-groups.md §8). All tests use fixed seeds;
// note std::uniform_real_distribution sequences are implementation-defined,
// so exact draws are reproducible per standard library (CI: libstdc++), not
// across libc++/MSVC.

namespace sparsam::testing {

// Sample counts (doc §8): identity batteries 10⁴; numeric-diff batteries
// 2×10³ per regime (cost-bounded — each sample runs 2·DoF exp/log per rule).
inline constexpr int kAlgebraicSamples = 10000;
inline constexpr int kNumericSamples = 2000;
inline constexpr int kRegimeSamples = 1000;  // dedicated small-θ / near-π batches

// Tolerances (doc §8 table — single source; per-group deviations must be
// documented where they occur).
inline constexpr double kTolExact = 1e-12;      // exp/log roundtrips, retract/local
inline constexpr double kTolAlgebraic = 1e-10;  // Adjoint/Jacobian identities
inline constexpr double kTolNumeric = 1e-6;     // analytic vs central difference
inline constexpr double kTolSeam = 5e-8;        // branch-seam continuity (§7 conditioning)
inline constexpr double kTolNearPi = 1e-9;      // roundtrips within 1e-3 of π
inline constexpr double kTolSeries = 1e-10;     // closed form vs truncated ad-series

template <int N>
Eigen::Matrix<double, N, 1> randomVector(std::mt19937_64& rng, double lo = -2.0, double hi = 2.0) {
  std::uniform_real_distribution<double> dist(lo, hi);
  Eigen::Matrix<double, N, 1> v;
  for (int i = 0; i < N; ++i) v(i) = dist(rng);
  return v;
}

inline Eigen::Vector3d randomUnitVector(std::mt19937_64& rng) {
  Eigen::Vector3d u = randomVector<3>(rng);
  while (u.norm() < 1e-6) u = randomVector<3>(rng);
  return u.normalized();
}

// Rotation vector with magnitude θ drawn from (lo, hi), random direction.
inline Eigen::Vector3d randomRotationVector(std::mt19937_64& rng, double lo, double hi) {
  std::uniform_real_distribution<double> mag(lo, hi);
  return mag(rng) * randomUnitVector(rng);
}

inline double randomAngle(std::mt19937_64& rng, double lo, double hi) {
  std::uniform_real_distribution<double> dist(lo, hi);
  return dist(rng);
}

inline Eigen::Vector3d randomSe2Tangent(std::mt19937_64& rng, double thetaLo, double thetaHi) {
  Eigen::Vector3d xi;
  xi.head<2>() = randomVector<2>(rng);
  xi(2) = randomAngle(rng, thetaLo, thetaHi);
  return xi;
}

inline Eigen::Matrix<double, 6, 1> randomSe3Tangent(std::mt19937_64& rng, double thetaLo,
                                                    double thetaHi) {
  Eigen::Matrix<double, 6, 1> xi;
  xi.head<3>() = randomVector<3>(rng);
  xi.tail<3>() = randomRotationVector(rng, thetaLo, thetaHi);
  return xi;
}

// Jl(ξ) = Σₙ adⁿ/(n+1)! evaluated by direct series accumulation — a code path
// independent of every closed form, used to anchor Jl (and through it Q).
// Truncation: ‖ad‖ ≤ 5 and 40 terms give ≤ ~1e-16 relative error.
template <int N>
Eigen::Matrix<double, N, N> jlFromAdSeries(const Eigen::Matrix<double, N, N>& ad, int terms = 40) {
  using M = Eigen::Matrix<double, N, N>;
  M sum = M::Identity();   // n = 0 term: I/1!
  M term = M::Identity();  // invariant: adⁿ/(n+1)! after n-th update
  for (int n = 1; n <= terms; ++n) {
    term = (term * ad / (n + 1.0)).eval();
    sum += term;
  }
  return sum;
}

// NaN-safe matrix comparison: Eigen's maxCoeff() ignores NaN except at the
// first coefficient, so a plain max-of-abs check would PASS a difference
// containing NaN — the exact failure a Jacobian gate must catch.
#define EXPECT_MATRIX_NEAR(a, b, tol)                                                     \
  do {                                                                                    \
    const auto diff_ = ((a) - (b)).eval();                                                \
    EXPECT_TRUE(diff_.allFinite()) << "non-finite diff:\na=\n" << (a) << "\nb=\n" << (b); \
    if (diff_.allFinite()) {                                                              \
      EXPECT_LT(diff_.cwiseAbs().maxCoeff(), (tol)) << "a=\n" << (a) << "\nb=\n" << (b);  \
    }                                                                                     \
  } while (0)

}  // namespace sparsam::testing
