#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/slam/between_factor.hpp"
#include "sparsam/slam/prior_factor.hpp"

// Synthetic toys for the M3 solver tests and the committed convergence
// experiments (docs/math/03 §5). Shared by tests/ and examples/.
//
// Determinism contract: pinned instances (seeds below) must be identical on
// every compiler and standard library. Hence: (a) Gaussian samples come from
// a hand-rolled Box-Muller over raw mt19937_64 output — std::normal_
// distribution's algorithm is implementation-defined; (b) every draw is
// sequenced as its own statement — constructor-argument evaluation order is
// unspecified in C++ (both found in the M3 exit review).

namespace sparsam::testing {

// Deterministic N(0,1): Box-Muller over 53-bit uniforms taken directly from
// the engine. Identical sequences on libstdc++/libc++/MSVC.
class DeterministicGaussian {
 public:
  explicit DeterministicGaussian(std::uint64_t seed) : rng_(seed) {}

  double operator()() {
    if (haveSpare_) {
      haveSpare_ = false;
      return spare_;
    }
    const double u1 = uniformOpen01();
    const double u2 = uniformOpen01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double a = 2.0 * std::numbers::pi * u2;
    spare_ = r * std::sin(a);
    haveSpare_ = true;
    return r * std::cos(a);
  }

 private:
  double uniformOpen01() {  // in (0, 1]: log() stays finite
    return (static_cast<double>(rng_() >> 11) + 1.0) * 0x1.0p-53;
  }

  std::mt19937_64 rng_;
  double spare_ = 0.0;
  bool haveSpare_ = false;
};

struct Toy2D {
  FactorGraph graph;
  Values groundTruth;
  Values initial;
};

// n poses on a circle (radius r), odometry between consecutive poses,
// `closures` distinct evenly spaced long-range loop closures (start indices
// stride n/2/closures, each paired with the antipodal pose; requires
// closures ≤ n/2), and optionally a prior anchoring pose 0.
//
// Heading is tangent to the circle (a + π/2). Dead end kept per the ritual:
// the first version used heading = position angle `a`; the odometry factors
// then encoded a rotation the initialization couldn't reach and GN's
// "divergence" was a modeling bug in this TEST, not in the solver. Test-
// problem bugs masquerade as solver bugs — anchor the geometry first.
inline Toy2D makePoseLoop2D(int n, double measSigmaT, double measSigmaR, double initSigmaT,
                            double initSigmaR, std::uint64_t seed, int closures = 5,
                            double r = 10.0, bool includePrior = true) {
  assert(closures >= 0 && closures <= n / 2 && "closure starts must be distinct");
  DeterministicGaussian gauss(seed);
  const auto noiseTangent = [&](double st, double sr) {
    SE2::Tangent t;
    t(0) = st * gauss();  // sequenced draws: evaluation order is pinned
    t(1) = st * gauss();
    t(2) = sr * gauss();
    return t;
  };

  Toy2D toy;
  const double dtheta = 2.0 * std::numbers::pi / n;
  for (int i = 0; i < n; ++i) {
    const double a = i * dtheta;
    const SE2 pose(SO2(a + 0.5 * std::numbers::pi),
                   Eigen::Vector2d(r * std::cos(a), r * std::sin(a)));
    toy.groundTruth.insert(static_cast<Key>(i), pose);
    toy.initial.insert(static_cast<Key>(i), pose.retract(noiseTangent(initSigmaT, initSigmaR)));
  }

  const SharedNoise odomNoise = GaussianNoise::Sigmas(Eigen::Vector3d(
      std::max(measSigmaT, 1e-3), std::max(measSigmaT, 1e-3), std::max(measSigmaR, 1e-3)));
  const SharedNoise priorNoise = GaussianNoise::Sigmas(Eigen::Vector3d(1e-3, 1e-3, 1e-3));

  if (includePrior) {
    toy.graph.emplace<PriorFactor<SE2>>(0, toy.groundTruth.at<SE2>(0), priorNoise);
  }
  const auto measured = [&](int i, int j) {
    const SE2 z = toy.groundTruth.at<SE2>(static_cast<Key>(i)).inverse() *
                  toy.groundTruth.at<SE2>(static_cast<Key>(j));
    return z.retract(noiseTangent(measSigmaT, measSigmaR));
  };
  for (int i = 0; i + 1 < n; ++i) {
    toy.graph.emplace<BetweenFactor<SE2>>(static_cast<Key>(i), static_cast<Key>(i + 1),
                                          measured(i, i + 1), odomNoise);
  }
  toy.graph.emplace<BetweenFactor<SE2>>(static_cast<Key>(n - 1), 0, measured(n - 1, 0),
                                        odomNoise);  // close the loop
  for (int c = 0; c < closures; ++c) {
    const int i = closures > 0 ? c * (n / 2) / closures : 0;  // distinct: stride ≥ 1
    const int j = i + n / 2;
    toy.graph.emplace<BetweenFactor<SE2>>(static_cast<Key>(i), static_cast<Key>(j), measured(i, j),
                                          odomNoise);
  }
  return toy;
}

// The three committed doc-03 §5 scenarios — single source for tests AND the
// benchmark example (the M3 review found the literals had already drifted).
inline constexpr std::uint64_t kHardInitSeed = 6;  // re-scanned after generator fix (e12)
inline Toy2D noiselessLoop() { return makePoseLoop2D(60, 0.0, 0.0, 0.5, 0.3, 11); }
inline Toy2D noisyLoop() { return makePoseLoop2D(60, 0.05, 0.02, 0.3, 0.15, 12); }
// Pinned GN-diverges instance; seed provenance recorded at introduction seed scan.
inline Toy2D hardInitLoop() { return makePoseLoop2D(30, 0.0, 0.0, 1.5, 2.5, kHardInitSeed, 6); }
inline Toy2D gaugeFreeLoop() {
  return makePoseLoop2D(20, 0.0, 0.0, 0.2, 0.1, 13, 5, 10.0, /*includePrior=*/false);
}

// --- 1D chain (milestone M3: the linear least-squares toy) ---------------------
// Scalar positions x_i, odometry x_{i+1} − x_i. Exactly linear: GN must
// converge in ONE step (doc 03 §1's quadratic-rate witness).

class Prior1D final : public Factor {
 public:
  Prior1D(Key k, double z, SharedNoise noise) : Factor({k}, std::move(noise)), z_(z) {}
  Eigen::VectorXd evaluate(const Values& v, std::vector<Eigen::MatrixXd>* jac) const override {
    if (jac != nullptr) {
      jac->resize(1);
      (*jac)[0] = Eigen::MatrixXd::Identity(1, 1);
    }
    return Eigen::VectorXd::Constant(1, v.at<Vector1d>(keys()[0])(0) - z_);
  }

 private:
  double z_;
};

class Between1D final : public Factor {
 public:
  Between1D(Key i, Key j, double z, SharedNoise noise) : Factor({i, j}, std::move(noise)), z_(z) {}
  Eigen::VectorXd evaluate(const Values& v, std::vector<Eigen::MatrixXd>* jac) const override {
    if (jac != nullptr) {
      jac->resize(2);
      (*jac)[0] = -Eigen::MatrixXd::Identity(1, 1);
      (*jac)[1] = Eigen::MatrixXd::Identity(1, 1);
    }
    return Eigen::VectorXd::Constant(
        1, (v.at<Vector1d>(keys()[1])(0) - v.at<Vector1d>(keys()[0])(0)) - z_);
  }

 private:
  double z_;
};

struct Toy1D {
  FactorGraph graph;
  Values groundTruth;
  Values initial;
};

inline Toy1D makeChain1D(int n, double measSigma, double initSigma, std::uint64_t seed) {
  DeterministicGaussian gauss(seed);
  Toy1D toy;
  for (int i = 0; i < n; ++i) {
    const double x = static_cast<double>(i);
    toy.groundTruth.insert(static_cast<Key>(i), Vector1d(x));
    toy.initial.insert(static_cast<Key>(i), Vector1d(x + initSigma * gauss()));
  }
  const SharedNoise noise =
      GaussianNoise::Sigmas(Eigen::VectorXd::Constant(1, std::max(measSigma, 1e-3)));
  toy.graph.emplace<Prior1D>(0, 0.0, noise);
  for (int i = 0; i + 1 < n; ++i) {
    toy.graph.emplace<Between1D>(static_cast<Key>(i), static_cast<Key>(i + 1),
                                 1.0 + measSigma * gauss(), noise);
  }
  return toy;
}

}  // namespace sparsam::testing
