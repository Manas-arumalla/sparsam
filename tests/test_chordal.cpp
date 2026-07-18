#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/init/chordal.hpp"
#include "sparsam/io/pose_graph_common.hpp"
#include "sparsam/nonlinear/solvers.hpp"

// Chordal initialization contract: docs/math/05 §5 rows 1–4 (row 5 lives in
// test_factors_se3.cpp; rows 6–7 are benchmark artifacts, M6 exit).

namespace sparsam {
namespace {

using init::detail::davenportK;
using init::detail::projectToSO3;
using testing::randomNoise;
using testing::randomSe2Tangent;
using testing::randomSe3Tangent;

Eigen::Vector3d randomVec3(std::mt19937_64& rng, double lo, double hi) {
  std::uniform_real_distribution<double> u(lo, hi);
  return {u(rng), u(rng), u(rng)};
}

// ---- doc 05 §2.3: the projection battery ----

TEST(ChordalProjection, RotationIsFixedPoint) {  // row 1
  std::mt19937_64 rng(701);
  for (int i = 0; i < 200; ++i) {
    const SO3 r = SO3::exp(randomVec3(rng, -3, 3));
    const SO3 p = projectToSO3(r.matrix());
    EXPECT_LT((p.matrix() - r.matrix()).cwiseAbs().maxCoeff(), 1e-12);
  }
}

TEST(ChordalProjection, ScaleInvariant) {  // row 2
  std::mt19937_64 rng(702);
  for (int i = 0; i < 100; ++i) {
    const SO3 r = SO3::exp(randomVec3(rng, -3, 3));
    for (const double alpha : {0.1, 10.0}) {
      const SO3 p = projectToSO3(alpha * r.matrix());
      EXPECT_LT((p.matrix() - r.matrix()).cwiseAbs().maxCoeff(), 1e-11);
    }
  }
}

TEST(ChordalProjection, BeatsSampledRotations) {  // row 3 — optimality witness
  std::mt19937_64 rng(703);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int trial = 0; trial < 20; ++trial) {
    Eigen::Matrix3d m;
    for (int k = 0; k < 9; ++k) m(k / 3, k % 3) = u(rng);
    double best;
    try {
      best = (projectToSO3(m).matrix().transpose() * m).trace();
    } catch (const std::runtime_error&) {
      continue;  // genuinely ambiguous random m — fail-closed path, allowed
    }
    for (int s = 0; s < 1000; ++s) {
      const SO3 r = SO3::exp(randomVec3(rng, -3.1, 3.1));
      EXPECT_GE(best + 1e-10, (r.matrix().transpose() * m).trace());
    }
  }
}

TEST(ChordalProjection, NegativeDeterminantYieldsProperRotation) {  // row 4
  std::mt19937_64 rng(704);
  for (int i = 0; i < 100; ++i) {
    const SO3 r = SO3::exp(randomVec3(rng, -3, 3));
    const Eigen::Matrix3d m = Eigen::Vector3d(1, 1, -1).asDiagonal() * r.matrix();
    ASSERT_LT(m.determinant(), 0.0);
    const SO3 p = projectToSO3(m);
    EXPECT_NEAR(p.matrix().determinant(), 1.0, 1e-12);
  }
}

TEST(ChordalProjection, DavenportIdentity) {  // row 5 — pins the (2.2) collection
  std::mt19937_64 rng(705);
  std::uniform_real_distribution<double> u(-2.0, 2.0);
  for (int i = 0; i < 200; ++i) {
    Eigen::Matrix3d m;
    for (int k = 0; k < 9; ++k) m(k / 3, k % 3) = u(rng);
    Eigen::Vector4d q(u(rng), u(rng), u(rng), u(rng));
    if (q.norm() < 1e-6) continue;
    q.normalize();
    const SO3 r(Eigen::Quaterniond(q(0), q(1), q(2), q(3)));
    const double viaK = q.dot(davenportK(m) * q);
    const double direct = (r.matrix().transpose() * m).trace();
    EXPECT_NEAR(viaK, direct, 1e-12 * std::max(1.0, std::abs(direct)));
  }
}

TEST(ChordalProjection, FailsClosedOnZero) {  // row 6
  EXPECT_THROW(projectToSO3(Eigen::Matrix3d::Zero()), std::runtime_error);
  EXPECT_THROW(init::detail::projectToSO2(Eigen::Vector2d::Zero()), std::runtime_error);
}

// M6 exit-review counterexamples (math adversary): power iteration converges
// on ANY eigenvector, so acceptance must be certified, not trace-gated.
TEST(ChordalProjection, StructuredMatricesNeedTheCertificate) {
  {  // diag(3,−1,−1): old code returned identity (tr 1); optimum is
     // diag(1,−1,−1) with tr 5 — the certificate must find it.
    const Eigen::Matrix3d m = Eigen::Vector3d(3, -1, -1).asDiagonal();
    const SO3 p = projectToSO3(m);
    EXPECT_NEAR((p.matrix().transpose() * m).trace(), 5.0, 1e-9);
  }
  {  // exact 180° rotation with quaternion (0, 0, a, −a): all three of the
     // old start vectors were orthogonal to the top eigenspace and the old
     // code THREW on this legitimate input; contract row 1: project(R) = R.
    Eigen::Matrix3d r180;
    r180 << -1, 0, 0, 0, 0, -1, 0, -1, 0;
    ASSERT_NEAR(r180.determinant(), 1.0, 1e-12);
    const SO3 p = projectToSO3(r180);
    EXPECT_LT((p.matrix() - r180).cwiseAbs().maxCoeff(), 1e-9);
  }
  {  // ε-perturbations of the failing family (the old code returned the
     // wrong rotation in 55/200 trials at ε = 1e−13).
    std::mt19937_64 rng(706);
    std::uniform_real_distribution<double> u(-1e-13, 1e-13);
    for (int i = 0; i < 200; ++i) {
      Eigen::Matrix3d m = Eigen::Vector3d(3, -1, -1).asDiagonal();
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) m(a, b) += u(rng);
      }
      const SO3 p = projectToSO3(m);
      EXPECT_NEAR((p.matrix().transpose() * m).trace(), 5.0, 1e-6);
    }
  }
}

// ---- doc 05 §5 rows 2–4: recovery on synthetic graphs ----

// Chain 0..n−1 plus loop closures, measurements EXACTLY consistent with
// random ground-truth poses. Returns {graph with unit-noise edges, truth}.
template <typename G, typename TangentSampler>
std::pair<FactorGraph, Values> exactGraph(std::mt19937_64& rng, int n, TangentSampler sample) {
  Values truth;
  for (Key k = 0; k < static_cast<Key>(n); ++k) truth.insert(k, G::exp(sample(rng)));
  FactorGraph g;
  const auto add = [&](Key i, Key j) {
    const G z = truth.at<G>(i).inverse() * truth.at<G>(j);
    g.emplace<BetweenFactor<G>>(i, j, z, randomNoise(rng, G::kDof));
  };
  for (Key k = 0; k + 1 < static_cast<Key>(n); ++k) add(k, k + 1);
  std::uniform_int_distribution<int> pick(0, n - 1);
  for (int c = 0; c < n / 3; ++c) {
    const int i = pick(rng);
    const int j = pick(rng);
    if (i != j) add(std::min(i, j), std::max(i, j));
  }
  // Edges INTO the anchor: the j==anchor assembly branches are otherwise
  // never exercised (M6 exit review: two mutants there survived the suite;
  // cube/torus really contain such edges).
  add(1, 0);
  add(static_cast<Key>(n - 1), 0);
  return {std::move(g), std::move(truth)};
}

TEST(ChordalInit, ExactRecovery3d) {  // row 2
  std::mt19937_64 rng(710);
  const auto sample = [](std::mt19937_64& r) { return randomSe3Tangent(r, -2, 2); };
  for (int trial = 0; trial < 10; ++trial) {
    auto [g, truth] = exactGraph<SE3>(rng, 25, sample);
    const Values est = init::chordalInit<SE3>(g, 0, truth.at<SE3>(0));
    EXPECT_EQ(est.size(), truth.size());
    // Noise-free measurements ⇒ exact recovery up to numerics; the anchor
    // transport must reproduce truth's gauge exactly.
    for (Key k = 0; k < 25; ++k) {
      const auto delta = truth.at<SE3>(k).local(est.at<SE3>(k));
      EXPECT_LT(delta.norm(), 1e-8) << "pose " << k;
    }
    EXPECT_LT(g.chi2(est), 1e-14);
  }
}

TEST(ChordalInit, ExactRecovery2d) {  // row 2, 2D
  std::mt19937_64 rng(711);
  const auto sample = [](std::mt19937_64& r) { return randomSe2Tangent(r, -3, 3); };
  for (int trial = 0; trial < 10; ++trial) {
    auto [g, truth] = exactGraph<SE2>(rng, 25, sample);
    const Values est = init::chordalInit<SE2>(g, 0, truth.at<SE2>(0));
    for (Key k = 0; k < 25; ++k) {
      const auto delta = truth.at<SE2>(k).local(est.at<SE2>(k));
      EXPECT_LT(delta.norm(), 1e-8) << "pose " << k;
    }
    EXPECT_LT(g.chi2(est), 1e-14);
  }
}

// Row 3 for real (M6 exit review: the first version of this test had NO
// noise and no odometry comparison — it was row 2 in disguise): noisy
// measurements, chordal-vs-odometry initial χ², GN converges from chordal.
TEST(ChordalInit, NoisyRecoveryBeatsOdometryAndConverges) {  // row 3
  std::mt19937_64 rng(712);
  constexpr int n = 40;
  Values truth;
  for (Key k = 0; k < n; ++k) truth.insert(k, SE3::exp(randomSe3Tangent(rng, -2, 2)));
  std::uniform_real_distribution<double> noise(-0.15, 0.15);
  const auto noisyZ = [&](Key i, Key j) {
    Eigen::Matrix<double, 6, 1> delta;
    for (int a = 0; a < 6; ++a) delta(a) = noise(rng);
    return truth.at<SE3>(i).inverse() * truth.at<SE3>(j) * SE3::exp(delta);
  };
  FactorGraph g;
  std::vector<SE3> chain;  // the noisy chain measurements, for odometry init
  for (Key k = 0; k + 1 < n; ++k) {
    const SE3 z = noisyZ(k, k + 1);
    chain.push_back(z);
    g.emplace<BetweenFactor<SE3>>(k, k + 1, z, randomNoise(rng, 6));
  }
  std::uniform_int_distribution<int> pick(0, n - 1);
  for (int c = 0; c < n / 2; ++c) {
    const int i = pick(rng);
    const int j = pick(rng);
    if (i != j) {
      g.emplace<BetweenFactor<SE3>>(std::min(i, j), std::max(i, j),
                                    noisyZ(std::min(i, j), std::max(i, j)), randomNoise(rng, 6));
    }
  }
  // Odometry init: compose the noisy chain from the anchor (what the g2o
  // vertices of a real dataset carry).
  Values odo;
  odo.insert(0, truth.at<SE3>(0));
  for (Key k = 1; k < n; ++k) {
    odo.insert(k, odo.at<SE3>(k - 1) * chain[static_cast<std::size_t>(k - 1)]);
  }
  const Values chordal = init::chordalInit<SE3>(g, 0, truth.at<SE3>(0));
  const double chi2Odo = g.chi2(odo);
  const double chi2Chordal = g.chi2(chordal);
  EXPECT_LT(chi2Chordal, 0.5 * chi2Odo) << "chordal " << chi2Chordal << " vs odo " << chi2Odo;

  auto pg = io::PoseGraphT<SE3>{std::move(g), chordal};
  io::anchorFirstPose(pg);
  const auto res = GaussNewtonT<>(SolverParams{}).optimize(pg.graph, pg.initial);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_LT(res.chi2, chi2Chordal);
}

TEST(ChordalInit, FailsClosed) {  // row 4 + contract throws
  {                               // disconnected graph: two components
    std::mt19937_64 rng(713);
    FactorGraph g;
    g.emplace<BetweenFactor<SE3>>(0, 1, SE3::exp(randomSe3Tangent(rng, -1, 1)),
                                  randomNoise(rng, 6));
    g.emplace<BetweenFactor<SE3>>(2, 3, SE3::exp(randomSe3Tangent(rng, -1, 1)),
                                  randomNoise(rng, 6));
    EXPECT_THROW(init::chordalInit<SE3>(g, 0, SE3()), std::runtime_error);
  }
  {  // no between factors
    FactorGraph g;
    EXPECT_THROW(init::chordalInit<SE3>(g, 0, SE3()), std::runtime_error);
  }
  {  // anchor not in the edge set
    std::mt19937_64 rng(714);
    FactorGraph g;
    g.emplace<BetweenFactor<SE3>>(1, 2, SE3::exp(randomSe3Tangent(rng, -1, 1)),
                                  randomNoise(rng, 6));
    EXPECT_THROW(init::chordalInit<SE3>(g, 0, SE3()), std::runtime_error);
  }
}

}  // namespace
}  // namespace sparsam
