#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/LU>  // test-only reference for the whitening check
#include <numbers>
#include <random>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/slam/between_factor.hpp"
#include "sparsam/slam/prior_factor.hpp"

// Contract: docs/math/02 §7 items 1, 2, 4, 5, 6.

namespace sparsam {
namespace {

using testing::expectFactorGate;
using testing::expectGradientConsistency;
using testing::randomNoise;  // mixes diagonal AND correlated models (gate coverage)
using testing::randomSe2Tangent;

constexpr int kGateSamples = 500;  // doc 02 §7 item 1

TEST(FactorGate, PriorFactorSE2) {  // item 1
  std::mt19937_64 rng(401);
  for (int i = 0; i < kGateSamples; ++i) {
    const PriorFactor<SE2> f(7, SE2::exp(randomSe2Tangent(rng, -3, 3)), randomNoise(rng, 3));
    Values v;
    v.insert(7, SE2::exp(randomSe2Tangent(rng, -3, 3)));
    expectFactorGate(f, v);
  }
}

TEST(FactorGate, BetweenFactorSE2) {  // item 1
  std::mt19937_64 rng(402);
  for (int i = 0; i < kGateSamples; ++i) {
    const BetweenFactor<SE2> f(0, 1, SE2::exp(randomSe2Tangent(rng, -3, 3)), randomNoise(rng, 3));
    Values v;
    v.insert(0, SE2::exp(randomSe2Tangent(rng, -3, 3)));
    v.insert(1, SE2::exp(randomSe2Tangent(rng, -3, 3)));
    expectFactorGate(f, v);
  }
}

// Independent semantic anchors for Sigmas and SqrtInformation: every other
// test is invariant under a consistent W ↦ W⁻¹ substitution (M2 review probe),
// so the definitions are pinned here with hand-computed values.
TEST(NoiseModel, SigmasAndSqrtInformationSemanticsAnchored) {
  const SharedNoise sig = GaussianNoise::Sigmas(Eigen::Vector2d(0.5, 4.0));
  const Eigen::Vector2d r(1.0, 2.0);
  EXPECT_NEAR(sig->whiten(r)(0), 1.0 / 0.5, 1e-14);  // r_i / σ_i, NOT r_i·σ_i
  EXPECT_NEAR(sig->whiten(r)(1), 2.0 / 4.0, 1e-14);
  EXPECT_NEAR(sig->whiten(r).squaredNorm(), 1.0 / 0.25 + 4.0 / 16.0, 1e-12);

  Eigen::MatrixXd w(2, 2);
  w << 2.0, 0.0, 1.0, 3.0;  // deliberately non-symmetric lower-triangular
  const SharedNoise sqi = GaussianNoise::SqrtInformation(w);
  EXPECT_MATRIX_NEAR(sqi->whiten(r), (w * r).eval(), 1e-14);
  Eigen::MatrixXd j(2, 3);
  j << 1, 2, 3, 4, 5, 6;
  EXPECT_MATRIX_NEAR(sqi->whitenJacobian(j), (w * j).eval(), 1e-14);  // W·J, not Wᵀ·J
}

TEST(NoiseModel, WhiteningMatchesMahalanobis) {  // item 2
  std::mt19937_64 rng(403);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 6);
    Eigen::MatrixXd m(n, n);
    for (int i = 0; i < n * n; ++i) m(i / n, i % n) = u(rng);
    const Eigen::MatrixXd cov = m * m.transpose() + Eigen::MatrixXd::Identity(n, n);
    const SharedNoise noise = GaussianNoise::Covariance(cov);
    Eigen::VectorXd r(n);
    for (int i = 0; i < n; ++i) r(i) = u(rng);
    const double whitened = noise->whiten(r).squaredNorm();
    const double mahalanobis = r.dot(cov.fullPivLu().solve(r));  // test-only reference
    EXPECT_NEAR(whitened, mahalanobis, 1e-10 * std::max(1.0, mahalanobis));
  }
}

// Item 4: (H, b) from FactorGraph::linearizeDense vs an independent hand
// assembly with explicit index arithmetic, on a 3-pose chain with a loop.
TEST(FactorGraph, DenseAssemblyMatchesHandAssembly) {
  std::mt19937_64 rng(404);
  Values v;
  for (Key k = 0; k < 3; ++k) v.insert(k, SE2::exp(randomSe2Tangent(rng, -2, 2)));

  FactorGraph g;
  g.emplace<PriorFactor<SE2>>(0, SE2(), randomNoise(rng, 3));
  g.emplace<BetweenFactor<SE2>>(0, 1, SE2::exp(randomSe2Tangent(rng, -1, 1)), randomNoise(rng, 3));
  g.emplace<BetweenFactor<SE2>>(1, 2, SE2::exp(randomSe2Tangent(rng, -1, 1)), randomNoise(rng, 3));
  g.emplace<BetweenFactor<SE2>>(0, 2, SE2::exp(randomSe2Tangent(rng, -1, 1)), randomNoise(rng, 3));

  Eigen::MatrixXd h;
  Eigen::VectorXd b;
  g.linearizeDense(v, h, b);

  // Hand assembly: keys 0,1,2 → offsets 0,3,6; scatter per doc 02 (2.6).
  Eigen::MatrixXd hRef = Eigen::MatrixXd::Zero(9, 9);
  Eigen::VectorXd bRef = Eigen::VectorXd::Zero(9);
  Eigen::VectorXd r;
  std::vector<Eigen::MatrixXd> jac;
  for (const auto& f : g.factors()) {
    f->linearize(v, r, jac);
    for (std::size_t i = 0; i < f->keys().size(); ++i) {
      const int oi = static_cast<int>(f->keys()[i]) * 3;
      bRef.segment<3>(oi) -= jac[i].transpose() * r;
      for (std::size_t j = 0; j < f->keys().size(); ++j) {
        const int oj = static_cast<int>(f->keys()[j]) * 3;
        hRef.block<3, 3>(oi, oj) += jac[i].transpose() * jac[j];
      }
    }
  }
  EXPECT_MATRIX_NEAR(h, hRef, 1e-14);
  EXPECT_MATRIX_NEAR(b, bRef, 1e-14);
  EXPECT_MATRIX_NEAR(h, h.transpose().eval(), 1e-14);  // H symmetric

  // Structural zeros would be absent here (all pairs connected); check a graph
  // WITHOUT the 0-2 loop has zero off-diagonal block between 0 and 2.
  FactorGraph chain;
  chain.emplace<PriorFactor<SE2>>(0, SE2(), randomNoise(rng, 3));
  chain.emplace<BetweenFactor<SE2>>(0, 1, SE2(), randomNoise(rng, 3));
  chain.emplace<BetweenFactor<SE2>>(1, 2, SE2(), randomNoise(rng, 3));
  chain.linearizeDense(v, h, b);
  const bool zeroBlock = h.block(0, 6, 3, 3).isZero(0.0);
  EXPECT_TRUE(zeroBlock);
}

TEST(FactorGraph, GradientConsistency) {  // item 5 — sign/assembly anchor
  std::mt19937_64 rng(405);
  for (int trial = 0; trial < 20; ++trial) {
    Values v;
    for (Key k = 0; k < 4; ++k) v.insert(k, SE2::exp(randomSe2Tangent(rng, -2, 2)));
    FactorGraph g;
    g.emplace<PriorFactor<SE2>>(0, SE2::exp(randomSe2Tangent(rng, -1, 1)), randomNoise(rng, 3));
    for (Key k = 0; k + 1 < 4; ++k) {
      g.emplace<BetweenFactor<SE2>>(k, k + 1, SE2::exp(randomSe2Tangent(rng, -1, 1)),
                                    randomNoise(rng, 3));
    }
    g.emplace<BetweenFactor<SE2>>(0, 3, SE2::exp(randomSe2Tangent(rng, -1, 1)),
                                  randomNoise(rng, 3));
    expectGradientConsistency(g, v);
  }
}

TEST(FactorGraph, Chi2MatchesManualSum) {  // item 6
  std::mt19937_64 rng(406);
  Values v;
  v.insert(0, SE2::exp(randomSe2Tangent(rng, -2, 2)));
  v.insert(1, SE2::exp(randomSe2Tangent(rng, -2, 2)));
  const SharedNoise n0 = randomNoise(rng, 3);
  const SharedNoise n1 = randomNoise(rng, 3);
  FactorGraph g;
  g.emplace<PriorFactor<SE2>>(0, SE2(), n0);
  g.emplace<BetweenFactor<SE2>>(0, 1, SE2(), n1);
  // Manual = evaluate() + explicit W·r multiply — independent of the
  // chi2()/whitenedResidual() composition under test.
  double manual = 0.0;
  manual += (n0->sqrtInformation() * g.factors()[0]->evaluate(v, nullptr)).squaredNorm();
  manual += (n1->sqrtInformation() * g.factors()[1]->evaluate(v, nullptr)).squaredNorm();
  EXPECT_NEAR(g.chi2(v), manual, 1e-12 * std::max(1.0, manual));
}

}  // namespace
}  // namespace sparsam
