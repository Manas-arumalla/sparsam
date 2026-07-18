#include <gtest/gtest.h>

#include <algorithm>

#include "factor_gate.hpp"
#include "sparsam/nonlinear/solvers.hpp"
#include "toy_problems.hpp"

// Contract: docs/math/03 §5 (amended at M3 exit). Pinned
// values are portable: the toy generator is deterministic across compilers
// and standard libraries (see toy_problems.hpp header).

namespace sparsam {
namespace {

using testing::gaugeFreeLoop;
using testing::hardInitLoop;
using testing::makeChain1D;
using testing::noiselessLoop;
using testing::noisyLoop;

// Shared history/bookkeeping invariants (doc 03 §4/§5 item 6), both solvers:
// row 0 is the initial state; accepted rows are non-increasing; rejected rows
// must NOT show a chi2 decrease (a decreasing candidate must be accepted —
// kills acceptance-threshold mutants); iterations == history.back().iteration.
void expectHistoryInvariants(const SolverResult& res, bool isLm) {
  ASSERT_FALSE(res.history.empty());
  EXPECT_EQ(res.history.front().iteration, 0);
  EXPECT_EQ(res.iterations, res.history.back().iteration);
  double lastAccepted = res.history.front().chi2;
  for (std::size_t i = 1; i < res.history.size(); ++i) {
    const auto& rec = res.history[i];
    if (isLm) {
      EXPECT_GT(rec.lambda, 0.0);
    }
    if (rec.accepted) {
      EXPECT_LE(rec.chi2, lastAccepted * (1.0 + 1e-12));
      lastAccepted = rec.chi2;
    } else {
      EXPECT_GE(rec.chi2, lastAccepted * (1.0 - 1e-12));
    }
  }
}

TEST(GaussNewton, ConvergesOnNoiselessLoop) {  // item 1
  const auto toy = noiselessLoop();
  const auto res = GaussNewton().optimize(toy.graph, toy.initial);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_LT(res.chi2, 1e-16);
  EXPECT_LE(res.iterations, 10);
  expectHistoryInvariants(res, false);
}

TEST(LevenbergMarquardt, ConvergesOnNoiselessLoop) {  // item 2
  const auto toy = noiselessLoop();
  const auto res = LevenbergMarquardt().optimize(toy.graph, toy.initial);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_LT(res.chi2, 1e-16);
  EXPECT_LE(res.iterations, 15);  // damping costs a few early steps vs GN (doc 03 §5)
  expectHistoryInvariants(res, true);
}

TEST(Solvers, AgreeOnNoisyProblem) {  // item 3
  const auto toy = noisyLoop();
  const auto gn = GaussNewton().optimize(toy.graph, toy.initial);
  const auto lm = LevenbergMarquardt().optimize(toy.graph, toy.initial);
  ASSERT_TRUE(gn.converged) << gn.message;  // via the §3.3 plateau rule at the χ² floor
  ASSERT_TRUE(lm.converged) << lm.message;
  EXPECT_NEAR(gn.chi2, lm.chi2, 1e-6 * gn.chi2);
  // Pinned regression (deterministic generator — portable): measured value
  // plus a dof-scale sanity band. dof = 204 measurements − 180 states = 24.
  EXPECT_NEAR(lm.chi2, 8.2296, 0.01);
  EXPECT_GT(lm.chi2 / 24.0, 0.1);
  EXPECT_LT(lm.chi2 / 24.0, 3.0);
}

TEST(LevenbergMarquardt, RecoversWhereGaussNewtonDiverges) {  // item 4
  // Pinned instance from the deterministic seed scan (kHardInitSeed):
  // 30-pose loop, noiseless measurements, catastrophic init (σ_t = 1.5 m,
  // σ_R = 2.5 rad). GN's first undamped step overshoots and χ² explodes.
  SolverParams p;
  p.maxIterations = 50;
  const auto toy = hardInitLoop();
  const auto gn = GaussNewton(p).optimize(toy.graph, toy.initial);
  const auto lm = LevenbergMarquardt(p).optimize(toy.graph, toy.initial);
  EXPECT_FALSE(gn.converged);
  EXPECT_FALSE(gn.history.back().accepted);  // divergence recorded as-is
  EXPECT_TRUE(lm.converged) << lm.message;
  EXPECT_LT(lm.chi2, 1e-12);
  EXPECT_LE(lm.iterations, 40);
  EXPECT_GT(gn.chi2, 1e6);  // catastrophic magnitude, not vacuous vs lm.chi2~1e-22
  expectHistoryInvariants(gn, false);
  expectHistoryInvariants(lm, true);
}

TEST(Solvers, GaugeSingularGraphFailsExplicitly) {  // item 5
  // No prior: H has the 3-dim SE(2) gauge null space. GN must fail explicitly
  // (Cholesky failure or divergence); LM's damping regularizes and converges.
  const auto toy = gaugeFreeLoop();
  const auto gn = GaussNewton().optimize(toy.graph, toy.initial);
  EXPECT_FALSE(gn.converged);
  const auto lm = LevenbergMarquardt().optimize(toy.graph, toy.initial);
  EXPECT_TRUE(lm.converged) << lm.message;
  EXPECT_LT(lm.chi2, 1e-16);
}

TEST(LevenbergMarquardt, IterationInvariants) {  // item 6
  const auto toy = testing::makePoseLoop2D(40, 0.05, 0.02, 0.4, 0.3, 14);
  const auto res = LevenbergMarquardt().optimize(toy.graph, toy.initial);
  ASSERT_TRUE(res.converged) << res.message;
  expectHistoryInvariants(res, true);
}

TEST(LevenbergMarquardt, NielsenUpdateExactValues) {  // item 6b (mutation kill)
  // Direct unit test of the λ-shrink polynomial max(1/3, 1−(2ρ−1)³): the M3
  // review's mutation probe showed exponent/threshold mutants survive every
  // end-to-end toy, so the map is pinned pointwise.
  EXPECT_DOUBLE_EQ(nielsenShrinkFactor(1.0), 1.0 / 3.0);
  EXPECT_DOUBLE_EQ(nielsenShrinkFactor(0.5), 1.0);            // 1 − 0³
  EXPECT_NEAR(nielsenShrinkFactor(0.9), 1.0 - 0.512, 1e-15);  // 1 − 0.8³
  EXPECT_NEAR(nielsenShrinkFactor(0.1), 1.0 + 0.512, 1e-15);  // low gain → λ grows
  EXPECT_DOUBLE_EQ(nielsenShrinkFactor(2.0), 1.0 / 3.0);      // floor binds for ρ ≥ ~0.92
}

TEST(GaussNewton, OneStepOnLinearChain) {  // item 7: quadratic-rate witness
  // The 1D chain is exactly linear, so the first GN step is the exact
  // minimizer; the second confirms via step tolerance (doc 03 §1).
  const auto toy = makeChain1D(50, 0.0, 0.5, 21);
  const auto res = GaussNewton().optimize(toy.graph, toy.initial);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_LE(res.iterations, 2);
  EXPECT_LT(res.chi2, 1e-20);
}

TEST(Chain1D, FactorsPassTheGate) {  // every factor registers (the dependency policy)
  std::mt19937_64 rng(408);
  for (int i = 0; i < 200; ++i) {
    Values v;
    v.insert(0, Vector1d(testing::randomVector<1>(rng)));
    v.insert(1, Vector1d(testing::randomVector<1>(rng)));
    const testing::Prior1D prior(0, 0.3, testing::randomNoise(rng, 1));
    const testing::Between1D between(0, 1, 1.1, testing::randomNoise(rng, 1));
    testing::expectFactorGate(prior, v);
    testing::expectFactorGate(between, v);
  }
}

}  // namespace
}  // namespace sparsam
