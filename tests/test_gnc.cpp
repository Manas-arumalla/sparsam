#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/nonlinear/gnc.hpp"
#include "sparsam/slam/between_factor.hpp"
#include "sparsam/slam/prior_factor.hpp"

// GNC contract: docs/math/06 §7 rows 8–9 on a synthetic contaminated
// loop-closure chain with a KNOWN outlier set (fixed seeds). The classifier
// is finalWeights thresholded at ½; c is fixed a priori at the 3-dof 95%
// χ² quantile (c² = 7.815) — never tuned (doc 06 §2).

namespace sparsam {
namespace {

using testing::randomNoise;

constexpr double kC = 2.7955321496988927;  // √7.815, 3-dof 95% quantile
constexpr double kSigma = 0.02;            // measurement noise, all edges

struct Contaminated {
  FactorGraph graph;
  Values odometryInit;
  std::vector<std::size_t> closureIndices;  // indices into graph.factors()
  std::vector<bool> isOutlier;              // parallel to closureIndices
  FactorGraph inlierGraph;                  // same problem minus the outliers
};

// Chain of n poses with noisy odometry, nTrue genuine closures, nFalse
// random false closures (measurement drawn uniform — Sünderhauf 'random'
// pattern). Outlier noise models COPY the inlier ones (an outlier must not
// be detectable by its Ω — doc design 07 §5).
Contaminated makeChain(std::mt19937_64& rng, int n, int nTrue, int nFalse) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const auto noiseDelta = [&] {
    return Eigen::Vector3d(kSigma * u(rng), kSigma * u(rng), kSigma * u(rng));
  };
  Values truth;
  for (Key k = 0; k < static_cast<Key>(n); ++k) {
    truth.insert(k, SE2::exp(Eigen::Vector3d(1.0 * u(rng), 1.0 * u(rng), 0.8 * u(rng))));
  }
  const SharedNoise noise = GaussianNoise::Sigmas(Eigen::Vector3d(kSigma, kSigma, kSigma));

  Contaminated out;
  const auto addMeasured = [&](Key i, Key j, const SE2& z, FactorGraph& g) {
    g.emplace<BetweenFactor<SE2>>(i, j, z, noise);
  };
  // Anchor prior — NEVER robustified (doc 06 §5).
  out.graph.emplace<PriorFactor<SE2>>(0, truth.at<SE2>(0),
                                      GaussianNoise::Sigmas(Eigen::Vector3d(1e-3, 1e-3, 1e-3)));
  out.inlierGraph.emplace<PriorFactor<SE2>>(
      0, truth.at<SE2>(0), GaussianNoise::Sigmas(Eigen::Vector3d(1e-3, 1e-3, 1e-3)));

  std::vector<SE2> chain;
  for (Key k = 0; k + 1 < static_cast<Key>(n); ++k) {
    const SE2 z = truth.at<SE2>(k).inverse() * truth.at<SE2>(k + 1) * SE2::exp(noiseDelta());
    chain.push_back(z);
    addMeasured(k, k + 1, z, out.graph);
    addMeasured(k, k + 1, z, out.inlierGraph);
  }
  std::uniform_int_distribution<int> pick(0, n - 1);
  const auto randomPair = [&] {
    int i = pick(rng), j = pick(rng);
    while (std::abs(i - j) < 2) j = pick(rng);
    return std::make_pair(std::min(i, j), std::max(i, j));
  };
  for (int t = 0; t < nTrue; ++t) {
    const auto [i, j] = randomPair();
    const SE2 z = truth.at<SE2>(i).inverse() * truth.at<SE2>(j) * SE2::exp(noiseDelta());
    out.closureIndices.push_back(out.graph.size());
    out.isOutlier.push_back(false);
    addMeasured(i, j, z, out.graph);
    addMeasured(i, j, z, out.inlierGraph);
  }
  for (int t = 0; t < nFalse; ++t) {
    const auto [i, j] = randomPair();
    const SE2 z = SE2::exp(Eigen::Vector3d(3.0 * u(rng), 3.0 * u(rng), 3.0 * u(rng)));
    out.closureIndices.push_back(out.graph.size());
    out.isOutlier.push_back(true);
    addMeasured(i, j, z, out.graph);  // outliers only in the contaminated graph
  }
  // Odometry init: compose the noisy chain (what a dataset's vertices carry).
  out.odometryInit.insert(0, truth.at<SE2>(0));
  for (Key k = 1; k < static_cast<Key>(n); ++k) {
    out.odometryInit.insert(k, out.odometryInit.at<SE2>(k - 1) * chain[k - 1]);
  }
  return out;
}

int classificationErrors(const GncResult& res, const std::vector<bool>& isOutlier) {
  int errors = 0;
  for (std::size_t k = 0; k < isOutlier.size(); ++k) {
    const bool classifiedOutlier = res.finalWeights[k] < 0.5;
    if (classifiedOutlier != isOutlier[k]) ++errors;
  }
  return errors;
}

TEST(Gnc, TlsRecoversExactInlierSet) {  // doc 06 §7 row 8
  std::mt19937_64 rng(901);
  auto problem = makeChain(rng, 30, 8, 8);

  GncParams p;
  p.kernel = GncKernelType::Tls;
  p.c = kC;
  const auto res = Gnc(p).optimize(problem.graph, problem.odometryInit, problem.closureIndices);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_EQ(classificationErrors(res, problem.isOutlier), 0);

  // Quality: χ² over the TRUE inlier problem at GNC's solution matches the
  // outlier-free reference solve (doc 06 §7 row 8 criterion).
  const auto ref = LevenbergMarquardt().optimize(problem.inlierGraph, problem.odometryInit);
  ASSERT_TRUE(ref.converged) << ref.message;
  const double chi2AtGnc = problem.inlierGraph.chi2(res.values);
  EXPECT_NEAR(chi2AtGnc, ref.chi2, 1e-6 * std::max(1.0, ref.chi2));
  // The graph must be left kernel-free (the Detach guard).
  EXPECT_FALSE(problem.graph.hasKernels());
}

TEST(Gnc, GmRecoversInlierSetToo) {  // row 8, GM variant
  std::mt19937_64 rng(902);
  auto problem = makeChain(rng, 30, 8, 8);
  GncParams p;
  p.kernel = GncKernelType::GemanMcClure;
  p.c = kC;
  const auto res = Gnc(p).optimize(problem.graph, problem.odometryInit, problem.closureIndices);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_EQ(classificationErrors(res, problem.isOutlier), 0);
}

TEST(Gnc, TlsDegradationBattery) {  // doc 06 §7 row 9
  // 6 true closures; false count swept so outlier ratios cover 10–70%.
  // GNC must classify exactly at every ratio; vanilla LS must be visibly
  // corrupted at high contamination (the full curves are the bench's job).
  const int nTrue = 6;
  const int falseCounts[] = {1, 3, 6, 14};  // 14/(14+6) = 70%
  int seed = 910;
  for (const int nFalse : falseCounts) {
    std::mt19937_64 rng(seed++);
    auto problem = makeChain(rng, 30, nTrue, nFalse);
    GncParams p;
    p.kernel = GncKernelType::Tls;
    p.c = kC;
    const auto res = Gnc(p).optimize(problem.graph, problem.odometryInit, problem.closureIndices);
    EXPECT_TRUE(res.converged) << "nFalse=" << nFalse << ": " << res.message;
    EXPECT_EQ(classificationErrors(res, problem.isOutlier), 0) << "nFalse=" << nFalse;

    const auto vanilla = LevenbergMarquardt().optimize(problem.graph, problem.odometryInit);
    const double gncTrueChi2 = problem.inlierGraph.chi2(res.values);
    const double vanillaTrueChi2 = problem.inlierGraph.chi2(vanilla.values);
    if (nFalse >= 6) {  // ≥50%: vanilla must be visibly dragged off the inliers
      EXPECT_GT(vanillaTrueChi2, 10.0 * gncTrueChi2) << "nFalse=" << nFalse;
    }
  }
}

TEST(Gnc, OutlierFreeDegeneratesToPlainSolve) {  // doc 06 §4.2 / design 07 §3
  std::mt19937_64 rng(903);
  auto problem = makeChain(rng, 20, 5, 0);
  GncParams p;
  p.kernel = GncKernelType::Tls;
  p.c = 1e6;  // every residual far inside the inlier band
  const auto res = Gnc(p).optimize(problem.graph, problem.odometryInit, problem.closureIndices);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_NE(res.message.find("single plain solve"), std::string::npos) << res.message;
  for (const double w : res.finalWeights) EXPECT_EQ(w, 1.0);
}

TEST(Gnc, FailsClosed) {
  std::mt19937_64 rng(904);
  auto problem = makeChain(rng, 10, 2, 1);
  GncParams p;
  p.c = kC;
  {  // empty indices
    EXPECT_THROW(Gnc(p).optimize(problem.graph, problem.odometryInit, {}), std::invalid_argument);
  }
  {  // out of range
    EXPECT_THROW(Gnc(p).optimize(problem.graph, problem.odometryInit, {problem.graph.size()}),
                 std::out_of_range);
  }
  {  // duplicate index
    const auto idx = problem.closureIndices[0];
    EXPECT_THROW(Gnc(p).optimize(problem.graph, problem.odometryInit, {idx, idx}),
                 std::invalid_argument);
  }
  {  // factor already carries a kernel
    problem.graph.factors()[problem.closureIndices[0]]->setKernel(
        std::make_shared<const Huber>(1.0));
    EXPECT_THROW(Gnc(p).optimize(problem.graph, problem.odometryInit, problem.closureIndices),
                 std::invalid_argument);
    problem.graph.factors()[problem.closureIndices[0]]->setKernel(nullptr);
  }
  {  // bad params
    GncParams bad;
    bad.c = 0.0;
    EXPECT_THROW(Gnc{bad}, std::invalid_argument);
    GncParams bad2;
    bad2.muFactor = 1.0;
    EXPECT_THROW(Gnc{bad2}, std::invalid_argument);
  }
}

}  // namespace
}  // namespace sparsam
