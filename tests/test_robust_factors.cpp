#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/nonlinear/solvers.hpp"
#include "sparsam/slam/between_factor.hpp"
#include "sparsam/slam/prior_factor.hpp"
#include "sparsam/slam/robust_kernel.hpp"

// The Factor kernel seam (docs/design/07 §§1–2, doc 06 §7 rows 3 and 7).
// Gate note (row 7, as amended in doc 06): IRLS FREEZES w at the
// linearization point, so the correct gate is (a) the unscaled Jacobians —
// already gated for every factor type — plus (b) the exact scaling identity
// below. Gating the unfrozen derivative would test a Jacobian IRLS
// deliberately does not use.

namespace sparsam {
namespace {

using testing::randomNoise;
using testing::randomSe2Tangent;

// linearize(kernel) must equal √w(‖r̃‖) · linearize(no kernel) EXACTLY —
// the (6.4) scaling is the only thing the kernel changes.
TEST(RobustFactors, ScalingIdentity) {  // row 7 (b)
  std::mt19937_64 rng(810);
  for (int trial = 0; trial < 100; ++trial) {
    BetweenFactor<SE2> f(0, 1, SE2::exp(randomSe2Tangent(rng, -2, 2)), randomNoise(rng, 3));
    Values v;
    v.insert(0, SE2::exp(randomSe2Tangent(rng, -2, 2)));
    v.insert(1, SE2::exp(randomSe2Tangent(rng, -2, 2)));

    Eigen::VectorXd rPlain;
    std::vector<Eigen::MatrixXd> jPlain;
    f.linearize(v, rPlain, jPlain);

    const auto kernel = std::make_shared<const Huber>(1.0);
    f.setKernel(kernel);
    Eigen::VectorXd rRobust;
    std::vector<Eigen::MatrixXd> jRobust;
    f.linearize(v, rRobust, jRobust);

    const double s = std::sqrt(kernel->weight(rPlain.norm()));
    EXPECT_LT((rRobust - s * rPlain).cwiseAbs().maxCoeff(), 1e-15);
    for (std::size_t i = 0; i < jPlain.size(); ++i) {
      EXPECT_LT((jRobust[i] - s * jPlain[i]).cwiseAbs().maxCoeff(), 1e-15);
    }

    // Detach restores plain behavior exactly (the mutator round-trip).
    f.setKernel(nullptr);
    Eigen::VectorXd rBack;
    std::vector<Eigen::MatrixXd> jBack;
    f.linearize(v, rBack, jBack);
    EXPECT_EQ(rBack, rPlain);
  }
}

TEST(RobustFactors, CostSemantics) {  // design 07 §2
  std::mt19937_64 rng(811);
  BetweenFactor<SE2> f(0, 1, SE2(), randomNoise(rng, 3));
  Values v;
  v.insert(0, SE2());
  v.insert(1, SE2::exp(randomSe2Tangent(rng, -1, 1)));
  // No kernel: cost == chi2 bitwise.
  EXPECT_EQ(f.cost(v), f.chi2(v));
  // With kernel: cost = ρ(√chi2), chi2 stays RAW (kernel-blind).
  const double rawChi2 = f.chi2(v);
  const auto kernel = std::make_shared<const Huber>(0.1);  // force the tail
  f.setKernel(kernel);
  EXPECT_EQ(f.chi2(v), rawChi2);
  EXPECT_DOUBLE_EQ(f.cost(v), kernel->rho(std::sqrt(rawChi2)));
  EXPECT_LT(f.cost(v), rawChi2);  // Huber tail is sub-quadratic
}

// Test-local vector prior: r = x − z, J = I (the doc 06 §7 row-3 scalar toy,
// lifted to the Vector2d manifold the Values container supports).
class Vec2Prior : public Factor {
 public:
  Vec2Prior(Key k, const Eigen::Vector2d& z, SharedNoise noise)
      : Factor({k}, std::move(noise)), z_(z) {}
  Eigen::VectorXd evaluate(const Values& v,
                           std::vector<Eigen::MatrixXd>* jacobians) const override {
    if (jacobians != nullptr) {
      jacobians->resize(1);
      (*jacobians)[0] = Eigen::Matrix2d::Identity();
    }
    return v.at<Eigen::Vector2d>(keys_[0]) - z_;
  }

 private:
  Eigen::Vector2d z_;
};

TEST(RobustFactors, IrlsFixedPointBeatsOutlier) {  // doc 06 §7 row 3
  // Five inlier measurements around the origin + one gross outlier. Under
  // Huber, the solution must satisfy the weighted-mean fixed point
  // x* = Σ wᵢ zᵢ / Σ wᵢ with wᵢ = w(‖x* − zᵢ‖) — and sit near the inliers,
  // not at the vanilla mean (≈ (3.32, 0)) the outlier would drag it to.
  const std::vector<Eigen::Vector2d> z = {{0, 0},   {0.1, 0},  {-0.1, 0},
                                          {0, 0.1}, {0, -0.1}, {20, 0}};
  const auto kernel = std::make_shared<const Huber>(1.0);
  FactorGraph g;
  for (std::size_t i = 0; i < z.size(); ++i) {
    g.emplace<Vec2Prior>(0, z[i], GaussianNoise::Sigmas(Eigen::Vector2d(1, 1)));
    g.factors()[i]->setKernel(kernel);
  }
  Values init;
  init.insert(0, Eigen::Vector2d(3.32, 0.0));  // start AT the vanilla mean

  const auto res = LevenbergMarquardt().optimize(g, init);
  EXPECT_TRUE(res.converged) << res.message;
  const Eigen::Vector2d x = res.values.at<Eigen::Vector2d>(0);

  // Fixed-point self-consistency (doc 06 (6.3) stationarity).
  Eigen::Vector2d num = Eigen::Vector2d::Zero();
  double den = 0.0;
  for (const auto& zi : z) {
    const double w = kernel->weight((x - zi).norm());
    num += w * zi;
    den += w;
  }
  EXPECT_LT((x - num / den).norm(), 1e-8);
  // Robustness: pulled to the inlier cluster, not the contaminated mean.
  EXPECT_LT(x.x(), 0.5);
  // And the records tell both stories (design 07 §2): F < raw χ².
  EXPECT_LT(res.cost, res.chi2);
  EXPECT_NEAR(res.cost, g.cost(res.values), 1e-12 * res.cost);
  EXPECT_NEAR(res.chi2, g.chi2(res.values), 1e-12 * res.chi2);
}

TEST(RobustFactors, KernelFreeSolverRecordsAgree) {  // no-kernel invariant
  std::mt19937_64 rng(812);
  FactorGraph g;
  g.emplace<PriorFactor<SE2>>(0, SE2(), randomNoise(rng, 3));
  g.emplace<BetweenFactor<SE2>>(0, 1, SE2::exp(randomSe2Tangent(rng, -1, 1)), randomNoise(rng, 3));
  Values v;
  v.insert(0, SE2::exp(randomSe2Tangent(rng, -1, 1)));
  v.insert(1, SE2::exp(randomSe2Tangent(rng, -1, 1)));
  for (const auto res : {GaussNewton().optimize(g, v), LevenbergMarquardt().optimize(g, v)}) {
    EXPECT_EQ(res.cost, res.chi2);
    for (const auto& rec : res.history) EXPECT_EQ(rec.cost, rec.chi2);
  }
}

}  // namespace
}  // namespace sparsam
