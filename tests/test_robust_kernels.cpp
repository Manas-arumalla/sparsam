#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "sparsam/slam/robust_kernel.hpp"

// Robust-kernel contract: docs/math/06 §7 rows 1–2 and 4–6. Every anchor is
// hand-computed in the UNHALVED convention (LS is ρ = e²) — these rows exist
// to pin the convention, the single place robust implementations silently
// diverge (doc 06 §0).

namespace sparsam {
namespace {

constexpr double kC = 2.0;  // threshold for all hand anchors

TEST(RobustKernels, HuberAnchors) {  // row 1
  const Huber k(kC);
  // Below c: quadratic. ρ(1) = 1, w = 1. At c exactly: ρ(2) = 4, w = 1.
  EXPECT_DOUBLE_EQ(k.rho(1.0), 1.0);
  EXPECT_DOUBLE_EQ(k.weight(1.0), 1.0);
  EXPECT_DOUBLE_EQ(k.rho(2.0), 4.0);
  EXPECT_DOUBLE_EQ(k.weight(2.0), 1.0);
  // Tail: ρ(3) = 2·2·3 − 4 = 8, w = 2/3. ρ(10) = 40 − 4 = 36, w = 0.2.
  EXPECT_DOUBLE_EQ(k.rho(3.0), 8.0);
  EXPECT_NEAR(k.weight(3.0), 2.0 / 3.0, 1e-15);
  EXPECT_DOUBLE_EQ(k.rho(10.0), 36.0);
  EXPECT_DOUBLE_EQ(k.weight(10.0), 0.2);
  // C¹ at the seam: ρ'(c⁻) = 2c = ρ'(c⁺) — check by symmetric difference.
  const double h = 1e-7;
  EXPECT_NEAR((k.rho(kC + h) - k.rho(kC - h)) / (2 * h), 2 * kC, 1e-6);
}

TEST(RobustKernels, CauchyAnchors) {  // row 1
  const Cauchy k(kC);
  // ρ(2) = 4·ln(1 + 4/4) = 4 ln 2; w(2) = 1/(1+1) = 1/2.
  EXPECT_NEAR(k.rho(2.0), 4.0 * std::log(2.0), 1e-15);
  EXPECT_DOUBLE_EQ(k.weight(2.0), 0.5);
  // w(4) = 1/(1 + 16/4) = 1/5.
  EXPECT_DOUBLE_EQ(k.weight(4.0), 0.2);
}

TEST(RobustKernels, GemanMcClureAnchors) {  // row 1
  const GemanMcClure k(kC);
  // ρ(2) = 4·4/(4+4) = 2; w(2) = (4/8)² = 1/4.
  EXPECT_DOUBLE_EQ(k.rho(2.0), 2.0);
  EXPECT_DOUBLE_EQ(k.weight(2.0), 0.25);
  // Bounded cost: ρ(∞) → c² = 4; influence vanishes.
  EXPECT_NEAR(k.rho(1e9), 4.0, 1e-8);
  EXPECT_LT(k.weight(1e6), 2e-23);
}

TEST(RobustKernels, WeightAtZeroIsAnalyticLimit) {  // row 2
  EXPECT_DOUBLE_EQ(Huber(kC).weight(0.0), 1.0);
  EXPECT_DOUBLE_EQ(Cauchy(kC).weight(0.0), 1.0);
  EXPECT_DOUBLE_EQ(GemanMcClure(kC).weight(0.0), 1.0);
  EXPECT_DOUBLE_EQ(GncGmKernel(kC, 5.0).weight(0.0), 1.0);
  EXPECT_DOUBLE_EQ(GncTlsKernel(kC, 0.7).weight(0.0), 1.0);
}

// w(e) = ρ'(e)/(2e) is the DEFINING relation (doc 06 (6.3)) — verify it
// numerically for every kernel away from seams.
TEST(RobustKernels, WeightMatchesRhoDerivative) {
  std::mt19937_64 rng(801);
  std::uniform_real_distribution<double> u(0.1, 8.0);
  const Huber hu(kC);
  const Cauchy ca(kC);
  const GemanMcClure gm(kC);
  const GncGmKernel gg(kC, 3.7);
  const GncTlsKernel gt(kC, 1.3);
  const RobustKernel* kernels[] = {&hu, &ca, &gm, &gg, &gt};
  const double h = 1e-6;
  for (const auto* k : kernels) {
    for (int i = 0; i < 200; ++i) {
      const double e = u(rng);
      const double drho = (k->rho(e + h) - k->rho(e - h)) / (2 * h);
      EXPECT_NEAR(k->weight(e), drho / (2 * e), 5e-6) << "e=" << e;
    }
  }
}

TEST(RobustKernels, GemanMcClureDuality) {  // row 4 — doc 06 (6.5)/(6.6)
  // ρ_GM(e) = min_{s∈[0,1]} [ s·e² + c²(√s − 1)² ], argmin = w_GM(e).
  std::mt19937_64 rng(802);
  std::uniform_real_distribution<double> u(0.0, 10.0);
  const GemanMcClure k(kC);
  for (int i = 0; i < 100; ++i) {
    const double e = u(rng);
    const double sStar = k.weight(e);
    const auto bracket = [&](double s) {
      const double r = std::sqrt(s) - 1.0;
      return s * e * e + kC * kC * r * r;
    };
    EXPECT_NEAR(bracket(sStar), k.rho(e), 1e-12 * std::max(1.0, k.rho(e)));
    // Grid check: no s beats the analytic argmin.
    for (int g = 0; g <= 100; ++g) {
      EXPECT_GE(bracket(g / 100.0) + 1e-12, bracket(sStar));
    }
  }
}

TEST(RobustKernels, GncGmSurrogateEndpoints) {  // row 5
  std::mt19937_64 rng(803);
  std::uniform_real_distribution<double> u(0.0, 10.0);
  GncGmKernel k(kC, 1e8);
  const GemanMcClure gm(kC);
  for (int i = 0; i < 100; ++i) {
    const double e = u(rng);
    EXPECT_NEAR(k.rho(e), e * e, 1e-6 * std::max(1.0, e * e));  // μ→∞: convex LS
  }
  k.setMu(1.0);  // μ = 1: GemanMcClure exactly
  for (int i = 0; i < 100; ++i) {
    const double e = u(rng);
    EXPECT_DOUBLE_EQ(k.rho(e), gm.rho(e));
    EXPECT_DOUBLE_EQ(k.weight(e), gm.weight(e));
  }
}

TEST(RobustKernels, GncTlsBranchesAndContinuity) {  // row 6
  // c = 2, μ = 1: band is e² ∈ [c²/2, 2c²] = [2, 8], i.e. e ∈ [√2, 2√2].
  const GncTlsKernel k(kC, 1.0);
  const double eLo = std::sqrt(2.0);
  const double eHi = 2.0 * std::sqrt(2.0);
  // Exact branch values at the edges: w = 1 and 0; ρ = e² and c².
  EXPECT_NEAR(k.weight(eLo), 1.0, 1e-12);
  EXPECT_NEAR(k.weight(eHi), 0.0, 1e-12);
  EXPECT_NEAR(k.rho(eLo), 2.0, 1e-12);
  EXPECT_NEAR(k.rho(eHi), 4.0, 1e-12);
  // Hand-computed mid-band point, e = 2 (e² = 4): w = (c/e)√(μ(μ+1)) − μ
  // = √2 − 1; ρ = 2·c·e·√2 − μ(c² + e²) = 8√2 − 8.
  EXPECT_NEAR(k.weight(2.0), std::sqrt(2.0) - 1.0, 1e-15);
  EXPECT_NEAR(k.rho(2.0), 8.0 * std::sqrt(2.0) - 8.0, 1e-12);
  // Outside the band: quadratic below, constant c² above.
  EXPECT_DOUBLE_EQ(k.rho(1.0), 1.0);
  EXPECT_DOUBLE_EQ(k.weight(1.0), 1.0);
  EXPECT_DOUBLE_EQ(k.rho(10.0), 4.0);
  EXPECT_DOUBLE_EQ(k.weight(10.0), 0.0);
  // Continuity across both seams.
  for (const double seam : {eLo, eHi}) {
    EXPECT_NEAR(k.rho(seam - 1e-9), k.rho(seam + 1e-9), 1e-7);
    EXPECT_NEAR(k.weight(seam - 1e-9), k.weight(seam + 1e-9), 1e-7);
  }
  // μ direction: large μ approaches the hard TLS gate at e = c.
  const GncTlsKernel hard(kC, 1e6);
  EXPECT_NEAR(hard.rho(1.9), 1.9 * 1.9, 1e-6);
  EXPECT_NEAR(hard.rho(2.1), 4.0, 1e-6);
}

TEST(RobustKernels, FailClosedConstruction) {
  EXPECT_THROW(Huber(0.0), std::invalid_argument);
  EXPECT_THROW(Cauchy(-1.0), std::invalid_argument);
  EXPECT_THROW(GncGmKernel(kC, 0.5), std::invalid_argument);  // μ < 1
  EXPECT_THROW(GncTlsKernel(kC, 0.0), std::invalid_argument);
}

}  // namespace
}  // namespace sparsam
