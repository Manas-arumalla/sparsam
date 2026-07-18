#include <gtest/gtest.h>

#include <random>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/slam/between_factor.hpp"
#include "sparsam/slam/prior_factor.hpp"

// M6 step 3 (docs/design/06 §6): the factor templates are group-generic
// (doc 02 (2.7)–(2.9)); this file instantiates them for SE(3) and puts both
// through the same 500-point Jacobian gate as their SE(2) siblings —
// exercising the SE(3) Jr⁻¹ (with the Q block, doc 01 (5.7)) and Adjoint
// (doc 01 (5.3)) on the factor path, mixed diagonal/correlated noise.

namespace sparsam {
namespace {

using testing::expectFactorGate;
using testing::randomNoise;
using testing::randomSe3Tangent;

constexpr int kGateSamples = 500;  // doc 02 §7 item 1

TEST(FactorGate, PriorFactorSE3) {
  std::mt19937_64 rng(601);
  for (int i = 0; i < kGateSamples; ++i) {
    const PriorFactor<SE3> f(7, SE3::exp(randomSe3Tangent(rng, -3, 3)), randomNoise(rng, 6));
    Values v;
    v.insert(7, SE3::exp(randomSe3Tangent(rng, -3, 3)));
    expectFactorGate(f, v);
  }
}

TEST(FactorGate, BetweenFactorSE3) {
  std::mt19937_64 rng(602);
  for (int i = 0; i < kGateSamples; ++i) {
    const BetweenFactor<SE3> f(0, 1, SE3::exp(randomSe3Tangent(rng, -3, 3)), randomNoise(rng, 6));
    Values v;
    v.insert(0, SE3::exp(randomSe3Tangent(rng, -3, 3)));
    v.insert(1, SE3::exp(randomSe3Tangent(rng, -3, 3)));
    expectFactorGate(f, v);
  }
}

// Small-θ branch coverage: the gate above samples θ ∈ (−3, 3); the series
// branch (θ < 1e−2, doc 01 §7) must also see factor traffic, or a seam bug
// hides from CI.
TEST(FactorGate, BetweenFactorSE3SmallAngleBranch) {
  std::mt19937_64 rng(603);
  for (int i = 0; i < 100; ++i) {
    const BetweenFactor<SE3> f(0, 1, SE3::exp(randomSe3Tangent(rng, -5e-3, 5e-3)),
                               randomNoise(rng, 6));
    Values v;
    v.insert(0, SE3::exp(randomSe3Tangent(rng, -5e-3, 5e-3)));
    v.insert(1, SE3::exp(randomSe3Tangent(rng, -5e-3, 5e-3)));
    expectFactorGate(f, v);
  }
}

}  // namespace
}  // namespace sparsam
