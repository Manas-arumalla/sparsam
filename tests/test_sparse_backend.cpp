#include <gtest/gtest.h>

#include <Eigen/Core>
#include <vector>

#include "lie_test_utils.hpp"
#include "sparsam/linear/dense_backend.hpp"
#include "sparsam/linear/sparse_backend.hpp"
#include "sparsam/nonlinear/solvers.hpp"
#include "toy_problems.hpp"

// Contract: docs/math/04 §6 items 4, 7–8 — the sparse backend must be
// indistinguishable from the dense one through the solver seam: same δ per
// linearization, same χ² histories end-to-end, for EVERY ordering.

namespace sparsam {
namespace {

using linear::OrderingChoice;
using linear::SparseBackend;

class SparseAmd : public SparseBackend {
 public:
  SparseAmd() : SparseBackend(OrderingChoice::Amd) {}
};
class SparseRcm : public SparseBackend {
 public:
  SparseRcm() : SparseBackend(OrderingChoice::Rcm) {}
};
class SparseNatural : public SparseBackend {
 public:
  SparseNatural() : SparseBackend(OrderingChoice::Natural) {}
};

// Dense and sparse are different-but-equally-valid roundings of the same
// math, so trajectories can only be compared ABOVE the χ² rounding floor
// (the M3 plateau lesson, doc 03 §3.3): below kFloor, per-iteration values
// and accept flags are floor noise by construction. Above it, 1e-9 relative.
constexpr double kFloor = 1e-15;

void expectSameHistory(const SolverResult& a, const SolverResult& b) {
  ASSERT_EQ(a.converged, b.converged) << a.message << " vs " << b.message;
  const std::size_t common = std::min(a.history.size(), b.history.size());
  for (std::size_t i = 0; i < common; ++i) {
    const double ca = a.history[i].chi2;
    const double cb = b.history[i].chi2;
    if (ca <= kFloor && cb <= kFloor) continue;  // both at the floor: done
    EXPECT_NEAR(ca, cb, 1e-9 * std::max(ca, cb) + kFloor) << "iteration " << i;
    if (ca > kFloor && cb > kFloor) {
      EXPECT_EQ(a.history[i].accepted, b.history[i].accepted) << "iteration " << i;
    }
  }
  // Histories may differ in length only by floor-regime iterations.
  if (a.history.size() != b.history.size()) {
    EXPECT_LE(a.chi2, kFloor);
    EXPECT_LE(b.chi2, kFloor);
  } else {
    EXPECT_NEAR(a.chi2, b.chi2, 1e-9 * std::max(a.chi2, b.chi2) + kFloor);
  }
}

TEST(SparseBackend, OneStepDeltaMatchesDense) {  // item 8 (CI-sized)
  const auto toy = testing::makePoseLoop2D(500, 0.05, 0.02, 0.4, 0.2, 33, 12);
  linear::DenseBackend dense;
  const double chi2Dense = dense.linearize(toy.graph, toy.initial);

  for (const auto choice : {OrderingChoice::Natural, OrderingChoice::Rcm, OrderingChoice::Amd}) {
    SparseBackend sparse(choice);
    const double chi2Sparse = sparse.linearize(toy.graph, toy.initial);
    EXPECT_NEAR(chi2Sparse, chi2Dense, 1e-9 * chi2Dense);
    EXPECT_EQ(sparse.dim(), dense.dim());
    EXPECT_NEAR(sparse.b().lpNorm<Eigen::Infinity>(), dense.b().lpNorm<Eigen::Infinity>(),
                1e-9 * dense.b().lpNorm<Eigen::Infinity>());
    EXPECT_NEAR(sparse.maxDiagonal(), dense.maxDiagonal(), 1e-9 * dense.maxDiagonal());

    for (const double lambda : {0.0, 2.5}) {
      Eigen::VectorXd deltaSparse;
      Eigen::VectorXd deltaDense;
      ASSERT_TRUE(sparse.solveDamped(lambda, deltaSparse));
      ASSERT_TRUE(dense.solveDamped(lambda, deltaDense));
      const double scale = std::max(1.0, deltaDense.cwiseAbs().maxCoeff());
      EXPECT_MATRIX_NEAR(deltaSparse, deltaDense, 1e-9 * scale);
    }
  }
}

TEST(SparseBackend, GnHistoriesMatchDenseOnToys) {  // item 7
  for (const auto& toy :
       {testing::noiselessLoop(), testing::noisyLoop(), testing::hardInitLoop()}) {
    SolverParams p;
    p.maxIterations = 50;
    const auto dense = GaussNewtonT<linear::DenseBackend>(p).optimize(toy.graph, toy.initial);
    const auto sparse = GaussNewtonT<SparseAmd>(p).optimize(toy.graph, toy.initial);
    expectSameHistory(dense, sparse);
  }
}

TEST(SparseBackend, LmHistoriesMatchDenseOnToysAllOrderings) {  // items 4 + 7
  const auto toy = testing::noisyLoop();
  SolverParams p;
  p.maxIterations = 50;
  const auto dense = LevenbergMarquardtT<linear::DenseBackend>(p).optimize(toy.graph, toy.initial);
  expectSameHistory(dense, LevenbergMarquardtT<SparseAmd>(p).optimize(toy.graph, toy.initial));
  expectSameHistory(dense, LevenbergMarquardtT<SparseRcm>(p).optimize(toy.graph, toy.initial));
  expectSameHistory(dense, LevenbergMarquardtT<SparseNatural>(p).optimize(toy.graph, toy.initial));
}

TEST(SparseBackend, HardInitLmMatchesDense) {  // the damping-heavy path
  const auto toy = testing::hardInitLoop();
  SolverParams p;
  p.maxIterations = 50;
  const auto dense = LevenbergMarquardtT<linear::DenseBackend>(p).optimize(toy.graph, toy.initial);
  const auto sparse = LevenbergMarquardtT<SparseAmd>(p).optimize(toy.graph, toy.initial);
  expectSameHistory(dense, sparse);
}

}  // namespace
}  // namespace sparsam
