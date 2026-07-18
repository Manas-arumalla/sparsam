#include <gtest/gtest.h>

#include <Eigen/Core>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "lie_test_utils.hpp"
#include "sparsam/linear/block_cholesky.hpp"
#include "sparsam/linear/block_matrix.hpp"
#include "sparsam/linear/dense_cholesky.hpp"

// Contract: docs/math/04 §6 item 3 — the sparse numeric factor/solve against
// the M2 dense reference, on random mixed-blocksize SPD systems with exact
// structural zeros, with and without damping.

namespace sparsam::linear {
namespace {

using Edges = std::vector<std::pair<int, int>>;

// unique_ptr members: BlockMatrix/BlockCholesky hold a pointer to their
// pattern, so the pattern's address must survive moves of this struct (the
// exact dangling-reference trap the M1 review flagged for Eigen expressions).
struct RandomSystem {
  std::unique_ptr<BlockPattern> pattern;
  std::unique_ptr<BlockMatrix> blocksPtr;
  Eigen::MatrixXd dense;  // full symmetric mirror
  Eigen::VectorXd rhs;
  BlockMatrix& blocks() { return *blocksPtr; }
};

RandomSystem makeRandomSpd(std::mt19937_64& rng, int n, double density) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const int dimChoices[] = {1, 2, 3, 6};
  std::vector<int> dims(static_cast<std::size_t>(n));
  for (auto& d : dims) d = dimChoices[rng() % 4];
  Edges e;
  for (int i = 1; i < n; ++i) e.emplace_back(i - 1, i);
  for (int i = 0; i < n; ++i) {
    for (int j = i + 2; j < n; ++j) {
      if (u(rng) > 1.0 - 2.0 * density) e.emplace_back(i, j);
    }
  }
  RandomSystem sys;
  sys.pattern = std::make_unique<BlockPattern>(dims, e);
  const BlockPattern& p = *sys.pattern;
  sys.blocksPtr = std::make_unique<BlockMatrix>(p);
  sys.dense = Eigen::MatrixXd::Zero(p.dim(), p.dim());
  sys.rhs = Eigen::VectorXd::Zero(p.dim());
  // Random values on the pattern blocks; SPD by diagonal dominance.
  for (int j = 0; j < n; ++j) {
    for (int a = 0; a < p.blockDim(j); ++a) {
      for (int b = 0; b <= a; ++b) {
        const double val = u(rng);
        sys.blocks().diag(j)(a, b) = val;
        sys.blocks().diag(j)(b, a) = val;
      }
    }
    const auto& rows = p.lowerRows(j);
    for (std::size_t idx = 0; idx < rows.size(); ++idx) {
      auto& blk = sys.blocks().off(j, static_cast<int>(idx));
      for (int a = 0; a < blk.rows(); ++a) {
        for (int b = 0; b < blk.cols(); ++b) blk(a, b) = u(rng);
      }
    }
  }
  // Moderate diagonal dominance (M4 review: += p.dim() gave κ ≈ 1.1, hiding
  // accumulation-error regressions behind ~1e-4 attenuation). Neighbor-scaled
  // dominance keeps SPD with realistic conditioning (κ ~ 1e2–1e4).
  for (int j = 0; j < n; ++j) {
    const double nb = static_cast<double>(p.lowerRows(j).size() + p.earlierCols(j).size());
    sys.blocks().diag(j).diagonal().array() += 4.0 + 2.5 * nb;
  }
  // Dense mirror.
  for (int j = 0; j < n; ++j) {
    sys.dense.block(p.offset(j), p.offset(j), p.blockDim(j), p.blockDim(j)) = sys.blocks().diag(j);
    const auto& rows = p.lowerRows(j);
    for (std::size_t idx = 0; idx < rows.size(); ++idx) {
      const int i = rows[idx];
      sys.dense.block(p.offset(i), p.offset(j), p.blockDim(i), p.blockDim(j)) =
          sys.blocks().off(j, static_cast<int>(idx));
      sys.dense.block(p.offset(j), p.offset(i), p.blockDim(j), p.blockDim(i)) =
          sys.blocks().off(j, static_cast<int>(idx)).transpose();
    }
  }
  for (int i = 0; i < p.dim(); ++i) sys.rhs(i) = u(rng);
  return sys;
}

TEST(BlockCholesky, MatchesDenseReferenceOnRandomSystems) {  // item 3
  std::mt19937_64 rng(701);
  for (int trial = 0; trial < 60; ++trial) {
    const int n = 3 + static_cast<int>(rng() % 30);
    const double density = (trial % 3 == 0) ? 0.3 : 0.08;
    const double lambda = (trial % 2 == 0) ? 0.0 : 3.7;  // damped path too
    auto sys = makeRandomSpd(rng, n, density);

    BlockCholesky chol(*sys.pattern);
    ASSERT_TRUE(chol.factor(sys.blocks(), lambda));
    Eigen::VectorXd x = sys.rhs;
    chol.solveInPlace(x);

    Eigen::MatrixXd damped = sys.dense;
    damped.diagonal().array() += lambda;
    Eigen::VectorXd ref = sys.rhs;
    ASSERT_TRUE(choleskySolve(damped, ref));

    const double scale = std::max(1.0, ref.cwiseAbs().maxCoeff());
    EXPECT_MATRIX_NEAR(x, ref, 1e-10 * scale);
    // Residual check anchors against the ORIGINAL system, not the reference.
    EXPECT_MATRIX_NEAR((damped * x).eval(), sys.rhs,
                       1e-9 * std::max(1.0, sys.rhs.cwiseAbs().maxCoeff()));

    // L·Lᵀ reconstruction (doc 04 §6 item 3 — added at the exit review): the
    // factor itself must equal the damped input, not just solve it.
    const int dim = sys.pattern->dim();
    Eigen::MatrixXd ldense = Eigen::MatrixXd::Zero(dim, dim);
    const auto& p = *sys.pattern;
    for (int j = 0; j < n; ++j) {
      ldense.block(p.offset(j), p.offset(j), p.blockDim(j), p.blockDim(j)) = chol.diagBlock(j);
      const auto& lrows = chol.symbolic().lowerRows[static_cast<std::size_t>(j)];
      for (std::size_t idx = 0; idx < lrows.size(); ++idx) {
        ldense.block(p.offset(lrows[idx]), p.offset(j), p.blockDim(lrows[idx]), p.blockDim(j)) =
            chol.offBlock(j, static_cast<int>(idx));
      }
    }
    EXPECT_MATRIX_NEAR((ldense * ldense.transpose()).eval(), damped,
                       1e-9 * std::max(1.0, damped.cwiseAbs().maxCoeff()));
  }
}

TEST(BlockCholesky, FailsClosedOnIndefinite) {
  std::mt19937_64 rng(702);
  auto sys = makeRandomSpd(rng, 8, 0.2);
  sys.blocks().diag(3).diagonal().array() -= 2.0 * sys.pattern->dim() + 10.0;  // break SPD
  BlockCholesky chol(*sys.pattern);
  EXPECT_FALSE(chol.factor(sys.blocks(), 0.0));
}

}  // namespace
}  // namespace sparsam::linear
