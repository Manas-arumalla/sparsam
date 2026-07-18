#include <gtest/gtest.h>

#include <Eigen/Core>
#include <random>
#include <stdexcept>

#include "lie_test_utils.hpp"
#include "sparsam/graph/values.hpp"

// Contract: docs/math/02 §7 item 7.

namespace sparsam {
namespace {

TEST(Values, InsertAtTypeSafety) {
  Values v;
  v.insert(symbol('x', 0), SE2());
  v.insert(symbol('l', 0), Eigen::Vector2d(1, 2));
  EXPECT_THROW(v.insert(symbol('x', 0), SE2()), std::invalid_argument);  // duplicate
  EXPECT_THROW(v.at<SE2>(symbol('x', 1)), std::out_of_range);            // missing
  EXPECT_THROW(v.at<SO3>(symbol('x', 0)), std::invalid_argument);        // wrong type
  EXPECT_NO_THROW(v.at<SE2>(symbol('x', 0)));
  EXPECT_MATRIX_NEAR(v.at<Eigen::Vector2d>(symbol('l', 0)), Eigen::Vector2d(1, 2), 1e-15);
}

TEST(Values, DimAndOffsetsAscendingContiguous) {
  Values v;
  v.insert(symbol('x', 1), SE2());                     // dof 3
  v.insert(symbol('a', 0), SO2());                     // dof 1 — smallest key ('a' < 'x')
  v.insert(symbol('x', 0), SE3());                     // dof 6
  v.insert(symbol('z', 0), Eigen::Vector3d(0, 0, 0));  // dof 3
  EXPECT_EQ(v.dim(), 13);
  const auto off = v.offsets();
  EXPECT_EQ(off.at(symbol('a', 0)), 0);
  EXPECT_EQ(off.at(symbol('x', 0)), 1);
  EXPECT_EQ(off.at(symbol('x', 1)), 7);
  EXPECT_EQ(off.at(symbol('z', 0)), 10);
}

TEST(Values, RetractRespectsEachManifold) {
  std::mt19937_64 rng(301);
  Values v;
  v.insert(0, SE2::exp(testing::randomSe2Tangent(rng, -2, 2)));
  v.insert(1, SO3::exp(testing::randomRotationVector(rng, 0, 2)));
  v.insert(2, Eigen::Vector2d(0.5, -1.5));
  Eigen::VectorXd delta(v.dim());
  delta.setRandom();
  const Values out = v.retract(delta);
  EXPECT_MATRIX_NEAR(out.at<SE2>(0).matrix(),
                     v.at<SE2>(0).retract(SE2::Tangent(delta.segment<3>(0))).matrix(), 1e-14);
  EXPECT_MATRIX_NEAR(out.at<SO3>(1).matrix(),
                     v.at<SO3>(1).retract(SO3::Tangent(delta.segment<3>(3))).matrix(), 1e-14);
  EXPECT_MATRIX_NEAR(out.at<Eigen::Vector2d>(2),
                     (v.at<Eigen::Vector2d>(2) + delta.segment<2>(6)).eval(), 1e-14);
  EXPECT_THROW(v.retract(Eigen::VectorXd::Zero(v.dim() + 1)), std::invalid_argument);
}

}  // namespace
}  // namespace sparsam
