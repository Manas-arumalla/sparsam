#include <gtest/gtest.h>

#include <cmath>
#include <sstream>
#include <string>

#include "sparsam/io/pose_graph_3d.hpp"
#include "sparsam/nonlinear/solvers.hpp"

// 3D io contract (docs/design/06 §2): fail-closed, gauge-neutral, quaternion
// hygiene, 21-entry Ω placement. No dataset dependency — embedded snippets,
// with generated lines where hand-writing a quaternion is error-prone.

namespace sparsam {
namespace {

// Serialize a pose as "x y z qx qy qz qw" (file order, w LAST).
std::string poseFields(const SE3& p) {
  const auto& q = p.rotation().quaternion();
  std::ostringstream os;
  os.precision(17);
  os << p.translation().x() << " " << p.translation().y() << " " << p.translation().z() << " "
     << q.x() << " " << q.y() << " " << q.z() << " " << q.w();
  return os.str();
}

// All-distinct diagonally-dominant SPD 6×6 (Gershgorin: |off-diag| row sums
// ≤ ~4.8 < 10 ≤ diag) — distinct entries make any placement mutation move χ².
Eigen::Matrix<double, 6, 6> distinctOmega() {
  Eigen::Matrix<double, 6, 6> omega;
  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      if (a == b) {
        omega(a, b) = 10.0 + 5.0 * a;
      } else {
        const int lo = std::min(a, b), hi = std::max(a, b);
        omega(a, b) = 0.1 * (1 + lo + 6 * hi);
      }
    }
  }
  return omega;
}

// The 21 upper-triangular entries in the file's row-major order.
std::string omegaFields(const Eigen::Matrix<double, 6, 6>& omega) {
  std::ostringstream os;
  os.precision(17);
  for (int a = 0; a < 6; ++a) {
    for (int b = a; b < 6; ++b) os << " " << omega(a, b);
  }
  return os.str();
}

TEST(Io3d, ParsesGaugeNeutralAndOptimizes) {
  // 3-pose chain with a loop closure; poses generated via exp so all six
  // tangent components are exercised.
  const SE3 x0,
      x1 = SE3::exp((Eigen::Matrix<double, 6, 1>() << 1, 0.1, -0.2, 0.1, 0.05, -0.02).finished()),
      x2 = SE3::exp((Eigen::Matrix<double, 6, 1>() << 2, -0.1, 0.1, -0.05, 0.1, 0.03).finished());
  const auto omega = distinctOmega();
  std::ostringstream file;
  file << "VERTEX_SE3:QUAT 0 " << poseFields(x0) << "\n"
       << "VERTEX_SE3:QUAT 1 " << poseFields(x1) << "\n"
       << "VERTEX_SE3:QUAT 2 " << poseFields(x2) << "\n"
       << "EDGE_SE3:QUAT 0 1 " << poseFields(x0.inverse() * x1) << omegaFields(omega) << "\n"
       << "EDGE_SE3:QUAT 1 2 " << poseFields(x1.inverse() * x2) << omegaFields(omega) << "\n"
       << "EDGE_SE3:QUAT 0 2 " << poseFields(x0.inverse() * x2) << omegaFields(omega) << "\n";
  std::istringstream in(file.str());
  auto pg = io::readG2o3D(in);
  EXPECT_EQ(pg.initial.size(), 3u);
  EXPECT_EQ(pg.graph.factors().size(), 3u);  // edges ONLY — no injected prior
  // Measurements exactly consistent with the vertices ⇒ χ² ≈ 0.
  EXPECT_LT(pg.graph.chi2(pg.initial), 1e-18);
  io::anchorFirstPose(pg);
  EXPECT_EQ(pg.graph.factors().size(), 4u);
  const auto res = GaussNewtonT<>(SolverParams{}).optimize(pg.graph, pg.initial);
  EXPECT_TRUE(res.converged) << res.message;
}

TEST(Io3d, InformationPlacementFullMatrix) {
  // Identity measurement, second vertex = exp(ξ) with all six components
  // nonzero ⇒ residual excites every Ω entry; the in-test reference graph
  // pins the 21-entry row-major upper-tri placement (M5 lesson: the test
  // must be able to see placement mutations — distinct entries guarantee it).
  const SE3 x1 =
      SE3::exp((Eigen::Matrix<double, 6, 1>() << 0.1, 0.2, 0.3, 0.04, 0.05, 0.06).finished());
  const auto omega = distinctOmega();
  std::ostringstream file;
  file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
       << "VERTEX_SE3:QUAT 1 " << poseFields(x1) << "\n"
       << "EDGE_SE3:QUAT 0 1 " << poseFields(SE3()) << omegaFields(omega) << "\n";
  std::istringstream in(file.str());
  const auto pg = io::readG2o3D(in);

  FactorGraph ref;
  ref.emplace<BetweenFactor<SE3>>(0, 1, SE3(), io::detail::noiseFromInformation<6>(omega, 0));
  const double expected = ref.chi2(pg.initial);
  EXPECT_GT(expected, 1e-3);  // the probe has power only if χ² is nontrivial
  EXPECT_NEAR(pg.graph.chi2(pg.initial), expected, 1e-12 * expected);
}

TEST(Io3d, FailsClosed) {
  {  // truncated vertex
    std::istringstream in("VERTEX_SE3:QUAT 0 1.0 2.0\n");
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // truncated edge (19 of 21 information entries)
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "VERTEX_SE3:QUAT 1 " << poseFields(SE3()) << "\n"
         << "EDGE_SE3:QUAT 0 1 " << poseFields(SE3());
    for (int k = 0; k < 19; ++k) file << " 1.0";
    file << "\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // quaternion norm far from 1 — corruption, not float dust
    std::istringstream in("VERTEX_SE3:QUAT 0 0 0 0 0 0 0 2.0\n");
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // duplicate vertex
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // edge to a missing vertex
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "EDGE_SE3:QUAT 0 7 " << poseFields(SE3()) << omegaFields(distinctOmega()) << "\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // non-SPD information (negative first diagonal)
    auto omega = distinctOmega();
    omega(0, 0) = -1.0;
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "VERTEX_SE3:QUAT 1 " << poseFields(SE3()) << "\n"
         << "EDGE_SE3:QUAT 0 1 " << poseFields(SE3()) << omegaFields(omega) << "\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // unknown tag — 2D content in a 3D file is a different problem
    std::istringstream in("VERTEX_SE2 0 0 0 0\n");
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // negative vertex id
    std::istringstream in("VERTEX_SE3:QUAT -1 0 0 0 0 0 0 1\n");
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // negative EDGE endpoint — must throw from the id guard with the line
     // number, not incidentally from the missing-vertex sweep (M6 review:
     // the deliberate guard was masked and mutants survived)
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "EDGE_SE3:QUAT 0 -7 " << poseFields(SE3()) << omegaFields(distinctOmega()) << "\n";
    std::istringstream in(file.str());
    try {
      io::readG2o3D(in);
      FAIL() << "negative edge endpoint accepted";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("line 2"), std::string::npos) << e.what();
    }
  }
  {  // trailing garbage after the 21 information entries (M6 review: a
     // 36-entry full-matrix dump must not be silently truncated to 21)
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "VERTEX_SE3:QUAT 1 " << poseFields(SE3()) << "\n"
         << "EDGE_SE3:QUAT 0 1 " << poseFields(SE3()) << omegaFields(distinctOmega()) << " 99.0\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // trailing garbage on a vertex line
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << " extra\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // non-integer id — "3.0" would truncate to 3 and shift every field
    std::istringstream in("VERTEX_SE3:QUAT 3.0 0 0 0 0 0 0 1\n");
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
  {  // self-loop edge — degenerate constraint, fail closed (M6 final sweep)
    std::ostringstream file;
    file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
         << "EDGE_SE3:QUAT 0 0 " << poseFields(SE3()) << omegaFields(distinctOmega()) << "\n";
    std::istringstream in(file.str());
    EXPECT_THROW(io::readG2o3D(in), std::runtime_error);
  }
}

TEST(Io3d, WriterRoundTripsProblem) {
  // The 3D writer hands the oracle the "identical problem" — a mutation in
  // it (quaternion order, triangle order) must not survive CI (M6 review:
  // it had zero coverage).
  const SE3 x1 =
      SE3::exp((Eigen::Matrix<double, 6, 1>() << 0.1, 0.2, 0.3, 0.04, 0.05, 0.06).finished());
  const SE3 x2 =
      SE3::exp((Eigen::Matrix<double, 6, 1>() << -0.2, 0.1, 0.5, -0.06, 0.02, 0.11).finished());
  const auto omega = distinctOmega();
  std::ostringstream file;
  file << "VERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n"
       << "VERTEX_SE3:QUAT 1 " << poseFields(x1) << "\n"
       << "VERTEX_SE3:QUAT 2 " << poseFields(x2) << "\n"
       << "EDGE_SE3:QUAT 0 1 " << poseFields(x1) << omegaFields(omega) << "\n"
       << "EDGE_SE3:QUAT 1 2 " << poseFields(x1.inverse() * x2) << omegaFields(omega) << "\n";
  std::istringstream in(file.str());
  auto pg = io::readG2o3D(in);
  io::anchorFirstPose(pg);  // the writer must skip the prior
  std::ostringstream os;
  io::writeG2o3D(pg, os);
  std::istringstream back(os.str());
  const auto pg2 = io::readG2o3D(back);
  EXPECT_EQ(pg2.initial.size(), pg.initial.size());
  EXPECT_EQ(pg2.graph.factors().size(), pg.graph.factors().size() - 1);  // minus the prior
  const double a = pg.graph.chi2(pg.initial);
  std::istringstream orig(file.str());
  const auto pgOrig = io::readG2o3D(orig);
  EXPECT_NEAR(pg2.graph.chi2(pg2.initial), pgOrig.graph.chi2(pgOrig.initial),
              1e-12 * std::max(1.0, a));
}

TEST(Io3d, SkipsOnlyCommentsAndBlankLines) {
  std::ostringstream file;
  file << "# comment\n\nVERTEX_SE3:QUAT 0 " << poseFields(SE3()) << "\n";
  std::istringstream in(file.str());
  EXPECT_EQ(io::readG2o3D(in).initial.size(), 1u);
}

TEST(Io3d, QuaternionCanonicalizedFromFile) {
  // (qx qy qz qw) with w < 0 must land on the same rotation (w ≥ 0 hygiene).
  const SE3 x1 = SE3::exp((Eigen::Matrix<double, 6, 1>() << 0, 0, 0, 0.3, 0.2, 0.1).finished());
  const auto& q = x1.rotation().quaternion();
  std::ostringstream file;
  file.precision(17);
  file << "VERTEX_SE3:QUAT 0 0 0 0 " << -q.x() << " " << -q.y() << " " << -q.z() << " " << -q.w()
       << "\n";
  std::istringstream in(file.str());
  const auto pg = io::readG2o3D(in);
  const auto& parsed = pg.initial.at<SE3>(0).rotation().quaternion();
  EXPECT_NEAR(parsed.w(), q.w(), 1e-15);
  EXPECT_NEAR(parsed.x(), q.x(), 1e-15);
}

}  // namespace
}  // namespace sparsam
