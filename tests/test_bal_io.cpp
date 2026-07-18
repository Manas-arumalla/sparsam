#include <gtest/gtest.h>

#include <cmath>
#include <sstream>

#include "sparsam/io/bal.hpp"

// BAL reader contract (docs/design/08 §3): embedded snippets only, per the
// io-test convention; the Ladybug-49 load statistics live in the bench
// record (m8.md), not here.

namespace sparsam {
namespace {

// 1 camera at identity (w = 0, t = 0), f = 2, k = 0; 1 point at (0.1, 0, −1);
// observation (0.2, 0) — the doc 07 §8 hand anchor as a FILE, so χ² = 0.
constexpr const char* kTiny =
    "1 1 1\n"
    "0 0 0.2 0.0\n"
    "0\n0\n0\n"     // w
    "0\n0\n0\n"     // t
    "2\n0\n0\n"     // f k1 k2
    "0.1\n0\n-1\n"  // point
    ;

TEST(BalIo, TinyProblemParsesAndAnchors) {
  std::istringstream in(kTiny);
  const auto p = io::readBal(in);
  EXPECT_EQ(p.numCameras, 1);
  EXPECT_EQ(p.numPoints, 1);
  EXPECT_EQ(p.graph.size(), 1u);
  EXPECT_EQ(p.values.size(), 2u);
  EXPECT_EQ(p.values.dof(0), 9);                    // camera key 0
  EXPECT_EQ(p.values.dof(1), 3);                    // point key nc + 0 = 1
  EXPECT_NEAR(p.graph.chi2(p.values), 0.0, 1e-24);  // exact hand anchor
}

TEST(BalIo, ObservationResidualMatchesModel) {
  // Same file with observation (0, 0): residual = u = (0.2, 0) ⇒ χ² = 0.04.
  std::string s(kTiny);
  s.replace(s.find("0.2 0.0"), 7, "0.0 0.0");
  std::istringstream in(s);
  const auto p = io::readBal(in);
  EXPECT_NEAR(p.graph.chi2(p.values), 0.04, 1e-12);
}

TEST(BalIo, FailsClosed) {
  {  // truncated header
    std::istringstream in("1 1\n");
    EXPECT_THROW(io::readBal(in), std::runtime_error);
  }
  {  // non-positive counts
    std::istringstream in("0 1 1\n");
    EXPECT_THROW(io::readBal(in), std::runtime_error);
  }
  {  // observation index out of range
    std::string s(kTiny);
    s.replace(s.find("0 0 0.2"), 3, "0 5");
    std::istringstream in(s);
    EXPECT_THROW(io::readBal(in), std::runtime_error);
  }
  {  // truncated parameters (drop the last point coordinate)
    std::string s(kTiny);
    s.resize(s.rfind("-1"));
    std::istringstream in(s);
    EXPECT_THROW(io::readBal(in), std::runtime_error);
  }
  {  // non-finite value
    std::string s(kTiny);
    s.replace(s.find("0.1"), 3, "nan");
    std::istringstream in(s);
    EXPECT_THROW(io::readBal(in), std::runtime_error);
  }
  {  // trailing content
    std::istringstream in(std::string(kTiny) + "42\n");
    EXPECT_THROW(io::readBal(in), std::runtime_error);
  }
}

TEST(BalIo, RodriguesIsOurExp) {
  // A 90° yaw camera: w = (0, 0, π/2); point on the world x-axis maps to the
  // camera's −y… verify through the residual rather than internals: with
  // f = 1, k = 0, X = (0, 0.5, −1)… simpler: rotation round-trip.
  std::ostringstream file;
  file.precision(17);  // a 6-digit π/2 costs ~7e−12 in the rotation matrix
  file << "1 1 1\n0 0 0 0\n";
  file << 0 << "\n" << 0 << "\n" << M_PI_2 << "\n";  // w = (0,0,π/2)
  file << "0\n0\n0\n1\n0\n0\n";                      // t = 0, f = 1, k = 0
  file << "-0.5\n0\n-1\n";                           // X
  std::istringstream in(file.str());
  const auto p = io::readBal(in);
  const auto& cam = p.values.at<BalCamera>(0);
  // R = exp([0,0,π/2]×): x̂ → ŷ. P = R·X = (0, −0.5, −1) ⇒ p = (0, −0.5),
  // u = (0, −0.5) ⇒ residual = u − 0 = (0, −0.5).
  const Eigen::Matrix3d r = cam.pose().rotation().matrix();
  EXPECT_NEAR(r(1, 0), 1.0, 1e-12);  // x̂ maps to ŷ
  EXPECT_NEAR(p.graph.chi2(p.values), 0.25, 1e-12);
}

}  // namespace
}  // namespace sparsam
