#include <gtest/gtest.h>

#include <cmath>
#include <sstream>

#include "sparsam/io/pose_graph_2d.hpp"
#include "sparsam/nonlinear/solvers.hpp"

// io/ contract (docs/design/05): fail-closed, gauge-neutral, both formats,
// writer round-trip. No dataset dependency — embedded snippets only.

namespace sparsam {
namespace {

constexpr const char* kG2o =
    "VERTEX_SE2 0 0.0 0.0 0.0\n"
    "VERTEX_SE2 1 1.0 0.1 0.05\n"
    "VERTEX_SE2 2 2.0 0.0 -0.02\n"
    "EDGE_SE2 0 1 1.0 0.0 0.0 100 0 0 100 0 400\n"
    "EDGE_SE2 1 2 1.0 0.0 0.0 100 0 0 100 0 400\n"
    "EDGE_SE2 0 2 2.0 0.0 0.0 50 0 0 50 0 200\n";

TEST(Io, G2oParsesGaugeNeutralAndOptimizes) {
  std::istringstream in(kG2o);
  auto pg = io::readG2o2D(in);
  EXPECT_EQ(pg.initial.size(), 3u);
  EXPECT_EQ(pg.graph.factors().size(), 3u);  // edges ONLY — no injected prior
  io::anchorFirstPose(pg);
  EXPECT_EQ(pg.graph.factors().size(), 4u);
  const double chi2Initial = pg.graph.chi2(pg.initial);
  const auto res = GaussNewton().optimize(pg.graph, pg.initial);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_LT(res.chi2, chi2Initial);
}

TEST(Io, G2oInformationSemantics) {
  // Ω = diag(100,100,400), residual ≈ (0.1,0,0) → χ² ≈ 1.0 (doc 02 whitening).
  std::istringstream in(
      "VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1.1 0 0\n"
      "EDGE_SE2 0 1 1.0 0.0 0.0 100 0 0 100 0 400\n");
  const auto pg = io::readG2o2D(in);
  EXPECT_NEAR(pg.graph.chi2(pg.initial), 1.0, 1e-9);
}

TEST(Io, ToroParsesWithDocumentedInformationOrder) {
  // TORO order (ff fs ss rr fr sr); Ω = diag(4, 9, 16), residual ≈ (0.5,0,0)
  // → χ² = 0.25·4 = 1.0.
  std::istringstream in(
      "VERTEX2 0 0 0 0\nVERTEX2 1 1.5 0 0\n"
      "EDGE2 0 1 1.0 0.0 0.0 4 0 9 16 0 0\n");
  const auto pg = io::readToro2D(in);
  EXPECT_EQ(pg.graph.factors().size(), 1u);
  EXPECT_NEAR(pg.graph.chi2(pg.initial), 1.0, 1e-9);
}

// χ² of the same single-edge problem with Ω assembled directly in the test —
// the reference the full-matrix placement tests below compare against.
double referenceChi2(const Eigen::Matrix3d& omega, const Values& initial) {
  FactorGraph ref;
  ref.emplace<BetweenFactor<SE2>>(0, 1, SE2(SO2(0.0), Eigen::Vector2d(0.0, 0.0)),
                                  io::detail::noiseFromInformation(omega, 0));
  return ref.chi2(initial);
}

// Placement tests with FULL matrices: the M5 review found the diagonal-only
// case above cannot see ss↔rr or fr↔sr placement swaps (its residual excites
// only Ω(0,0)). Here vertices (0,0,0) → (0.1,0.2,0.3) with an identity
// measurement give a residual with all three components nonzero, and the
// all-distinct SPD Ω separates every slot. The swapped-Ω power checks prove
// the test can actually catch the mutations it exists for (M4 lesson).
TEST(Io, ToroInformationPlacementFullMatrix) {
  // TORO line order (ff fs ss rr fr sr) = (4 1 9 16 0.5 2) ⇒
  //   Ω = [ 4   1   0.5 ]
  //       [ 1   9   2   ]
  //       [ 0.5 2   16  ]
  std::istringstream in(
      "VERTEX2 0 0 0 0\nVERTEX2 1 0.1 0.2 0.3\n"
      "EDGE2 0 1 0 0 0 4 1 9 16 0.5 2\n");
  const auto pg = io::readToro2D(in);
  Eigen::Matrix3d omega;
  omega << 4, 1, 0.5, 1, 9, 2, 0.5, 2, 16;
  const double expected = referenceChi2(omega, pg.initial);
  EXPECT_NEAR(pg.graph.chi2(pg.initial), expected, 1e-12 * expected);

  Eigen::Matrix3d ssRrSwapped;  // the ss↔rr placement mutant
  ssRrSwapped << 4, 1, 0.5, 1, 16, 2, 0.5, 2, 9;
  EXPECT_GT(std::abs(referenceChi2(ssRrSwapped, pg.initial) - expected), 1e-3);
  Eigen::Matrix3d frSrSwapped;  // the fr↔sr placement mutant
  frSrSwapped << 4, 1, 2, 1, 9, 0.5, 2, 0.5, 16;
  EXPECT_GT(std::abs(referenceChi2(frSrSwapped, pg.initial) - expected), 1e-3);
}

TEST(Io, G2oInformationPlacementFullMatrix) {
  // g2o row-major upper triangle (i11 i12 i13 i22 i23 i33) = (4 1 0.5 9 2 16)
  // — the same Ω as the TORO test, through the other reader.
  std::istringstream in(
      "VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 0.1 0.2 0.3\n"
      "EDGE_SE2 0 1 0 0 0 4 1 0.5 9 2 16\n");
  const auto pg = io::readG2o2D(in);
  Eigen::Matrix3d omega;
  omega << 4, 1, 0.5, 1, 9, 2, 0.5, 2, 16;
  const double expected = referenceChi2(omega, pg.initial);
  EXPECT_NEAR(pg.graph.chi2(pg.initial), expected, 1e-12 * expected);
}

TEST(Io, FailsClosed) {
  {  // truncated vertex
    std::istringstream in("VERTEX_SE2 0 1.0\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // truncated edge
    std::istringstream in("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 1 1 0 0 100\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // duplicate vertex
    std::istringstream in("VERTEX_SE2 0 0 0 0\nVERTEX_SE2 0 1 0 0\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // edge to a missing vertex
    std::istringstream in("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 7 1 0 0 100 0 0 100 0 400\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // non-SPD information
    std::istringstream in(
        "VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1 0 0\n"
        "EDGE_SE2 0 1 1 0 0 -1 0 0 100 0 400\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // unknown tag — 3D content must not be silently dropped (M5 review)
    std::istringstream in("VERTEX_SE3:QUAT 0 0 0 0 0 0 0 1\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // unknown tag, TORO side
    std::istringstream in("VERTEX2 0 0 0 0\nEDGE3 0 1 0 0 0 0 0 0\n");
    EXPECT_THROW(io::readToro2D(in), std::runtime_error);
  }
  {  // negative vertex id would wrap through Key (uint64) — must throw
    std::istringstream in("VERTEX_SE2 -1 0 0 0\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // negative edge endpoint likewise
    std::istringstream in("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 -1 1 0 0 100 0 0 100 0 400\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // trailing garbage after the last field (M6 review: extra Ω entries
     // must not be silently dropped)
    std::istringstream in(
        "VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1 0 0\n"
        "EDGE_SE2 0 1 1 0 0 100 0 0 100 0 400 7\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // trailing garbage on a vertex line
    std::istringstream in("VERTEX_SE2 0 0 0 0 junk\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // non-integer id — "0.5" would truncate to 0 and shift every field
    std::istringstream in("VERTEX_SE2 0.5 1 2 3\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // TORO side: trailing garbage + non-integer id
    std::istringstream in("VERTEX2 0 0 0 0 extra\n");
    EXPECT_THROW(io::readToro2D(in), std::runtime_error);
    std::istringstream in2("VERTEX2 1.5 0 0 0\n");
    EXPECT_THROW(io::readToro2D(in2), std::runtime_error);
  }
  {  // self-loop edge — degenerate constraint, fail closed (M6 final sweep)
    std::istringstream in("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 0 1 0 0 100 0 0 100 0 400\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
  {  // '+' in the id column is corruption by the pure-integer contract
    std::istringstream in("VERTEX_SE2 +5 0 0 0\n");
    EXPECT_THROW(io::readG2o2D(in), std::runtime_error);
  }
}

TEST(Io, SkipsOnlyCommentsAndBlankLines) {
  std::istringstream in("# comment line\n\nVERTEX_SE2 0 0 0 0\n");
  const auto pg = io::readG2o2D(in);
  EXPECT_EQ(pg.initial.size(), 1u);
  std::istringstream toro("# comment\n\nVERTEX2 0 0 0 0\n");
  EXPECT_EQ(io::readToro2D(toro).initial.size(), 1u);
}

TEST(Io, WriterRoundTripsProblem) {
  std::istringstream in(kG2o);
  const auto pg = io::readG2o2D(in);
  std::ostringstream os;
  io::writeG2o2D(pg, os);
  std::istringstream back(os.str());
  const auto pg2 = io::readG2o2D(back);
  EXPECT_EQ(pg2.initial.size(), pg.initial.size());
  EXPECT_EQ(pg2.graph.factors().size(), pg.graph.factors().size());
  EXPECT_NEAR(pg2.graph.chi2(pg2.initial), pg.graph.chi2(pg.initial), 1e-9);
}

}  // namespace
}  // namespace sparsam
