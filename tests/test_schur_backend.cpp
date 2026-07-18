#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "factor_gate.hpp"
#include "lie_test_utils.hpp"
#include "sparsam/linear/dense_backend.hpp"
#include "sparsam/linear/schur_backend.hpp"
#include "sparsam/nonlinear/solvers.hpp"
#include "sparsam/slam/prior_factor.hpp"
#include "sparsam/slam/snavely_projection_factor.hpp"

// SchurBackend contract (docs/math/07 §8 rows 4–7): elimination is EXACT —
// Schur-vs-direct δ to 1e−10 (the M4 backend-equivalence pattern), damped
// across λ, Jacobi-scaling invariant; plus synthetic BA recovery end-to-end.

namespace sparsam {
namespace {

using testing::expectFactorGate;
using testing::randomNoise;
using testing::randomSe3Tangent;

struct Synthetic {
  FactorGraph graph;
  Values values;  // perturbed (the linearization point)
  Values truth;   // noise-free ground truth
  int numCameras = 0;
};

// Unary 3-dof point prior (r = x − prior, J = I) — the point-side unary the
// backend supports; also exercises the hpp_/bp_ unary route in linearize.
class PointPrior : public Factor {
 public:
  PointPrior(Key key, const Eigen::Vector3d& prior, SharedNoise noise)
      : Factor({key}, std::move(noise)), prior_(prior) {}
  Eigen::VectorXd evaluate(const Values& v,
                           std::vector<Eigen::MatrixXd>* jacobians) const override {
    if (jacobians != nullptr) {
      jacobians->resize(1);
      (*jacobians)[0] = Eigen::Matrix3d::Identity();
    }
    return v.at<Eigen::Vector3d>(keys_[0]) - prior_;
  }

 private:
  Eigen::Vector3d prior_;
};

// World→camera pose with the camera at `c` and its −z (BAL viewing) axis
// aimed at the origin: camera +z along c, x̂ = up × ẑ, R_cw = [x y z]ᵀ.
SE3 lookAt(const Eigen::Vector3d& c) {
  const Eigen::Vector3d zc = c.normalized();
  Eigen::Vector3d up(0, 0, 1);
  if (std::abs(up.dot(zc)) > 0.9) up = Eigen::Vector3d(0, 1, 0);
  const Eigen::Vector3d xc = up.cross(zc).normalized();
  const Eigen::Vector3d yc = zc.cross(xc);
  Eigen::Matrix3d rwc;
  rwc.col(0) = xc;
  rwc.col(1) = yc;
  rwc.col(2) = zc;
  const Eigen::Matrix3d rcw = rwc.transpose();
  return SE3(SO3(Eigen::Quaterniond(rcw)), -rcw * c);
}

// Cameras on a radius-6 ring looking at a point cloud in [−2,2]³ (look-at
// construction — wide baselines, all points in front); observations from the
// TRUTH (noise-free), values = truth perturbed. Round-robin c0 = p mod nc
// guarantees every camera observes points. Camera 0 carries the strong gauge
// anchor, and every variable gets a weak (σ = 10) Tikhonov prior AT TRUTH:
// the raw monocular problem is numerically singular at λ = 0 — the 7-dof
// similarity gauge leaves scale free even with camera 0 fixed, and k₂
// (4th order in ‖p‖ ≤ ~0.8) is near-unobservable on a synthetic this small
// (measured: min eig ~1e−13 vs max ~1e6). The regularizers make the λ = 0
// row of the doc 07 §8 contract well-posed without touching the Schur
// structure, and being centered at truth they keep χ²(truth) = 0.
Synthetic makeBa(std::mt19937_64& rng, int nc, int np, double perturb) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Synthetic out;
  out.numCameras = nc;
  for (int c = 0; c < nc; ++c) {
    const double a = 2.0 * M_PI * c / nc;
    const Eigen::Vector3d center(6.0 * std::cos(a) + 0.3 * u(rng), 6.0 * std::sin(a) + 0.3 * u(rng),
                                 1.0 * u(rng));
    out.truth.insert(static_cast<Key>(c),
                     BalCamera(lookAt(center),
                               Eigen::Vector3d(1.5 + 0.5 * u(rng), 0.02 * u(rng), 0.002 * u(rng))));
  }
  for (int p = 0; p < np; ++p) {
    out.truth.insert(static_cast<Key>(nc + p),
                     Eigen::Vector3d(2.0 * u(rng), 2.0 * u(rng), 2.0 * u(rng)));
  }
  const SharedNoise pixel = GaussianNoise::Sigmas(Eigen::Vector2d(1, 1));
  std::uniform_int_distribution<int> pickCam(0, nc - 1);
  for (int p = 0; p < np; ++p) {
    const int c0 = p % nc;
    const int c1 = (c0 + 1 + pickCam(rng) % (nc - 1)) % nc;
    for (const int c : {c0, c1}) {
      const SnavelyProjectionFactor probe(static_cast<Key>(c), static_cast<Key>(nc + p),
                                          Eigen::Vector2d::Zero(), pixel);
      const Eigen::VectorXd u2 = probe.evaluate(out.truth, nullptr);  // = projection
      out.graph.emplace<SnavelyProjectionFactor>(static_cast<Key>(c), static_cast<Key>(nc + p),
                                                 Eigen::Vector2d(u2), pixel);
    }
  }
  Eigen::VectorXd sig(9);
  sig.setConstant(1e-3);
  out.graph.emplace<PriorFactor<BalCamera>>(0, out.truth.at<BalCamera>(0),
                                            GaussianNoise::Sigmas(sig));
  Eigen::VectorXd reg(9);
  reg.setConstant(10.0);
  for (int c = 0; c < nc; ++c) {
    out.graph.emplace<PriorFactor<BalCamera>>(static_cast<Key>(c), out.truth.at<BalCamera>(c),
                                              GaussianNoise::Sigmas(reg));
  }
  for (int p = 0; p < np; ++p) {
    out.graph.emplace<PointPrior>(static_cast<Key>(nc + p),
                                  out.truth.at<Eigen::Vector3d>(static_cast<Key>(nc + p)),
                                  GaussianNoise::Sigmas(Eigen::Vector3d(10, 10, 10)));
  }
  Eigen::VectorXd d(out.truth.dim());
  for (Eigen::Index i = 0; i < d.size(); ++i) d(i) = perturb * u(rng);
  out.values = out.truth.retract(d);
  return out;
}

TEST(SchurBackend, PriorFactorBalCameraGate) {  // the gauge anchor's Jacobian
  std::mt19937_64 rng(1101);
  for (int i = 0; i < 200; ++i) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const BalCamera prior(SE3::exp(randomSe3Tangent(rng, -2, 2)),
                          Eigen::Vector3d(1.0 + 0.5 * u(rng), 0.1 * u(rng), 0.01 * u(rng)));
    const PriorFactor<BalCamera> f(3, prior, randomNoise(rng, 9));
    Values v;
    v.insert(3, BalCamera(SE3::exp(randomSe3Tangent(rng, -2, 2)),
                          Eigen::Vector3d(1.0 + 0.5 * u(rng), 0.1 * u(rng), 0.01 * u(rng))));
    expectFactorGate(f, v);
  }
}

TEST(SchurBackend, MatchesDenseSolve) {  // rows 4–5: the money test
  std::mt19937_64 rng(1102);
  for (int trial = 0; trial < 5; ++trial) {
    auto ba = makeBa(rng, 4, 25, 0.05);
    linear::SchurBackend schur(ba.numCameras);
    linear::DenseBackend dense;
    const double costS = schur.linearize(ba.graph, ba.values);
    const double costD = dense.linearize(ba.graph, ba.values);
    EXPECT_NEAR(costS, costD, 1e-10 * std::max(1.0, costD));
    EXPECT_LT((schur.b() - dense.b()).cwiseAbs().maxCoeff(),
              1e-10 * std::max(1.0, dense.b().cwiseAbs().maxCoeff()));
    EXPECT_NEAR(schur.maxDiagonal(), dense.maxDiagonal(),
                1e-10 * std::max(1.0, dense.maxDiagonal()));
    for (const double lambda : {0.0, 1e-6, 1.0, 1e6}) {
      Eigen::VectorXd ds, dd;
      ASSERT_TRUE(schur.solveDamped(lambda, ds));
      ASSERT_TRUE(dense.solveDamped(lambda, dd));
      const double scale = std::max(1.0, dd.cwiseAbs().maxCoeff());
      EXPECT_LT((ds - dd).cwiseAbs().maxCoeff() / scale, 1e-10) << "lambda " << lambda;
    }
  }
}

TEST(SchurBackend, JacobiScalingInvariance) {  // row 6
  std::mt19937_64 rng(1103);
  auto ba = makeBa(rng, 4, 25, 0.05);
  linear::SchurBackend on(ba.numCameras, true);
  linear::SchurBackend off(ba.numCameras, false);
  on.linearize(ba.graph, ba.values);
  off.linearize(ba.graph, ba.values);
  Eigen::VectorXd dOn, dOff;
  ASSERT_TRUE(on.solveDamped(1e-3, dOn));
  ASSERT_TRUE(off.solveDamped(1e-3, dOff));
  const double scale = std::max(1.0, dOff.cwiseAbs().maxCoeff());
  EXPECT_LT((dOn - dOff).cwiseAbs().maxCoeff() / scale, 1e-8);
}

TEST(SchurBackend, SyntheticBaRecovery) {  // row 7
  std::mt19937_64 rng(1104);
  auto ba = makeBa(rng, 6, 40, 0.02);
  SolverParams p;
  p.maxIterations = 100;
  linear::SchurBackend backend(ba.numCameras);
  const auto res =
      LevenbergMarquardtT<linear::SchurBackend>(p).optimize(ba.graph, ba.values, backend);
  EXPECT_TRUE(res.converged) << res.message;
  EXPECT_LT(res.chi2, 1e-12);  // noise-free observations ⇒ exact optimum
}

TEST(SchurBackend, FailsClosed) {
  std::mt19937_64 rng(1105);
  auto ba = makeBa(rng, 3, 10, 0.05);
  {  // extra unary priors are inside the supported structure
    FactorGraph ok = ba.graph;
    ok.emplace<PriorFactor<BalCamera>>(1, ba.truth.at<BalCamera>(1), randomNoise(rng, 9));
    linear::SchurBackend s(ba.numCameras);
    EXPECT_NO_THROW(s.linearize(ok, ba.values));
  }
  {  // a camera-camera binary is outside this backend's structure
    FactorGraph bad = ba.graph;
    bad.emplace<SnavelyProjectionFactor>(0, 1, Eigen::Vector2d::Zero(),
                                         GaussianNoise::Sigmas(Eigen::Vector2d(1, 1)));
    linear::SchurBackend s(ba.numCameras);
    EXPECT_THROW(s.linearize(bad, ba.values), std::invalid_argument);
  }
  {                             // wrong partition dof
    linear::SchurBackend s(2);  // claims key 2 is a point, but it is a camera
    EXPECT_THROW(s.linearize(ba.graph, ba.values), std::invalid_argument);
  }
  {  // gapped keys satisfy the dof contract but must throw, not corrupt the
     // heap: point index = key − nc indexes observers_/bp_ (M8 review finding A-C1)
    FactorGraph g;
    Values v;
    v.insert(0, ba.truth.at<BalCamera>(0));
    v.insert(5, Eigen::Vector3d(0, 0, 1));  // gap: np inferred 2, index 5-1=4
    v.insert(6, Eigen::Vector3d(0, 1, 0));
    g.emplace<SnavelyProjectionFactor>(0, 5, Eigen::Vector2d::Zero(),
                                       GaussianNoise::Sigmas(Eigen::Vector2d(1, 1)));
    linear::SchurBackend s(1);
    EXPECT_THROW(s.linearize(g, v), std::invalid_argument);
  }
  {  // a DIFFERENT graph after build must fail closed like SparseBackend,
     // not index cached structure out of bounds (M8 review finding A-C2)
    linear::SchurBackend s(ba.numCameras);
    s.linearize(ba.graph, ba.values);
    FactorGraph swapped = ba.graph;
    swapped.emplace<SnavelyProjectionFactor>(0, 1, Eigen::Vector2d::Zero(),
                                             GaussianNoise::Sigmas(Eigen::Vector2d(1, 1)));
    EXPECT_THROW(s.linearize(swapped, ba.values), std::logic_error);
  }
  {  // solveDamped before linearize throws instead of dereferencing null
     // structure (M8 review finding A-C3)
    linear::SchurBackend s(ba.numCameras);
    Eigen::VectorXd delta;
    EXPECT_THROW(s.solveDamped(1.0, delta), std::logic_error);
  }
  EXPECT_THROW(linear::SchurBackend(0), std::invalid_argument);
}

TEST(SchurBackend, DuplicateObservationsAndSparseCoverage) {  // M8 audit T2/T5
  // Duplicate (cam, pt) pairs are legitimate BAL content (design 08 §3) and
  // must ACCUMULATE in the shared slot; the makeBa generator never produces
  // them (c1 ≠ c0 by construction), so this locks the += path against the
  // DenseBackend on the identical graph.
  std::mt19937_64 rng(1106);
  auto ba = makeBa(rng, 4, 12, 0.05);
  const SharedNoise pixel = GaussianNoise::Sigmas(Eigen::Vector2d(1, 1));
  ba.graph.emplace<SnavelyProjectionFactor>(0, static_cast<Key>(ba.numCameras),
                                            Eigen::Vector2d(0.05, -0.02), pixel);
  linear::SchurBackend schur(ba.numCameras);
  linear::DenseBackend dense;
  const double costS = schur.linearize(ba.graph, ba.values);
  const double costD = dense.linearize(ba.graph, ba.values);
  EXPECT_NEAR(costS, costD, 1e-10 * std::max(1.0, costD));
  for (const double lambda : {1e-6, 1.0}) {
    Eigen::VectorXd ds, dd;
    ASSERT_TRUE(schur.solveDamped(lambda, ds));
    ASSERT_TRUE(dense.solveDamped(lambda, dd));
    const double scale = std::max(1.0, dd.cwiseAbs().maxCoeff());
    EXPECT_LT((ds - dd).cwiseAbs().maxCoeff() / scale, 1e-10) << "lambda " << lambda;
  }
}

}  // namespace
}  // namespace sparsam
