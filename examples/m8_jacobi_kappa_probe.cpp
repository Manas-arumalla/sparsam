// M8 Jacobi-scaling κ probe (docs/math/07 §5, §8 row 6): on a mis-scaled
// synthetic BA system — the BAL parameterization is naturally mis-scaled
// (focal lengths ~1.5, k₂ ~1e-3, rotations ~1, and k₂'s ‖p‖⁴ column is
// near-null on a small FOV — measured in the doc 07 §8 fixture note) —
// report the spectral condition number of the DAMPED system H + λI before
// and after the symmetric Jacobi scaling D(H + λI)D, D = diag(H+λI)^{-1/2}.
// The numbers in docs/benchmarks/m8.md regenerate from this binary.
//
// The probe intentionally uses the RAW fixture (camera-0 anchor only, no
// Tikhonov regularizers): that is the conditioning a real damped BA solve
// faces. Eigen's SelfAdjointEigenSolver is probe-side instrumentation, not
// solver machinery: ADR-5's decomposition ban binds src/ only (the dependency policy
// assigns examples/ no tier — journaled at the M8 exit review, review finding A-G2);
// the backend itself never eigendecomposes anything.

#include <Eigen/Eigenvalues>

#include <cstdio>
#include <random>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/slam/prior_factor.hpp"
#include "sparsam/slam/snavely_projection_factor.hpp"

namespace {

using namespace sparsam;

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

double cond(const Eigen::MatrixXd& m) {
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(m, Eigen::EigenvaluesOnly);
  return es.eigenvalues()(es.eigenvalues().size() - 1) / es.eigenvalues()(0);
}

}  // namespace

int main() {
  std::mt19937_64 rng(1102);  // the test fixture's seed
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const int nc = 4, np = 25;
  Values truth;
  for (int c = 0; c < nc; ++c) {
    const double a = 2.0 * M_PI * c / nc;
    const Eigen::Vector3d center(6.0 * std::cos(a) + 0.3 * u(rng), 6.0 * std::sin(a) + 0.3 * u(rng),
                                 1.0 * u(rng));
    truth.insert(static_cast<Key>(c),
                 BalCamera(lookAt(center),
                           Eigen::Vector3d(1.5 + 0.5 * u(rng), 0.02 * u(rng), 0.002 * u(rng))));
  }
  for (int p = 0; p < np; ++p) {
    truth.insert(static_cast<Key>(nc + p),
                 Eigen::Vector3d(2.0 * u(rng), 2.0 * u(rng), 2.0 * u(rng)));
  }
  const SharedNoise pixel = GaussianNoise::Sigmas(Eigen::Vector2d(1, 1));
  FactorGraph g;
  std::uniform_int_distribution<int> pickCam(0, nc - 1);
  for (int p = 0; p < np; ++p) {
    const int c0 = p % nc;
    const int c1 = (c0 + 1 + pickCam(rng) % (nc - 1)) % nc;
    for (const int c : {c0, c1}) {
      const SnavelyProjectionFactor probe(static_cast<Key>(c), static_cast<Key>(nc + p),
                                          Eigen::Vector2d::Zero(), pixel);
      const Eigen::VectorXd u2 = probe.evaluate(truth, nullptr);
      g.emplace<SnavelyProjectionFactor>(static_cast<Key>(c), static_cast<Key>(nc + p),
                                         Eigen::Vector2d(u2), pixel);
    }
  }
  Eigen::VectorXd sig(9);
  sig.setConstant(1e-3);
  g.emplace<PriorFactor<BalCamera>>(0, truth.at<BalCamera>(0), GaussianNoise::Sigmas(sig));

  Eigen::VectorXd d(truth.dim());
  for (Eigen::Index i = 0; i < d.size(); ++i) d(i) = 0.05 * u(rng);
  const Values values = truth.retract(d);

  Eigen::MatrixXd h;
  Eigen::VectorXd b;
  g.linearizeDense(values, h, b);

  std::printf("raw synthetic BA (nc=%d np=%d, camera-0 anchor only), dim %ld\n", nc, np,
              static_cast<long>(h.rows()));
  std::printf("%-10s %-14s %-14s %s\n", "lambda", "kappa(H+lI)", "kappa(D(H+lI)D)", "improvement");
  for (const double lambda : {1e-6, 1e-3, 1.0}) {
    Eigen::MatrixXd damped = h;
    damped.diagonal().array() += lambda;
    const double k0 = cond(damped);
    const Eigen::VectorXd dscale = damped.diagonal().array().rsqrt();
    const Eigen::MatrixXd scaled = dscale.asDiagonal() * damped * dscale.asDiagonal();
    const double k1 = cond(scaled);
    std::printf("%-10.0e %-14.3e %-14.3e %.1fx\n", lambda, k0, k1, k0 / k1);
  }
  return 0;
}
