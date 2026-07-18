#pragma once

#include <Eigen/Core>
#include <cmath>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string>

#include "sparsam/graph/bal_camera.hpp"
#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/slam/snavely_projection_factor.hpp"

// BAL reader (docs/math/07 §6, docs/design/08 §3). Format: header
// `nc np no`; then no observation lines `cam_idx pt_idx u v`; then 9·nc
// camera parameters (w ∈ ℝ³ Rodrigues, t ∈ ℝ³, f, k₁, k₂ — whitespace/
// newline agnostic); then 3·np point coordinates. Key scheme (BINDING):
// cameras 0…nc−1, points nc…nc+np−1 — the Schur partition is `key >= nc`.
// Noise: unit pixel σ (BAL publishes no per-observation covariance —
// documented; matches Ceres' examples). Fail-closed: wrong counts, indices
// out of range, non-finite values, and trailing content all throw. Gauge-
// NEUTRAL as always — the bench anchors camera 0.

namespace sparsam::io {

struct BalProblem {
  FactorGraph graph;
  Values values;
  int numCameras = 0;
  int numPoints = 0;
};

namespace detail {

inline double readFinite(std::istream& in, const char* what) {
  double v = 0;
  if (!(in >> v)) throw std::runtime_error(std::string("bal: truncated ") + what);
  if (!std::isfinite(v)) throw std::runtime_error(std::string("bal: non-finite ") + what);
  return v;
}

}  // namespace detail

inline BalProblem readBal(std::istream& in) {
  BalProblem out;
  long long nc = 0, np = 0, no = 0;
  if (!(in >> nc >> np >> no)) throw std::runtime_error("bal: malformed header");
  if (nc <= 0 || np <= 0 || no <= 0) throw std::runtime_error("bal: non-positive header counts");
  constexpr long long kMax = std::numeric_limits<int>::max();
  if (nc > kMax || np > kMax || no > kMax) {
    throw std::runtime_error("bal: header count exceeds int range");
  }
  out.numCameras = static_cast<int>(nc);
  out.numPoints = static_cast<int>(np);

  const SharedNoise pixelNoise = GaussianNoise::Sigmas(Eigen::Vector2d(1.0, 1.0));
  for (long long k = 0; k < no; ++k) {
    long long cam = 0, pt = 0;
    if (!(in >> cam >> pt)) throw std::runtime_error("bal: truncated observation");
    if (cam < 0 || cam >= nc || pt < 0 || pt >= np) {
      throw std::runtime_error("bal: observation index out of range");
    }
    const double u = detail::readFinite(in, "observation");
    const double v = detail::readFinite(in, "observation");
    out.graph.emplace<SnavelyProjectionFactor>(static_cast<Key>(cam), static_cast<Key>(nc + pt),
                                               Eigen::Vector2d(u, v), pixelNoise);
  }
  for (long long c = 0; c < nc; ++c) {
    Eigen::Vector3d w, t, intr;
    for (int i = 0; i < 3; ++i) w(i) = detail::readFinite(in, "camera rotation");
    for (int i = 0; i < 3; ++i) t(i) = detail::readFinite(in, "camera translation");
    for (int i = 0; i < 3; ++i) intr(i) = detail::readFinite(in, "camera intrinsics");
    out.values.insert(static_cast<Key>(c), BalCamera(SE3(SO3::exp(w), t), intr));
  }
  for (long long p = 0; p < np; ++p) {
    Eigen::Vector3d x;
    for (int i = 0; i < 3; ++i) x(i) = detail::readFinite(in, "point");
    out.values.insert(static_cast<Key>(nc + p), x);
  }
  std::string extra;
  if (in >> extra) throw std::runtime_error("bal: trailing content '" + extra + "'");
  return out;
}

}  // namespace sparsam::io
