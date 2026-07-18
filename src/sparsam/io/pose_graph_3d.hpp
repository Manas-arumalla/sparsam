#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <istream>
#include <sstream>
#include <string>

#include "sparsam/io/pose_graph_common.hpp"
#include "sparsam/slam/between_factor.hpp"

// 3D pose-graph reader: g2o VERTEX_SE3:QUAT / EDGE_SE3:QUAT
// (docs/design/06 §2). The fail-closed contract lives in
// pose_graph_common.hpp; this header owns only the format loop.

namespace sparsam::io {

using PoseGraph3D = PoseGraphT<SE3>;

namespace detail {

// File order is (qx qy qz qw) — w LAST; ours is w-first Hamilton with w ≥ 0
// canonicalization (doc 01 §4, applied by the SO3 constructor). A norm far
// from 1 is file corruption, not float dust — fail closed.
inline SO3 so3FromFileQuat(double qx, double qy, double qz, double qw, int lineNo) {
  const Eigen::Quaterniond q(qw, qx, qy, qz);
  if (std::abs(q.norm() - 1.0) > 1e-3) fail(lineNo, "quaternion norm far from 1");
  return SO3(q);
}

// The file's 6×6 Ω is over a translation-first error (x y z, then rotation).
// PROBE-PINNED 2026-07-11 (python/probe_m6_conventions.py vs
// gtsam.readG2o(is3D=True), single edge, distinct diagonal, pure-axis
// perturbations): identity mapping to our translation-first (ρ, φ) tangent,
// rotational coordinates = so(3) log — all six axes matched the prediction
// and GTSAM exactly (1.0…6.0), no quaternion-vector factor, no permutation.
// This function is the single named place the mapping lives; a dataset that
// pins differently changes the transform HERE and nowhere else.
inline Eigen::Matrix<double, 6, 6> omegaFromG2o3D(const Eigen::Matrix<double, 6, 6>& fileOmega) {
  return fileOmega;
}

}  // namespace detail

inline PoseGraph3D readG2o3D(std::istream& in) {
  PoseGraph3D out;
  std::string line;
  int lineNo = 0;
  while (std::getline(in, line)) {
    ++lineNo;
    std::istringstream ls(line);
    std::string tag;
    if (!(ls >> tag)) continue;  // blank line
    if (tag == "VERTEX_SE3:QUAT") {
      const long long id = detail::readId(ls, lineNo);
      double x = 0, y = 0, z = 0, qx = 0, qy = 0, qz = 0, qw = 1;
      if (!(ls >> x >> y >> z >> qx >> qy >> qz >> qw)) {
        detail::fail(lineNo, "malformed VERTEX_SE3:QUAT");
      }
      detail::requireLineEnd(ls, lineNo);
      detail::insertVertex(
          out, id, SE3(detail::so3FromFileQuat(qx, qy, qz, qw, lineNo), Eigen::Vector3d(x, y, z)),
          lineNo);
    } else if (tag == "EDGE_SE3:QUAT") {
      const long long i = detail::readId(ls, lineNo);
      const long long j = detail::readId(ls, lineNo);
      double x = 0, y = 0, z = 0, qx = 0, qy = 0, qz = 0, qw = 1;
      if (!(ls >> x >> y >> z >> qx >> qy >> qz >> qw)) {
        detail::fail(lineNo, "malformed EDGE_SE3:QUAT");
      }
      Eigen::Matrix<double, 6, 6> omega;
      for (int a = 0; a < 6; ++a) {  // 21 upper-triangular entries, row-major
        for (int b = a; b < 6; ++b) {
          double v = 0;
          if (!(ls >> v)) detail::fail(lineNo, "malformed EDGE_SE3:QUAT information");
          omega(a, b) = omega(b, a) = v;
        }
      }
      detail::requireLineEnd(ls, lineNo);
      if (i == j) detail::fail(lineNo, "self-loop edge");
      out.graph.emplace<BetweenFactor<SE3>>(
          static_cast<Key>(i), static_cast<Key>(j),
          SE3(detail::so3FromFileQuat(qx, qy, qz, qw, lineNo), Eigen::Vector3d(x, y, z)),
          detail::noiseFromInformation<6>(detail::omegaFromG2o3D(omega), lineNo));
    } else if (tag[0] == '#') {
      continue;  // comment
    } else {
      detail::fail(lineNo, "unknown tag '" + tag + "'");
    }
  }
  detail::finish(out);
  return out;
}

// Minimal 3D g2o writer (docs/design/06 §5): re-dumps the problem the bench
// actually solved — both the odometry file and the chordal-initialized
// variant hand the oracle byte-identical problems (M5 protocol).
inline void writeG2o3D(const PoseGraph3D& pg, std::ostream& os) {
  const auto oldPrecision = os.precision(17);
  for (const auto& [key, var] : pg.initial.map()) {
    const auto& pose = pg.initial.at<SE3>(key);
    const auto& q = pose.rotation().quaternion();
    os << "VERTEX_SE3:QUAT " << key << " " << pose.translation().x() << " "
       << pose.translation().y() << " " << pose.translation().z() << " " << q.x() << " " << q.y()
       << " " << q.z() << " " << q.w() << "\n";
  }
  for (const auto& f : pg.graph.factors()) {
    const auto* between = dynamic_cast<const BetweenFactor<SE3>*>(f.get());
    if (between == nullptr) continue;  // priors etc. are harness-side, not file content
    const SE3& z = between->measured();
    const auto& q = z.rotation().quaternion();
    const Eigen::MatrixXd w = between->noise().sqrtInformation();
    const Eigen::Matrix<double, 6, 6> omega = (w.transpose() * w);
    os << "EDGE_SE3:QUAT " << between->keys()[0] << " " << between->keys()[1] << " "
       << z.translation().x() << " " << z.translation().y() << " " << z.translation().z() << " "
       << q.x() << " " << q.y() << " " << q.z() << " " << q.w();
    for (int a = 0; a < 6; ++a) {
      for (int b = a; b < 6; ++b) os << " " << omega(a, b);
    }
    os << "\n";
  }
  os.precision(oldPrecision);
}

}  // namespace sparsam::io
