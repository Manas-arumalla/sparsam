#pragma once

#include <Eigen/Core>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>

#include "sparsam/io/pose_graph_common.hpp"
#include "sparsam/slam/between_factor.hpp"

// 2D pose-graph readers: g2o (VERTEX_SE2/EDGE_SE2) and TORO (VERTEX2/EDGE2).
// The fail-closed contract and gauge-neutral policy live in
// pose_graph_common.hpp (docs/design/06 §1); this header owns only the two
// format loops and the minimal writer.

namespace sparsam::io {

using PoseGraph2D = PoseGraphT<SE2>;

inline PoseGraph2D readG2o2D(std::istream& in) {
  PoseGraph2D out;
  std::string line;
  int lineNo = 0;
  while (std::getline(in, line)) {
    ++lineNo;
    std::istringstream ls(line);
    std::string tag;
    if (!(ls >> tag)) continue;  // blank line
    if (tag == "VERTEX_SE2") {
      const long long id = detail::readId(ls, lineNo);
      double x = 0, y = 0, th = 0;
      if (!(ls >> x >> y >> th)) detail::fail(lineNo, "malformed VERTEX_SE2");
      detail::requireLineEnd(ls, lineNo);
      detail::insertVertex(out, id, SE2(SO2(th), Eigen::Vector2d(x, y)), lineNo);
    } else if (tag == "EDGE_SE2") {
      const long long i = detail::readId(ls, lineNo);
      const long long j = detail::readId(ls, lineNo);
      double dx = 0, dy = 0, dth = 0;
      double i11 = 0, i12 = 0, i13 = 0, i22 = 0, i23 = 0, i33 = 0;
      if (!(ls >> dx >> dy >> dth >> i11 >> i12 >> i13 >> i22 >> i23 >> i33)) {
        detail::fail(lineNo, "malformed EDGE_SE2");
      }
      detail::requireLineEnd(ls, lineNo);
      if (i == j) detail::fail(lineNo, "self-loop edge");
      Eigen::Matrix3d omega;
      omega << i11, i12, i13, i12, i22, i23, i13, i23, i33;
      out.graph.emplace<BetweenFactor<SE2>>(static_cast<Key>(i), static_cast<Key>(j),
                                            SE2(SO2(dth), Eigen::Vector2d(dx, dy)),
                                            detail::noiseFromInformation<3>(omega, lineNo));
    } else if (tag[0] == '#') {
      continue;  // comment
    } else {
      detail::fail(lineNo, "unknown tag '" + tag + "'");
    }
  }
  detail::finish(out);
  return out;
}

// TORO 2D. EDGE2 information order per the TORO documentation:
// (ff fs ss rr fr sr) = Ω(0,0) Ω(0,1) Ω(1,1) Ω(2,2) Ω(0,2) Ω(1,2).
// Edge direction (from → to, measurement = pose of `to` in `from`'s frame,
// i.e. the g2o convention) is validated empirically on M10000: the wrong
// direction cannot reach dof-scale χ² (docs/design/05).
inline PoseGraph2D readToro2D(std::istream& in) {
  PoseGraph2D out;
  std::string line;
  int lineNo = 0;
  while (std::getline(in, line)) {
    ++lineNo;
    std::istringstream ls(line);
    std::string tag;
    if (!(ls >> tag)) continue;
    if (tag == "VERTEX2" || tag == "VERTEX") {
      const long long id = detail::readId(ls, lineNo);
      double x = 0, y = 0, th = 0;
      if (!(ls >> x >> y >> th)) detail::fail(lineNo, "malformed VERTEX2");
      detail::requireLineEnd(ls, lineNo);
      detail::insertVertex(out, id, SE2(SO2(th), Eigen::Vector2d(x, y)), lineNo);
    } else if (tag == "EDGE2" || tag == "EDGE") {
      const long long i = detail::readId(ls, lineNo);
      const long long j = detail::readId(ls, lineNo);
      double dx = 0, dy = 0, dth = 0;
      double ff = 0, fs = 0, ss = 0, rr = 0, fr = 0, sr = 0;
      if (!(ls >> dx >> dy >> dth >> ff >> fs >> ss >> rr >> fr >> sr)) {
        detail::fail(lineNo, "malformed EDGE2");
      }
      detail::requireLineEnd(ls, lineNo);
      if (i == j) detail::fail(lineNo, "self-loop edge");
      Eigen::Matrix3d omega;
      omega << ff, fs, fr, fs, ss, sr, fr, sr, rr;
      out.graph.emplace<BetweenFactor<SE2>>(static_cast<Key>(i), static_cast<Key>(j),
                                            SE2(SO2(dth), Eigen::Vector2d(dx, dy)),
                                            detail::noiseFromInformation<3>(omega, lineNo));
    } else if (tag[0] == '#') {
      continue;  // comment
    } else {
      detail::fail(lineNo, "unknown tag '" + tag + "'");
    }
  }
  detail::finish(out);
  return out;
}

// Minimal g2o writer: hands TORO datasets to baselines that read g2o only
// (byte-equivalent problem; the noise round-trips through the same Ω).
inline void writeG2o2D(const PoseGraph2D& pg, std::ostream& os) {
  const auto oldPrecision = os.precision(17);
  for (const auto& [key, var] : pg.initial.map()) {
    const auto& pose = pg.initial.at<SE2>(key);
    os << "VERTEX_SE2 " << key << " " << pose.translation().x() << " " << pose.translation().y()
       << " " << pose.rotation().angle() << "\n";
  }
  for (const auto& f : pg.graph.factors()) {
    const auto* between = dynamic_cast<const BetweenFactor<SE2>*>(f.get());
    if (between == nullptr) continue;  // priors etc. are harness-side, not file content
    const SE2& z = between->measured();
    const Eigen::MatrixXd w = between->noise().sqrtInformation();
    const Eigen::Matrix3d omega = (w.transpose() * w);
    os << "EDGE_SE2 " << between->keys()[0] << " " << between->keys()[1] << " "
       << z.translation().x() << " " << z.translation().y() << " " << z.rotation().angle() << " "
       << omega(0, 0) << " " << omega(0, 1) << " " << omega(0, 2) << " " << omega(1, 1) << " "
       << omega(1, 2) << " " << omega(2, 2) << "\n";
  }
  os.precision(oldPrecision);
}

}  // namespace sparsam::io
