// m3500c chordal-collapse diagnostic (docs/benchmarks/m6.md "Losses",
// m6.md): reproduces the relaxed rotation-field block-norm
// distribution showing the field decays to numerical zero away from the
// anchor at σ_R = 0.3 — the reason chordalInit fail-closes on this dataset.
// Reuses chordalInit's own assembly path (ChordalTraits + BlockLs).
//
// Usage: m6_m3500c_probe [path/to/input_M3500c_g2o.g2o]

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <vector>

#include "sparsam/init/chordal.hpp"
#include "sparsam/io/pose_graph_2d.hpp"

namespace {

using namespace sparsam;

int run(const char* path) {
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "dataset not found: %s — run scripts/fetch_datasets.sh\n", path);
    return 1;
  }
  auto pg = io::readG2o2D(f);

  // The rotation LS exactly as chordalInit<SE2> assembles it (doc 05 §1.4).
  struct Edge {
    Key i, j;
    const SE2* z;
  };
  std::vector<Edge> edges;
  std::map<Key, int> index;
  for (const auto& fac : pg.graph.factors()) {
    const auto* between = dynamic_cast<const BetweenFactor<SE2>*>(fac.get());
    if (between == nullptr) continue;
    edges.push_back({between->keys()[0], between->keys()[1], &between->measured()});
    index.emplace(between->keys()[0], 0);
    index.emplace(between->keys()[1], 0);
  }
  int next = 0;
  for (auto& [key, idx] : index) idx = next++;
  const int n = next;
  const int anchor = 0;
  std::vector<std::pair<int, int>> patternEdges;
  for (const auto& e : edges) patternEdges.emplace_back(index.at(e.i), index.at(e.j));

  init::detail::BlockLs rot(n, 2, patternEdges);
  Eigen::VectorXd c = Eigen::VectorXd::Zero(2 * n);
  const Eigen::MatrixXd id2 = Eigen::MatrixXd::Identity(2, 2);
  rot.addDiag(anchor, id2);
  c.segment(2 * anchor, 2) = Eigen::Vector2d(1, 0);
  for (const auto& e : edges) {
    const int i = index.at(e.i);
    const int j = index.at(e.j);
    const Eigen::MatrixXd b = init::detail::ChordalTraits<SE2>::edgeMatrix(*e.z);
    if (i == anchor) {
      rot.addDiag(j, id2);
      c.segment(2 * j, 2) += b * Eigen::Vector2d(1, 0);
    } else if (j == anchor) {
      rot.addDiag(i, id2);
      c.segment(2 * i, 2) += b.transpose() * Eigen::Vector2d(1, 0);
    } else {
      rot.addDiag(i, id2);
      rot.addDiag(j, id2);
      rot.addOff(i, j, -b.transpose());
    }
  }
  rot.factor();
  const Eigen::VectorXd x = rot.solve(c);

  std::vector<double> norms(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) norms[static_cast<std::size_t>(k)] = x.segment<2>(2 * k).norm();
  std::sort(norms.begin(), norms.end());
  std::printf("relaxed 2D rotation-block norms (%d nodes):\n", n);
  std::printf("  min %.3e  p1 %.3e  p10 %.3e  median %.3e  max %.3e\n", norms[0],
              norms[static_cast<std::size_t>(n / 100)], norms[static_cast<std::size_t>(n / 10)],
              norms[static_cast<std::size_t>(n / 2)], norms[static_cast<std::size_t>(n - 1)]);
  const auto below = [&](double t) {
    return static_cast<int>(
        std::count_if(norms.begin(), norms.end(), [t](double v) { return v < t; }));
  };
  std::printf("  nodes with norm < 1e-12: %d;  < 1e-3: %d;  < 0.05: %d\n", below(1e-12),
              below(1e-3), below(0.05));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  return run(argc > 1 ? argv[1] : "data/pgo2d/input_M3500c_g2o.g2o");
}
