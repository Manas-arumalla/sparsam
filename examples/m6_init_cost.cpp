// Standalone chordal-init cost + reproducibility probe (docs/benchmarks/m6.md
// "Chordal initialization cost"): the bench solver rows
// exclude the initializer's own time, so it is measured here — median of 5,
// plus the χ² of the chordal-initialized problem (the anchored graph) so the
// published init-cost table and the CSV chi2_init columns are regenerable
// from committed code.
//
// Usage: m6_init_cost   (expects data/ from scripts/fetch_datasets.sh)

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

#include "sparsam/init/chordal.hpp"
#include "sparsam/io/pose_graph_2d.hpp"
#include "sparsam/io/pose_graph_3d.hpp"

namespace {

using namespace sparsam;

template <typename G, typename Reader>
void probe(const char* label, const char* path, Reader read) {
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "%s: dataset not found (%s) — run scripts/fetch_datasets.sh\n", label,
                 path);
    return;
  }
  auto pg = read(f);
  const Key anchor = pg.initial.map().begin()->first;
  std::vector<double> secs;
  Values values;
  for (int rep = 0; rep < 5; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    values = init::chordalInit<G>(pg.graph, anchor, pg.initial.template at<G>(anchor));
    secs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(secs.begin(), secs.end());
  io::anchorFirstPose(pg);  // χ² under the same anchored graph the bench uses
  std::printf("%s: chordal init median %.3f s [%.3f, %.3f], chi2(init) %.17g\n", label, secs[2],
              secs[0], secs[4], pg.graph.chi2(values));
}

}  // namespace

int main() {
  probe<SE3>("sphere-a", "data/pgo3d/sphere_bignoise_vertex3.g2o", io::readG2o3D);
  probe<SE3>("torus", "data/pgo3d/torus3D.g2o", io::readG2o3D);
  probe<SE3>("cube", "data/pgo3d/grid3D.g2o", io::readG2o3D);
  probe<SE3>("garage", "data/pgo3d/parking-garage.g2o", io::readG2o3D);
  probe<SE2>("m3500b", "data/pgo2d/input_M3500b_g2o.g2o", io::readG2o2D);
  probe<SE2>("intel", "data/pgo2d/input_INTEL_g2o.g2o", io::readG2o2D);
  probe<SE2>("mit", "data/pgo2d/input_MITb_g2o.g2o", io::readG2o2D);
  return 0;
}
