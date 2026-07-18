// M6 convention probe, sparsam side (docs/design/06 §3): reads a 3D g2o file
// and prints the gauge-neutral chi2 at the initial values. Driven by
// python/probe_m6_conventions.py against gtsam.readG2o(is3D=True).

#include <cstdio>
#include <exception>
#include <fstream>

#include "sparsam/io/pose_graph_3d.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: m6_probe <file.g2o>\n");
    return 2;
  }
  try {
    std::ifstream file(argv[1]);
    if (!file) {
      std::fprintf(stderr, "not found: %s\n", argv[1]);
      return 1;
    }
    const auto pg = sparsam::io::readG2o3D(file);
    std::printf("%.17g\n", pg.graph.chi2(pg.initial));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "m6_probe: %s\n", e.what());
    return 1;
  }
}
