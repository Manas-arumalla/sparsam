// M5/M6 2D benchmark runner (docs/design/05, 06 §5): loads a 2D pose-graph
// dataset (g2o or TORO by extension), anchors the first pose (σ = 1e-3 — the
// same gauge the GTSAM comparison applies), runs GN and LM over
// SparseBackend(AMD) with median-of-5 timing (the benchmark protocol), and emits results +
// per-iteration histories + trajectories for the committed artifacts.
//
// Usage: pgo2d_bench <dataset> <outdir> [label] [--chordal]
//   <outdir>/<label>_results.csv        one row per (init, solver)
//   <outdir>/<label>_history_<row>.csv  per-iteration χ²/λ/accepted/seconds
//   <outdir>/<label>_traj_*.txt         x y theta per pose (key order)
//   <outdir>/<label>.g2o                re-dump: the oracle reads the SAME
//                                       problem (gitignored — dataset copies
//                                       are never committed)
//   --chordal adds gn_chordal/lm_chordal rows started from chordalInit (M6
//   regression vs the committed M5 plateaus) + <label>_chordal.g2o with the
//   chordal vertices so the oracle can start from the identical values.

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

#include "bench_util.hpp"
#include "sparsam/init/chordal.hpp"
#include "sparsam/io/pose_graph_2d.hpp"
#include "sparsam/linear/sparse_backend.hpp"

namespace {

using namespace sparsam;

void dumpTrajectory(const Values& v, const std::string& path) {
  auto os = bench::openOut(path);
  os.precision(12);
  for (const auto& [key, var] : v.map()) {
    const auto& pose = v.at<SE2>(key);
    os << pose.translation().x() << " " << pose.translation().y() << " " << pose.rotation().angle()
       << "\n";
  }
}

int run(const std::string& dataset, const std::string& outdir, const std::string& label,
        bool chordal) {
  std::ifstream file(dataset);
  if (!file) {
    std::fprintf(stderr, "dataset not found: %s\n", dataset.c_str());
    return 1;
  }
  const bool toro = dataset.size() > 6 && dataset.substr(dataset.size() - 6) == ".graph";
  auto pg = toro ? io::readToro2D(file) : io::readG2o2D(file);
  {
    auto g2oOut = bench::openOut(outdir + "/" + label + ".g2o");
    io::writeG2o2D(pg, g2oOut);  // identical problem for the GTSAM oracle
    if (!g2oOut.good()) throw std::runtime_error("write failed: " + label + ".g2o");
  }
  io::anchorFirstPose(pg);  // σ = 1e-3, matched in the oracle run
  std::fprintf(stderr, "%s: %zu poses, %zu factors\n", label.c_str(), pg.initial.size(),
               pg.graph.factors().size());
  dumpTrajectory(pg.initial, outdir + "/" + label + "_traj_initial.txt");

  auto csv = bench::openOut(outdir + "/" + label + "_results.csv");
  bench::writeCsvHeader(csv);

  SolverParams p;
  p.maxIterations = 200;

  const auto runRows = [&](const Values& initial, const char* gnName, const char* lmName) {
    bench::runSolverPair(csv, label, outdir, pg.graph, initial, p, gnName, lmName, dumpTrajectory);
  };

  runRows(pg.initial, "gn", "lm");

  if (chordal) {
    const Key anchor = pg.initial.map().begin()->first;
    const Values chordalValues =
        init::chordalInit<SE2>(pg.graph, anchor, pg.initial.at<SE2>(anchor));
    dumpTrajectory(chordalValues, outdir + "/" + label + "_traj_chordal_init.txt");
    {  // identical chordal-initialized problem for the oracle
      io::PoseGraph2D chordalPg{pg.graph, chordalValues};
      auto out = bench::openOut(outdir + "/" + label + "_chordal.g2o");
      io::writeG2o2D(chordalPg, out);
      if (!out.good()) throw std::runtime_error("write failed: " + label + "_chordal.g2o");
    }
    runRows(chordalValues, "gn_chordal", "lm_chordal");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: pgo2d_bench <dataset> <outdir> [label] [--chordal]\n");
    return 2;
  }
  try {
    const std::string dataset = argv[1];
    bool chordal = false;
    std::string label;
    for (int a = 3; a < argc; ++a) {
      const std::string arg = argv[a];
      if (arg == "--chordal") {
        chordal = true;
      } else if (arg.rfind("--", 0) == 0) {
        // A typo'd flag must not silently become the label and drop the
        // chordal rows (M6 review).
        std::fprintf(stderr, "unknown flag: %s\n", arg.c_str());
        return 2;
      } else {
        label = arg;
      }
    }
    if (label.empty()) {
      label = dataset.substr(dataset.find_last_of('/') + 1,
                             dataset.find_last_of('.') - dataset.find_last_of('/') - 1);
    }
    bench::checkLabel(label);
    return run(dataset, argv[2], label, chordal);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pgo2d_bench: %s\n", e.what());
    return 1;
  }
}
