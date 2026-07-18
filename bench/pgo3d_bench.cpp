// M6 3D benchmark runner (docs/design/06 §5): loads a 3D g2o pose graph,
// anchors the first pose (σ = 1e-3, matched in the oracle), and runs FOUR
// rows — {odometry, chordal} × {GN, LM} over SparseBackend(AMD) — with
// median-of-5 timing (the benchmark protocol). The odometry/chordal pair side by side is
// the M6 money experiment (doc 05 test 6).
//
// Usage: pgo3d_bench <dataset.g2o> <outdir> [label]
//   <outdir>/<label>_results.csv        one row per (init, solver)
//   <outdir>/<label>_history_<row>.csv  per-iteration χ²/λ/accepted/seconds
//   <outdir>/<label>_traj_*.txt         x y z qx qy qz qw per pose (key order)
//   <outdir>/<label>.g2o, <label>_chordal.g2o   re-dumps: the oracle runs the
//       SAME problems from the SAME two initial value sets (gitignored —
//       dataset copies are never committed)

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

#include "bench_util.hpp"
#include "sparsam/init/chordal.hpp"
#include "sparsam/io/pose_graph_3d.hpp"
#include "sparsam/linear/sparse_backend.hpp"

namespace {

using namespace sparsam;

void dumpTrajectory(const Values& v, const std::string& path) {
  auto os = bench::openOut(path);
  os.precision(12);
  for (const auto& [key, var] : v.map()) {
    const auto& pose = v.at<SE3>(key);
    const auto& q = pose.rotation().quaternion();
    os << pose.translation().x() << " " << pose.translation().y() << " " << pose.translation().z()
       << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
  }
}

int run(const std::string& dataset, const std::string& outdir, const std::string& label) {
  std::ifstream file(dataset);
  if (!file) {
    std::fprintf(stderr, "dataset not found: %s\n", dataset.c_str());
    return 1;
  }
  auto pg = io::readG2o3D(file);
  {
    auto g2oOut = bench::openOut(outdir + "/" + label + ".g2o");
    io::writeG2o3D(pg, g2oOut);  // identical problem for the GTSAM oracle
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

  const Key anchor = pg.initial.map().begin()->first;
  const Values chordalValues = init::chordalInit<SE3>(pg.graph, anchor, pg.initial.at<SE3>(anchor));
  dumpTrajectory(chordalValues, outdir + "/" + label + "_traj_chordal_init.txt");
  {  // identical chordal-initialized problem for the oracle
    io::PoseGraph3D chordalPg{pg.graph, chordalValues};
    auto out = bench::openOut(outdir + "/" + label + "_chordal.g2o");
    io::writeG2o3D(chordalPg, out);
    if (!out.good()) throw std::runtime_error("write failed: " + label + "_chordal.g2o");
  }
  runRows(chordalValues, "gn_chordal", "lm_chordal");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: pgo3d_bench <dataset.g2o> <outdir> [label]\n");
    return 2;
  }
  try {
    const std::string dataset = argv[1];
    const std::string label =
        argc > 3 ? argv[3]
                 : dataset.substr(dataset.find_last_of('/') + 1,
                                  dataset.find_last_of('.') - dataset.find_last_of('/') - 1);
    bench::checkLabel(label);
    return run(dataset, argv[2], label);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pgo3d_bench: %s\n", e.what());
    return 1;
  }
}
