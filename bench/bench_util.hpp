#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "sparsam/linear/sparse_backend.hpp"
#include "sparsam/nonlinear/solvers.hpp"

// Shared bench plumbing for pgo2d_bench / pgo3d_bench (docs/design/06 §5):
// fail-loud streams, RFC-4180 quoting, the benchmark protocol median-of-5 timing with
// bitwise-χ² rep agreement, per-iteration history dumps, and the results-CSV
// row format. Group-specific pieces (readers, trajectory dumps) stay in the
// per-bench sources.

namespace sparsam::bench {

constexpr int kTimingReps = 5;  // the benchmark protocol: wall-clock = median of 5 runs

// Silent write failure poisons the comparison downstream: a stale .g2o dump
// would hand the oracle a different problem than sparsam solved (M5 review).
inline std::ofstream openOut(const std::string& path) {
  std::ofstream os(path);
  if (!os) throw std::runtime_error("cannot open for writing: " + path);
  return os;
}

// RFC 4180: a quoted field doubles embedded quotes.
inline std::string csvQuoted(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    out += c;
    if (c == '"') out += '"';
  }
  out += '"';
  return out;
}

inline void writeHistory(const SolverResult& res, const std::string& path) {
  auto os = openOut(path);
  os.precision(17);
  os << "iteration,chi2,lambda,accepted,seconds\n";
  for (const auto& r : res.history) {
    os << r.iteration << "," << r.chi2 << "," << r.lambda << "," << r.accepted << "," << r.seconds
       << "\n";
  }
  os.flush();
  if (!os.good()) throw std::runtime_error("write failed: " + path);
}

// Labels feed unquoted into CSV rows and into artifact filenames — a comma
// or quote would silently corrupt the committed record (M6 review).
inline void checkLabel(const std::string& label) {
  if (label.empty() || label.find_first_of(",\"/") != std::string::npos) {
    throw std::runtime_error("invalid label: '" + label + "'");
  }
}

struct TimedResult {
  SolverResult res;
  double median = 0, min = 0, max = 0;
};

// The solvers are deterministic — reps must agree bitwise on χ², or the
// reported result does not describe the timed runs.
//
// Timing policy (M6 protocol amendment): CONVERGED rows get
// the benchmark protocol's median-of-5; rows that fail (diverge or hit the iteration cap)
// are timed ONCE — their wall time is the cost of a failure at matched
// criteria, not a performance claim, and a 200-iteration LM stall on a
// 3D-lattice fill pattern costs ~an hour per extra rep for no information.
template <typename RunOnce>
TimedResult timedReps(const char* solver, RunOnce&& runOnce) {
  TimedResult out;
  std::array<double, kTimingReps> secs{};
  int reps = kTimingReps;
  for (int rep = 0; rep < reps; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    SolverResult r = runOnce();
    secs[rep] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rep == 0) {
      out.res = std::move(r);
      if (!out.res.converged) reps = 1;
    } else if (r.chi2 != out.res.chi2) {
      throw std::runtime_error(std::string(solver) + ": chi2 varies across timing reps");
    }
  }
  std::sort(secs.begin(), secs.begin() + reps);
  out.median = secs[reps / 2];
  out.min = secs[0];
  out.max = secs[reps - 1];
  return out;
}

inline void writeCsvHeader(std::ostream& csv) {
  csv << "dataset,solver,chi2_init,chi2_final,iterations,converged,message,"
         "seconds_median,seconds_min,seconds_max\n";
  csv.precision(17);
}

inline void writeCsvRow(std::ostream& csv, const std::string& label, const char* solver,
                        double chi2Init, const TimedResult& t) {
  csv << label << "," << solver << "," << chi2Init << "," << t.res.chi2 << "," << t.res.iterations
      << "," << t.res.converged << "," << csvQuoted(t.res.message) << "," << t.median << ","
      << t.min << "," << t.max << "\n";
  std::fprintf(stderr, "%s/%s: %s after %d iters, chi2 %.6e, median %.3f s [%.3f, %.3f]\n",
               label.c_str(), solver, t.res.message.c_str(), t.res.iterations, t.res.chi2, t.median,
               t.min, t.max);
}

// The protocol-bearing row shape shared by the 2D/3D benches (M6 review:
// it had forked once already): {GN, LM} over a fresh SparseBackend(AMD) per
// rep, timedReps policy, CSV row + per-iteration history + trajectory dump.
template <typename DumpTrajectory>
void runSolverPair(std::ostream& csv, const std::string& label, const std::string& outdir,
                   const FactorGraph& graph, const Values& initial, const SolverParams& params,
                   const char* gnName, const char* lmName, DumpTrajectory&& dumpTrajectory) {
  const double chi2Init = graph.chi2(initial);
  std::fprintf(stderr, "%s: chi2_init(%s) %.17g\n", label.c_str(), gnName, chi2Init);
  const auto row = [&](const char* solver, auto&& runOnce) {
    const auto timed = timedReps(solver, runOnce);
    writeCsvRow(csv, label, solver, chi2Init, timed);
    writeHistory(timed.res, outdir + "/" + label + "_history_" + solver + ".csv");
    dumpTrajectory(timed.res.values, outdir + "/" + label + "_traj_" + solver + ".txt");
  };
  row(gnName, [&] {
    linear::SparseBackend backend(linear::OrderingChoice::Amd);
    return GaussNewtonT<linear::SparseBackend>(params).optimize(graph, initial, backend);
  });
  row(lmName, [&] {
    linear::SparseBackend backend(linear::OrderingChoice::Amd);
    return LevenbergMarquardtT<linear::SparseBackend>(params).optimize(graph, initial, backend);
  });
}

}  // namespace sparsam::bench
