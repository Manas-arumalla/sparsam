// M7 robustness bench (docs/design/07 §5, doc 06 §8): contaminates a pose
// graph with false loop closures (three patterns, fixed seeds), then runs
// {vanilla, huber, cauchy, gnc-gm, gnc-tls} over SparseBackend(AMD) and
// reports QUALITY metrics against the known truth: χ² over the true-inlier
// problem, precision/recall of inlier classification. One reference row per
// run: the outlier-free solve.
//
// Timing protocol note: robust rows are timed ONCE — this
// bench makes NO timing claims (quality is the story; performance records
// remain M5/M6). Thresholds c are fixed a priori at the 95% χ² quantile of
// the residual dof (doc 06 §2) — never tuned.
//
// Usage: pgo_robust_bench <dataset> <outdir> <label> --init=odometry|chordal
//                         [--resume|--overwrite] [--pattern=random|local|clustered]
//   <outdir>/<label>_robust_results.csv                 one row per config
//   (with --pattern=P: <outdir>/<label>_P_robust_results.csv instead)
//   <outdir>/<label>_<pattern>_<pct>.g2o                injected problem (gitignored)
//   <outdir>/<label>_<pattern>_<pct>_injection.csv      closure ordinals + truth
//
// Resume semantics: every (pattern, ratio, method) row is
// independently reproducible — injections are seeded per config
// (kBaseSeed + pattern·1000 + pct), never from a shared stream, and each
// block reloads the dataset fresh. `--resume` therefore appends to an
// existing results CSV and re-runs ONLY the missing rows (an `init-failed`
// row marks its whole block done — the same injection would poison chordal
// again). Without a flag, an existing results CSV is REFUSED (fail-closed:
// a fresh run used to truncate it silently — the M7 pause made that a
// 16-hour trap); `--overwrite` restores explicit truncation. A torn final
// line (kill mid-write) fails the resume parse loudly rather than being
// silently repaired.
//
// --pattern=P: run ONE injection pattern, writing to the
// pattern-scoped CSV, so the three patterns can run as parallel PROCESSES
// (per-config seeds make rows order- and process-independent; M7 makes no
// timing claims, so the added contention is protocol-covered). Each pattern
// run emits its own reference row (the outlier-free solve is
// pattern-independent); scripts/merge_robust_results.py concatenates the
// pattern CSVs into <label>_robust_results.csv, deduplicating it. Two
// processes must NEVER share one CSV (documented above) — the pattern scope
// is what makes parallelism safe.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "bench_util.hpp"
#include "inject_outliers.hpp"
#include "sparsam/init/chordal.hpp"
#include "sparsam/io/pose_graph_2d.hpp"
#include "sparsam/io/pose_graph_3d.hpp"
#include "sparsam/linear/sparse_backend.hpp"
#include "sparsam/nonlinear/gnc.hpp"

namespace {

using namespace sparsam;

constexpr double kC2d = 2.7955321496988927;  // √7.815 — 3-dof 95% χ² quantile
constexpr double kC3d = 3.5482389235736067;  // √12.59 — 6-dof 95% quantile
constexpr std::uint64_t kBaseSeed = 7000;    // committed (doc 06 §8)

constexpr const char* kCsvHeader =
    "dataset,pattern,ratio,method,init,converged,cost_final,chi2_final,"
    "chi2_true_inliers,precision_inlier,recall_inlier,seconds,outer_iters";

enum class CsvMode { Fresh, Resume, Overwrite };

std::string rowKey(const std::string& pattern, int pct, const std::string& method) {
  return pattern + "/" + std::to_string(pct) + "/" + method;
}

// Parse an existing results CSV into the set of completed row keys.
// Fail-closed: wrong header, wrong dataset label, a malformed (torn) line,
// or an init-mode mismatch throws with the line number — no silent repair.
// hadHeader distinguishes "no file" from "file with header but no rows":
// gating the header write on completed.empty() alone wrote a SECOND header
// into a header-only CSV and bricked every later resume (M8 exit review,
// review finding A-B1). Concurrent resumes of the same CSV are NOT supported (two
// appenders would duplicate rows).
struct ResumeState {
  std::set<std::string> done;
  bool hadHeader = false;
};

ResumeState loadCompletedRows(const std::string& path, const std::string& label,
                              const char* initName) {
  ResumeState st;
  std::ifstream in(path);
  if (!in) {
    return st;  // no file yet — resume degenerates to a fresh run
  }
  std::string line;
  if (!std::getline(in, line) || line != kCsvHeader) {
    throw std::runtime_error("resume: unexpected header in " + path);
  }
  st.hadHeader = true;
  int lineNo = 1;
  while (std::getline(in, line)) {
    ++lineNo;
    if (line.empty()) {
      continue;
    }
    std::vector<std::string> fields;
    std::size_t start = 0;
    for (std::size_t i = 0; i <= line.size(); ++i) {
      if (i == line.size() || line[i] == ',') {
        fields.push_back(line.substr(start, i - start));
        start = i + 1;
      }
    }
    if (fields.size() != 13) {
      throw std::runtime_error("resume: malformed line " + std::to_string(lineNo) + " in " + path +
                               " (torn write? trim it and retry)");
    }
    if (fields[0] != label) {
      throw std::runtime_error("resume: line " + std::to_string(lineNo) + " has dataset '" +
                               fields[0] + "', expected '" + label + "'");
    }
    // A row from the OTHER init mode must not mark this mode's work done —
    // that silently skipped an entire sweep (M8 review finding A-B2). The reference row
    // is init-dependent too (it is the outlier-free solve under this init).
    if (fields[4] != initName) {
      throw std::runtime_error("resume: line " + std::to_string(lineNo) + " has init '" +
                               fields[4] + "' but this run is --init=" + initName +
                               " — use a different outdir/label per init mode");
    }
    int pct = 0;
    try {
      pct = std::stoi(fields[2]);
    } catch (const std::exception&) {
      throw std::runtime_error("resume: malformed ratio on line " + std::to_string(lineNo) +
                               " in " + path + " (torn write? trim it and retry)");
    }
    st.done.insert(rowKey(fields[1], pct, fields[3]));
  }
  return st;
}

struct Metrics {
  bool converged = false;
  double cost = 0.0;
  double chi2 = 0.0;
  double chi2TrueInliers = 0.0;
  double precision = std::nan("");  // inlier classification (milestone M7)
  double recall = std::nan("");
  double seconds = 0.0;
  int outerIterations = 0;
};

double chi2OverTrueInliers(const FactorGraph& g, const Values& v,
                           const std::set<std::size_t>& outlierFactorIndices) {
  double sum = 0.0;
  for (std::size_t i = 0; i < g.factors().size(); ++i) {
    if (outlierFactorIndices.count(i) == 0) sum += g.factors()[i]->chi2(v);
  }
  return sum;
}

void classify(const std::vector<bool>& classifiedInlier, const std::vector<bool>& isOutlier,
              Metrics& m) {
  int trueInliersClassified = 0, classifiedInliers = 0, trueInliers = 0;
  for (std::size_t k = 0; k < isOutlier.size(); ++k) {
    if (!isOutlier[k]) ++trueInliers;
    if (classifiedInlier[k]) {
      ++classifiedInliers;
      if (!isOutlier[k]) ++trueInliersClassified;
    }
  }
  m.precision = classifiedInliers > 0
                    ? static_cast<double>(trueInliersClassified) / classifiedInliers
                    : std::nan("");
  m.recall = trueInliers > 0 ? static_cast<double>(trueInliersClassified) / trueInliers : 1.0;
}

template <typename G, typename Reader>
int runAll(Reader read, const std::string& dataset, const std::string& outdir,
           const std::string& label, bool chordalInitMode, CsvMode mode,
           const std::string& patternFilter) {
  const double c = G::kDof == 3 ? kC2d : kC3d;
  // --pattern=P scopes the CSV so three pattern processes never share a file.
  const std::string csvPath = outdir + "/" + label +
                              (patternFilter.empty() ? "" : "_" + patternFilter) +
                              "_robust_results.csv";
  const char* initName = chordalInitMode ? "chordal" : "odometry";

  ResumeState resume;
  if (mode == CsvMode::Resume) {
    resume = loadCompletedRows(csvPath, label, initName);
    std::fprintf(stderr, "%s: resume — %zu completed rows found\n", label.c_str(),
                 resume.done.size());
  } else if (mode == CsvMode::Fresh && std::ifstream(csvPath).good()) {
    throw std::runtime_error(csvPath + " exists — pass --resume to continue it or --overwrite " +
                             "to discard it (a fresh run used to truncate silently)");
  }
  const std::set<std::string>& completed = resume.done;
  std::ofstream csv(csvPath, mode == CsvMode::Resume ? std::ios::app : std::ios::trunc);
  if (!csv) {
    throw std::runtime_error("cannot open for writing: " + csvPath);
  }
  if (!resume.hadHeader) {
    csv << kCsvHeader << "\n";
  }
  csv.precision(17);
  const auto done = [&](const char* pattern, int pct, const char* method) {
    return completed.contains(rowKey(pattern, pct, method));
  };

  const auto emit = [&](const char* pattern, int pct, const char* method, const Metrics& m) {
    csv << label << "," << pattern << "," << pct << "," << method << "," << initName << ","
        << m.converged << "," << m.cost << "," << m.chi2 << "," << m.chi2TrueInliers << ","
        << m.precision << "," << m.recall << "," << m.seconds << "," << m.outerIterations << "\n";
    csv.flush();
    std::fprintf(stderr, "%s/%s/%d%%/%s: conv %d, chi2_true %.6e, P %.3f R %.3f, %.2fs\n",
                 label.c_str(), pattern, pct, method, m.converged, m.chi2TrueInliers, m.precision,
                 m.recall, m.seconds);
  };

  const auto loadFresh = [&]() {
    std::ifstream f(dataset);
    if (!f) throw std::runtime_error("dataset not found: " + dataset);
    return read(f);
  };

  // Reference: the outlier-free solve under this init mode.
  if (!done("none", 0, "reference")) {
    auto pg = loadFresh();
    io::anchorFirstPose(pg);
    const Key anchor = pg.initial.map().begin()->first;
    const Values init =
        chordalInitMode ? init::chordalInit<G>(pg.graph, anchor, pg.initial.template at<G>(anchor))
                        : pg.initial;
    Metrics m;
    const auto t0 = std::chrono::steady_clock::now();
    linear::SparseBackend backend(linear::OrderingChoice::Amd);
    SolverParams p;
    p.maxIterations = 200;
    const auto res =
        LevenbergMarquardtT<linear::SparseBackend>(p).optimize(pg.graph, init, backend);
    m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    m.converged = res.converged;
    m.cost = res.cost;
    m.chi2 = res.chi2;
    m.chi2TrueInliers = res.chi2;
    emit("none", 0, "reference", m);
  }

  const bench::InjectionPattern patterns[] = {bench::InjectionPattern::Random,
                                              bench::InjectionPattern::Local,
                                              bench::InjectionPattern::Clustered};
  const int ratios[] = {10, 20, 30, 40, 50, 60, 70, 80};

  for (const auto pattern : patterns) {
    const char* pnameFilterCheck = bench::patternName(pattern);
    if (!patternFilter.empty() && patternFilter != pnameFilterCheck) {
      continue;  // --pattern=P: this process owns exactly one pattern
    }
    for (const int pct : ratios) {
      const char* pname = bench::patternName(pattern);
      // Block-level skips: an init-failed row marks the whole block (the
      // deterministic injection would poison chordal identically), and a
      // block with all five method rows needs nothing — not even the dumps
      // (they are deterministic too, but skipping is what makes resume fast).
      const bool allMethodsDone = done(pname, pct, "vanilla") && done(pname, pct, "huber") &&
                                  done(pname, pct, "cauchy") && done(pname, pct, "gnc-gm") &&
                                  done(pname, pct, "gnc-tls");
      if (done(pname, pct, "init-failed") || allMethodsDone) {
        std::fprintf(stderr, "%s/%s/%d%%: resume — block complete, skipping\n", label.c_str(),
                     pname, pct);
        continue;
      }
      auto pg = loadFresh();
      const std::uint64_t seed =
          kBaseSeed + static_cast<std::uint64_t>(pattern) * 1000 + static_cast<std::uint64_t>(pct);
      auto injection = bench::injectOutliers<G>(pg, pattern, pct / 100.0, seed);

      {  // problem dump + truth for the GTSAM oracle (gitignored per policy)
        const std::string stem =
            outdir + "/" + label + "_" + bench::patternName(pattern) + "_" + std::to_string(pct);
        auto dump = bench::openOut(stem + ".g2o");
        if constexpr (G::kDof == 3) {
          io::writeG2o2D(pg, dump);
        } else {
          io::writeG2o3D(pg, dump);
        }
        auto tcsv = bench::openOut(stem + "_injection.csv");
        tcsv << "closure_edge_ordinal,is_outlier\n";
        for (std::size_t k = 0; k < injection.closureEdgeOrdinals.size(); ++k) {
          tcsv << injection.closureEdgeOrdinals[k] << "," << int(injection.isOutlier[k]) << "\n";
        }
      }

      io::anchorFirstPose(pg);
      std::set<std::size_t> outlierSet;
      for (std::size_t k = 0; k < injection.closureFactorIndices.size(); ++k) {
        if (injection.isOutlier[k]) outlierSet.insert(injection.closureFactorIndices[k]);
      }
      Values init;
      try {
        const Key anchor = pg.initial.map().begin()->first;
        init = chordalInitMode
                   ? init::chordalInit<G>(pg.graph, anchor, pg.initial.template at<G>(anchor))
                   : pg.initial;
      } catch (const std::exception& e) {  // chordal poisoned by outliers — failure row
        std::fprintf(stderr, "%s/%s/%d%%: chordal init FAILED (%s)\n", label.c_str(),
                     bench::patternName(pattern), pct, e.what());
        Metrics m;
        emit(bench::patternName(pattern), pct, "init-failed", m);
        continue;
      }

      SolverParams sp;
      sp.maxIterations = 200;

      // vanilla
      if (!done(pname, pct, "vanilla")) {
        Metrics m;
        const auto t0 = std::chrono::steady_clock::now();
        linear::SparseBackend backend(linear::OrderingChoice::Amd);
        const auto res =
            LevenbergMarquardtT<linear::SparseBackend>(sp).optimize(pg.graph, init, backend);
        m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        m.converged = res.converged;
        m.cost = res.cost;
        m.chi2 = res.chi2;
        m.chi2TrueInliers = chi2OverTrueInliers(pg.graph, res.values, outlierSet);
        emit(pname, pct, "vanilla", m);
      }

      // huber / cauchy: kernel on closures, classifier = w(e) at solution
      for (const auto& [name, kernel] :
           {std::pair<const char*, SharedKernel>{"huber", std::make_shared<const Huber>(c)},
            std::pair<const char*, SharedKernel>{"cauchy", std::make_shared<const Cauchy>(c)}}) {
        if (done(pname, pct, name)) {
          continue;
        }
        for (const auto idx : injection.closureFactorIndices) {
          pg.graph.factors()[idx]->setKernel(kernel);
        }
        Metrics m;
        const auto t0 = std::chrono::steady_clock::now();
        linear::SparseBackend backend(linear::OrderingChoice::Amd);
        const auto res =
            LevenbergMarquardtT<linear::SparseBackend>(sp).optimize(pg.graph, init, backend);
        m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (const auto idx : injection.closureFactorIndices) {
          pg.graph.factors()[idx]->setKernel(nullptr);
        }
        m.converged = res.converged;
        m.cost = res.cost;
        m.chi2 = res.chi2;
        m.chi2TrueInliers = chi2OverTrueInliers(pg.graph, res.values, outlierSet);
        std::vector<bool> classifiedInlier(injection.closureFactorIndices.size());
        for (std::size_t k = 0; k < injection.closureFactorIndices.size(); ++k) {
          const double e =
              std::sqrt(pg.graph.factors()[injection.closureFactorIndices[k]]->chi2(res.values));
          classifiedInlier[k] = kernel->weight(e) > 0.5;
        }
        classify(classifiedInlier, injection.isOutlier, m);
        emit(bench::patternName(pattern), pct, name, m);
      }

      // gnc-gm / gnc-tls
      for (const auto& [name, type] :
           {std::pair<const char*, GncKernelType>{"gnc-gm", GncKernelType::GemanMcClure},
            std::pair<const char*, GncKernelType>{"gnc-tls", GncKernelType::Tls}}) {
        if (done(pname, pct, name)) {
          continue;
        }
        GncParams gp;
        gp.kernel = type;
        gp.c = c;
        gp.inner = sp;
        Metrics m;
        const auto t0 = std::chrono::steady_clock::now();
        linear::SparseBackend backend(linear::OrderingChoice::Amd);
        const auto res = GncT<linear::SparseBackend>(gp).optimize(
            pg.graph, init, injection.closureFactorIndices, backend);
        m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        m.converged = res.converged;
        m.cost = res.lastInner.cost;
        m.chi2 = res.lastInner.chi2;
        m.chi2TrueInliers = chi2OverTrueInliers(pg.graph, res.values, outlierSet);
        m.outerIterations = res.outerIterations;
        std::vector<bool> classifiedInlier(res.finalWeights.size());
        for (std::size_t k = 0; k < res.finalWeights.size(); ++k) {
          classifiedInlier[k] = res.finalWeights[k] >= 0.5;
        }
        classify(classifiedInlier, injection.isOutlier, m);
        emit(bench::patternName(pattern), pct, name, m);
      }
    }
  }
  return 0;
}

bool fileIs3d(const std::string& path) {
  std::ifstream f(path);
  std::string tag;
  while (f >> tag) {
    if (tag == "VERTEX_SE3:QUAT") return true;
    if (tag == "VERTEX_SE2" || tag == "VERTEX2") return false;
    std::string rest;
    std::getline(f, rest);
  }
  throw std::runtime_error("cannot determine dimension: " + path);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5 || argc > 7) {
    std::fprintf(stderr,
                 "usage: pgo_robust_bench <dataset> <outdir> <label> --init=odometry|chordal "
                 "[--resume|--overwrite] [--pattern=random|local|clustered]\n");
    return 2;
  }
  try {
    const std::string dataset = argv[1];
    const std::string outdir = argv[2];
    const std::string label = argv[3];
    const std::string initArg = argv[4];
    bench::checkLabel(label);
    bool chordal = false;
    if (initArg == "--init=chordal") {
      chordal = true;
    } else if (initArg != "--init=odometry") {
      std::fprintf(stderr, "unknown init mode: %s\n", initArg.c_str());
      return 2;
    }
    CsvMode mode = CsvMode::Fresh;
    std::string patternFilter;
    for (int a = 5; a < argc; ++a) {
      const std::string arg = argv[a];
      if (arg == "--resume") {
        mode = CsvMode::Resume;
      } else if (arg == "--overwrite") {
        mode = CsvMode::Overwrite;
      } else if (arg.starts_with("--pattern=")) {
        patternFilter = arg.substr(10);
        if (patternFilter != "random" && patternFilter != "local" && patternFilter != "clustered") {
          std::fprintf(stderr, "unknown pattern: %s\n", patternFilter.c_str());
          return 2;
        }
      } else {
        std::fprintf(stderr, "unknown flag: %s\n", arg.c_str());
        return 2;
      }
    }
    const bool toro = dataset.size() > 6 && dataset.substr(dataset.size() - 6) == ".graph";
    if (toro) {
      return runAll<SE2>([](std::istream& in) { return io::readToro2D(in); }, dataset, outdir,
                         label, chordal, mode, patternFilter);
    }
    if (fileIs3d(dataset)) {
      return runAll<SE3>([](std::istream& in) { return io::readG2o3D(in); }, dataset, outdir, label,
                         chordal, mode, patternFilter);
    }
    return runAll<SE2>([](std::istream& in) { return io::readG2o2D(in); }, dataset, outdir, label,
                       chordal, mode, patternFilter);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pgo_robust_bench: %s\n", e.what());
    return 1;
  }
}
