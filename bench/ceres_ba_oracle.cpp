// M8 Ceres oracle (docs/design/08 §5), built ONLY under SPARSAM_BUILD_BENCH
// (system libceres 2.2.0). Deliberately standalone — Ceres + stdlib, no
// sparsam headers — so the baseline never touches our code; the comparison
// happens at the CSV level. The BAL file is parsed raw (bit-identical initial
// parameters, no exp/log round trip through our types).
//
// The residual functor is written from docs/math/07 (7.3)–(7.6) — the model
// both solvers implement — NOT copied from Ceres' examples (the dependency policy applies
// in spirit even where the letter only binds src/). It has no cheirality
// branch, exactly like Ceres' own SnavelyReprojectionError (doc 07 §1).
//
// Self-checks before any dataset row (doc 07 §7 + §8 rows 2, 9):
//   residual at the hand anchor (camera at identity, f = 2, k = 0,
//   X = (0.1, 0, −1), obs = (0, 0)) must be (0.2, 0), and the Ceres total
//   cost must equal ½‖r‖² — so our χ² compares against 2× Ceres cost.
//
// Gauge: the same camera-0 anchor as ba_bench — 9 residuals
// (param_i − init_i)/σ, σ = 1e-6. Ours is a manifold prior (SE(3) local),
// this is a parameter-space prior; at σ = 1e-6 both pin the block to its
// initial values and contribute ~0, so final-χ² parity is unaffected
// (documented in m8.md).
//
// Matched criteria (recorded per the benchmark protocol): max_num_iterations = 100,
// function_tolerance = rel_tol (default 1e-6 — Ceres' own BA default; both
// engines plateau past 1e-12 and cap, measured on Ladybug-49),
// gradient_tolerance = 1e-10, parameter_tolerance = 1e-12, num_threads = 1,
// LEVENBERG_MARQUARDT, SPARSE_SCHUR. Timing: median-of-5 for converged,
// single-timed failures (the M6 policy), reps must agree bitwise on final
// cost.
//
// Usage: ceres_ba_oracle <dataset.bal> <outdir> [label [rel_tol]]

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct BalRaw {
  int nc = 0, np = 0, no = 0;
  std::vector<int> camIdx, ptIdx;
  std::vector<double> obs;      // 2 per observation
  std::vector<double> cameras;  // 9 per camera: w(3) t(3) f k1 k2
  std::vector<double> points;   // 3 per point
};

// RFC 4180 quoting (standalone copy of the bench_util helper — this binary
// deliberately includes no sparsam headers): Ceres' summary.message contains
// commas.
std::string csvQuoted(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) {
    out += c;
    if (c == '"') {
      out += '"';
    }
  }
  out += '"';
  return out;
}

double readFinite(std::istream& in, const char* what) {
  double v = 0;
  if (!(in >> v)) throw std::runtime_error(std::string("bal: truncated ") + what);
  if (!std::isfinite(v)) throw std::runtime_error(std::string("bal: non-finite ") + what);
  return v;
}

BalRaw readBalRaw(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open dataset: " + path);
  BalRaw out;
  if (!(in >> out.nc >> out.np >> out.no)) throw std::runtime_error("bal: malformed header");
  if (out.nc <= 0 || out.np <= 0 || out.no <= 0) {
    throw std::runtime_error("bal: non-positive header counts");
  }
  out.camIdx.resize(out.no);
  out.ptIdx.resize(out.no);
  out.obs.resize(2 * static_cast<std::size_t>(out.no));
  for (int k = 0; k < out.no; ++k) {
    if (!(in >> out.camIdx[k] >> out.ptIdx[k])) {
      throw std::runtime_error("bal: truncated observation");
    }
    if (out.camIdx[k] < 0 || out.camIdx[k] >= out.nc || out.ptIdx[k] < 0 ||
        out.ptIdx[k] >= out.np) {
      throw std::runtime_error("bal: observation index out of range");
    }
    out.obs[2 * static_cast<std::size_t>(k)] = readFinite(in, "observation");
    out.obs[2 * static_cast<std::size_t>(k) + 1] = readFinite(in, "observation");
  }
  out.cameras.resize(9 * static_cast<std::size_t>(out.nc));
  for (double& v : out.cameras) v = readFinite(in, "camera parameter");
  out.points.resize(3 * static_cast<std::size_t>(out.np));
  for (double& v : out.points) v = readFinite(in, "point");
  std::string extra;
  if (in >> extra) throw std::runtime_error("bal: trailing content '" + extra + "'");
  return out;
}

// doc 07 (7.3)–(7.6): P = R(w)X + t, p = −(P_x, P_y)/P_z,
// ρ = 1 + k₁‖p‖² + k₂‖p‖⁴, u = f ρ p, r = u − obs. No cheirality branch.
struct SnavelyResidual {
  SnavelyResidual(double obsU, double obsV) : u_(obsU), v_(obsV) {}
  template <typename T>
  bool operator()(const T* cam, const T* pt, T* r) const {
    T p[3];
    ceres::AngleAxisRotatePoint(cam, pt, p);
    p[0] += cam[3];
    p[1] += cam[4];
    p[2] += cam[5];
    const T xp = -p[0] / p[2];
    const T yp = -p[1] / p[2];
    const T& f = cam[6];
    const T& k1 = cam[7];
    const T& k2 = cam[8];
    const T r2 = xp * xp + yp * yp;
    const T rho = 1.0 + k1 * r2 + k2 * r2 * r2;
    r[0] = f * rho * xp - u_;
    r[1] = f * rho * yp - v_;
    return true;
  }
  double u_, v_;
};

// 9-dof parameter-space anchor on camera 0 (see the header comment).
struct CameraAnchor {
  CameraAnchor(const double* ref, double sigma) : sigma_(sigma) {
    std::copy(ref, ref + 9, ref_.begin());
  }
  template <typename T>
  bool operator()(const T* cam, T* r) const {
    for (int i = 0; i < 9; ++i) r[i] = (cam[i] - ref_[i]) / sigma_;
    return true;
  }
  std::array<double, 9> ref_;
  double sigma_;
};

constexpr double kGaugeSigma = 1e-6;

// doc 07 §7 ×2 pin + §8 row 2 hand anchor, run before any dataset row.
void selfCheck() {
  // Camera at identity, f = 2, k = 0; X = (0.1, 0, −1); obs = (0, 0).
  // p = −(0.1, 0)/(−1) = (0.1, 0), u = (0.2, 0), r = (0.2, 0).
  double cam[9] = {0, 0, 0, 0, 0, 0, 2, 0, 0};
  double pt[3] = {0.1, 0, -1};
  ceres::Problem problem;
  problem.AddResidualBlock(
      new ceres::AutoDiffCostFunction<SnavelyResidual, 2, 9, 3>(new SnavelyResidual(0.0, 0.0)),
      nullptr, cam, pt);
  double cost = 0;
  std::vector<double> residuals;
  problem.Evaluate(ceres::Problem::EvaluateOptions(), &cost, &residuals, nullptr, nullptr);
  if (std::abs(residuals[0] - 0.2) > 1e-9 || std::abs(residuals[1]) > 1e-9) {
    throw std::runtime_error("self-check FAILED: hand-anchor residual mismatch");
  }
  // χ² = Σ r² = 0.04 must equal 2× the Ceres cost (cost = ½Σr²).
  if (std::abs(2.0 * cost - 0.04) > 1e-9) {
    throw std::runtime_error("self-check FAILED: Ceres cost is not chi2/2");
  }
  std::fprintf(stderr, "self-check: hand anchor r = (%.17g, %.17g), 2*cost = %.17g — OK\n",
               residuals[0], residuals[1], 2.0 * cost);
}

int run(const std::string& dataset, const std::string& outdir, const std::string& label,
        double relTol) {
  selfCheck();
  const BalRaw bal = readBalRaw(dataset);
  std::fprintf(stderr, "%s: %d cameras, %d points, %d observations\n", label.c_str(), bal.nc,
               bal.np, bal.no);

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_SCHUR;
  options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
  options.max_num_iterations = 100;
  options.function_tolerance = relTol;
  options.gradient_tolerance = 1e-10;
  options.parameter_tolerance = 1e-12;
  options.num_threads = 1;
  options.minimizer_progress_to_stdout = false;
  // Pinned to their 2.2.0 defaults EXPLICITLY so the record carries them
  // (review finding A-R2 — the M5 lesson: the knobs that drive the headline metric,
  // iteration count, are exactly these; they are deliberately NOT matched to
  // our λI damping, which has no per-coordinate radius, and that difference
  // is stated in m8.md rather than hidden).
  options.initial_trust_region_radius = 1e4;
  options.max_trust_region_radius = 1e16;
  options.min_trust_region_radius = 1e-32;
  options.min_relative_decrease = 1e-3;
  options.min_lm_diagonal = 1e-6;
  options.max_lm_diagonal = 1e32;
  options.use_nonmonotonic_steps = false;

  constexpr int kReps = 5;
  std::array<double, kReps> secs{};
  int reps = kReps;
  ceres::Solver::Summary summary;
  double firstFinalCost = 0;
  for (int rep = 0; rep < reps; ++rep) {
    // Fresh copies each rep: Solve mutates the parameter blocks.
    std::vector<double> cams = bal.cameras;
    std::vector<double> pts = bal.points;
    ceres::Problem problem;
    for (int k = 0; k < bal.no; ++k) {
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<SnavelyResidual, 2, 9, 3>(
              new SnavelyResidual(bal.obs[2 * static_cast<std::size_t>(k)],
                                  bal.obs[2 * static_cast<std::size_t>(k) + 1])),
          nullptr, &cams[9 * static_cast<std::size_t>(bal.camIdx[k])],
          &pts[3 * static_cast<std::size_t>(bal.ptIdx[k])]);
    }
    problem.AddResidualBlock(new ceres::AutoDiffCostFunction<CameraAnchor, 9, 9>(
                                 new CameraAnchor(bal.cameras.data(), kGaugeSigma)),
                             nullptr, cams.data());
    ceres::Solver::Summary s;
    const auto t0 = std::chrono::steady_clock::now();
    ceres::Solve(options, &problem, &s);
    secs[static_cast<std::size_t>(rep)] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rep == 0) {
      summary = s;
      firstFinalCost = s.final_cost;
      if (s.termination_type != ceres::CONVERGENCE) {
        reps = 1;  // M6 policy: failures are timed once
      }
    } else if (s.final_cost != firstFinalCost) {
      throw std::runtime_error("ceres: final cost varies across timing reps");
    }
  }
  std::sort(secs.begin(), secs.begin() + reps);
  const double median = secs[static_cast<std::size_t>(reps / 2)];
  const double tmin = secs[0];
  const double tmax = secs[static_cast<std::size_t>(reps - 1)];

  const bool converged = summary.termination_type == ceres::CONVERGENCE;
  // Logged iterations undercount the work: Ceres can terminate inside a
  // final iteration whose summary row is never pushed (M8 review finding A-R1), so the
  // authoritative per-iteration denominators are the step counters below,
  // and summary.message names the criterion that actually fired.
  const long loggedIters = static_cast<long>(summary.iterations.size()) - 1;  // −1 if empty (A-B5)
  std::ofstream csv(outdir + "/" + label + "_ceres_results.csv");
  if (!csv) throw std::runtime_error("cannot open results csv");
  csv.precision(17);
  csv << "dataset,solver,nc,np,nobs,chi2_init,chi2_final,iterations,successful_steps,"
         "unsuccessful_steps,converged,termination,termination_message,"
         "seconds_median,seconds_min,seconds_max,"
         "max_iterations,function_tol,gradient_tol,parameter_tol,num_threads,linear_solver,"
         "sparse_library,trust_region,initial_tr_radius,max_tr_radius,min_tr_radius,"
         "min_relative_decrease,min_lm_diagonal,max_lm_diagonal,nonmonotonic,gauge_sigma\n";
  csv << label << ",ceres-sparse-schur," << bal.nc << "," << bal.np << "," << bal.no << ","
      << 2.0 * summary.initial_cost << "," << 2.0 * summary.final_cost << "," << loggedIters << ","
      << summary.num_successful_steps << "," << summary.num_unsuccessful_steps << "," << converged
      << "," << ceres::TerminationTypeToString(summary.termination_type) << ","
      << csvQuoted(summary.message) << "," << median << "," << tmin << "," << tmax << ","
      << options.max_num_iterations << "," << options.function_tolerance << ","
      << options.gradient_tolerance << "," << options.parameter_tolerance << ","
      << options.num_threads << ",SPARSE_SCHUR,"
      << ceres::SparseLinearAlgebraLibraryTypeToString(summary.sparse_linear_algebra_library_type)
      << ",LEVENBERG_MARQUARDT," << options.initial_trust_region_radius << ","
      << options.max_trust_region_radius << "," << options.min_trust_region_radius << ","
      << options.min_relative_decrease << "," << options.min_lm_diagonal << ","
      << options.max_lm_diagonal << "," << options.use_nonmonotonic_steps << "," << kGaugeSigma
      << "\n";
  csv.flush();
  if (!csv.good()) throw std::runtime_error("write failed: results csv");

  // Per-iteration history: χ² (= 2× cost) per iteration, step acceptance.
  std::ofstream hist(outdir + "/" + label + "_history_ceres.csv");
  if (!hist) throw std::runtime_error("cannot open history csv");
  hist.precision(17);
  hist << "iteration,chi2,trust_region_radius,accepted,seconds\n";
  for (const auto& it : summary.iterations) {
    hist << it.iteration << "," << 2.0 * it.cost << "," << it.trust_region_radius << ","
         << it.step_is_successful << "," << it.iteration_time_in_seconds << "\n";
  }
  hist.flush();
  if (!hist.good()) throw std::runtime_error("write failed: history csv");

  std::fprintf(stderr,
               "%s/ceres: %s after %ld logged iters (%d+%d steps), chi2 %.6e (2x cost), "
               "median %.3f s [%.3f, %.3f]\n",
               label.c_str(), ceres::TerminationTypeToString(summary.termination_type), loggedIters,
               summary.num_successful_steps, summary.num_unsuccessful_steps,
               2.0 * summary.final_cost, median, tmin, tmax);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr, "usage: %s <dataset.bal> <outdir> [label [rel_tol]]\n", argv[0]);
    return 2;
  }
  const std::string dataset = argv[1];
  const std::string outdir = argv[2];
  std::string label = argc >= 4 ? argv[3] : dataset;
  if (argc < 4) {
    const auto slash = label.find_last_of('/');
    if (slash != std::string::npos) label = label.substr(slash + 1);
    const auto dot = label.find('.');
    if (dot != std::string::npos) label = label.substr(0, dot);
  }
  try {
    const double relTol = argc == 5 ? std::stod(argv[4]) : 1e-6;
    return run(dataset, outdir, label, relTol);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
