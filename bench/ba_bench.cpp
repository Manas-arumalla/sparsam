// M8 BA benchmark runner (docs/design/08 §5): loads a BAL problem, anchors
// camera 0 with a tight prior (σ = 1e-6 on all 9 dof, mirrored knob-for-knob
// in ceres_ba_oracle), and runs LM over SchurBackend with the M6 timing
// policy — median-of-5 for converged rows, single-timed failures. The
// behind-camera population at the initial values is REPORTED, not rejected
// (doc 07 §1 cheirality correction: Ceres has no cheirality check, so parity
// requires evaluating the identical objective).
//
// Usage: ba_bench <dataset.bal> <outdir> [label [rel_tol]]
//   <outdir>/<label>_results.csv       one summary row (+ recorded knobs)
//   <outdir>/<label>_history_lm-schur.csv  per-iteration χ²/λ/accepted/seconds
//
// Matched criteria (recorded in the CSV row and m8.md): maxIterations = 100,
// gradientTol = 1e-10, stepTol = 1e-12, relChi2Tol = rel_tol (default 1e-6 —
// Ceres' own BA default; the Ladybug-49 de-risk showed BOTH engines plateau
// past 1e-12 and cap at 100 iterations). The Ceres-side mapping is documented
// in m8.md — our ε₃ (relative χ² decrease over an accepted step) and Ceres'
// function_tolerance are close but NOT semantically identical, so both
// sides' knobs are recorded verbatim per the benchmark protocol.

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

#include "bench_util.hpp"
#include "sparsam/io/bal.hpp"
#include "sparsam/linear/schur_backend.hpp"
#include "sparsam/slam/prior_factor.hpp"

namespace {

using namespace sparsam;

constexpr double kGaugeSigma = 1e-6;  // camera-0 anchor, all 9 dof (design 08 §5)

// Behind-camera observations at the given values: P = R X + t with P_z > 0
// (the BAL viewing direction is −z). A statistic per doc 07 §1.
int countBehindCamera(const FactorGraph& graph, const Values& v) {
  int behind = 0;
  for (const auto& f : graph.factors()) {
    const auto& keys = f->keys();
    if (keys.size() != 2) continue;  // the gauge prior
    const auto& cam = v.at<BalCamera>(keys[0]);
    const auto& x = v.at<Eigen::Vector3d>(keys[1]);
    if ((cam.pose().rotation().matrix() * x + cam.pose().translation()).z() > 0.0) ++behind;
  }
  return behind;
}

int run(const std::string& dataset, const std::string& outdir, const std::string& label,
        double relTol) {
  bench::checkLabel(label);
  std::ifstream in(dataset);
  if (!in) throw std::runtime_error("cannot open dataset: " + dataset);
  auto problem = io::readBal(in);
  std::fprintf(stderr, "%s: %d cameras, %d points, %zu observations\n", label.c_str(),
               problem.numCameras, problem.numPoints, problem.graph.size());

  const int behindInit = countBehindCamera(problem.graph, problem.values);

  // Gauge anchor at the FILE's camera 0 (both solvers pin the identical
  // values, so the anchor contributes ~0 to both final objectives).
  Eigen::VectorXd sig(9);
  sig.setConstant(kGaugeSigma);
  problem.graph.emplace<PriorFactor<BalCamera>>(0, problem.values.at<BalCamera>(0),
                                                GaussianNoise::Sigmas(sig));

  SolverParams params;
  params.maxIterations = 100;
  params.relChi2Tol = relTol;
  const LmParams lm;  // defaults — recorded in the CSV row (review finding A-R2: the
                      // M5 lesson, an unrecorded damping knob fabricates margins)

  const double chi2Init = problem.graph.chi2(problem.values);
  std::fprintf(stderr, "%s: chi2_init %.17g (chi2/obs %.3f), behind-camera at init: %d\n",
               label.c_str(), chi2Init, chi2Init / static_cast<double>(problem.graph.size() - 1),
               behindInit);

  const auto timed = bench::timedReps("lm-schur", [&] {
    linear::SchurBackend backend(problem.numCameras);
    return LevenbergMarquardtT<linear::SchurBackend>(params, lm)
        .optimize(problem.graph, problem.values, backend);
  });

  auto csv = bench::openOut(outdir + "/" + label + "_results.csv");
  csv << "dataset,solver,nc,np,nobs,behind_camera_init,chi2_init,chi2_final,iterations,"
         "converged,message,seconds_median,seconds_min,seconds_max,"
         "max_iterations,gradient_tol,step_tol,rel_chi2_tol,gauge_sigma,"
         "lm_tau,lm_max_lambda,lm_min_lambda,damping,acceptance\n";
  csv.precision(17);
  csv << label << ",lm-schur," << problem.numCameras << "," << problem.numPoints << ","
      << (problem.graph.size() - 1) << "," << behindInit << "," << chi2Init << "," << timed.res.chi2
      << "," << timed.res.iterations << "," << timed.res.converged << ","
      << bench::csvQuoted(timed.res.message) << "," << timed.median << "," << timed.min << ","
      << timed.max << "," << params.maxIterations << "," << params.gradientTol << ","
      << params.stepTol << "," << params.relChi2Tol << "," << kGaugeSigma << "," << lm.tau << ","
      << lm.maxLambda << "," << lm.minLambda << ",lambda*I,any-cost-decrease\n";
  csv.flush();
  if (!csv.good()) throw std::runtime_error("write failed: results csv");

  bench::writeHistory(timed.res, outdir + "/" + label + "_history_lm-schur.csv");
  std::fprintf(stderr, "%s/lm-schur: %s after %d iters, chi2 %.6e, median %.3f s [%.3f, %.3f]\n",
               label.c_str(), timed.res.message.c_str(), timed.res.iterations, timed.res.chi2,
               timed.median, timed.min, timed.max);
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
