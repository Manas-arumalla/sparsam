// M8 stage-timing probe (docs/math/07 §9: the profile-informed account of
// where BA iteration time goes). The M3 backend seam exposes exactly the two
// stages an LM iteration is made of — linearize(graph, values) and
// solveDamped(λ, δ) — so this times each through the public interface on a
// real BAL problem, no solver internals touched. The numbers in
// docs/benchmarks/m8.md regenerate from this binary.
//
// Usage: m8_stage_timing <dataset.bal> [reps]

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

#include "sparsam/io/bal.hpp"
#include "sparsam/linear/schur_backend.hpp"
#include "sparsam/slam/prior_factor.hpp"

namespace {

using namespace sparsam;

double msPerCall(int reps, const auto& fn) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) fn();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
         reps;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::fprintf(stderr, "usage: %s <dataset.bal> [reps]\n", argv[0]);
    return 2;
  }
  const int reps = argc == 3 ? std::stoi(argv[2]) : 20;
  try {
    std::ifstream in(argv[1]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[1]);
    auto problem = io::readBal(in);
    Eigen::VectorXd sig(9);
    sig.setConstant(1e-6);
    problem.graph.emplace<PriorFactor<BalCamera>>(0, problem.values.at<BalCamera>(0),
                                                  GaussianNoise::Sigmas(sig));
    linear::SchurBackend backend(problem.numCameras);
    backend.linearize(problem.graph, problem.values);  // structure build excluded

    std::printf("%s: nc %d, np %d, nobs %zu, reps %d\n", argv[1], problem.numCameras,
                problem.numPoints, problem.graph.size() - 1, reps);
    const double linMs = msPerCall(reps, [&] { backend.linearize(problem.graph, problem.values); });
    std::printf("linearize (evaluate+whiten+assemble): %9.2f ms/call\n", linMs);
    Eigen::VectorXd delta;
    // λ relative to max(diag H), the way LM actually damps (doc 03): an
    // absolute λ ≈ 0 leaves the monocular scale gauge unfixed and the
    // factorization rightly fails (doc 07 §8 fixture note).
    for (const double tau : {1e-4, 1e-2}) {
      const double lambda = tau * backend.maxDiagonal();
      const double solveMs = msPerCall(reps, [&] {
        if (!backend.solveDamped(lambda, delta)) throw std::runtime_error("solve failed");
      });
      std::printf(
          "solveDamped(lambda=%.3e =%.0e*maxDiag) "
          "(scale+invert Hpp+form S+factor+backsub): %9.2f ms/call\n",
          lambda, tau, solveMs);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
