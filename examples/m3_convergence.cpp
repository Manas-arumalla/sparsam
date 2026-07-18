// Generates the committed M3 convergence histories (docs/benchmarks/m3/):
// GN and LM on the three doc-03 §5 scenarios (single-sourced from
// toy_problems.hpp — the same instances the tests pin), one CSV row per outer
// iteration, accepted AND rejected. Rejected rows carry the rejected
// candidate's χ² (plot accuracy, doc 03 §4).
//
// Regenerate all artifacts — two commands, documented per the benchmark protocol (the exact
// copy-pasteable one-line forms live in docs/benchmarks/m3.md):
//   [1] m3_convergence, stdout to m3/convergence.csv, stderr to m3/summary.txt
//   [2] python3 python/plot_m3_convergence.py <that csv> m3/convergence.png

#include <cstdio>

#include "sparsam/nonlinear/solvers.hpp"
#include "toy_problems.hpp"

namespace {

void emit(const char* problem, const char* solver, const sparsam::SolverResult& res) {
  for (const auto& rec : res.history) {
    std::printf("%s,%s,%d,%.17g,%.17g,%d,%.3e\n", problem, solver, rec.iteration, rec.chi2,
                rec.lambda, rec.accepted ? 1 : 0, rec.seconds);
  }
  std::fprintf(stderr, "%s/%s: %s after %d iters, chi2 %.6e (converged=%d)\n", problem, solver,
               res.message.c_str(), res.iterations, res.chi2, res.converged ? 1 : 0);
}

}  // namespace

int main() {
  using namespace sparsam;
  std::printf("problem,solver,iteration,chi2,lambda,accepted,seconds\n");

  // Stopping rules for the committed run (the benchmark protocol: stated in m3.md): SolverParams
  // defaults (ε₁=1e-10, ε₂=1e-12, ε₃=1e-12, τ=1e-5) with maxIterations=50.
  SolverParams p;
  p.maxIterations = 50;

  {
    const auto toy = testing::noiselessLoop();  // doc 03 §5 items 1–2
    emit("noiseless", "gn", GaussNewton(p).optimize(toy.graph, toy.initial));
    emit("noiseless", "lm", LevenbergMarquardt(p).optimize(toy.graph, toy.initial));
  }
  {
    const auto toy = testing::noisyLoop();  // item 3
    emit("noisy", "gn", GaussNewton(p).optimize(toy.graph, toy.initial));
    emit("noisy", "lm", LevenbergMarquardt(p).optimize(toy.graph, toy.initial));
  }
  {
    const auto toy = testing::hardInitLoop();  // item 4, kHardInitSeed
    emit("hard_init", "gn", GaussNewton(p).optimize(toy.graph, toy.initial));
    emit("hard_init", "lm", LevenbergMarquardt(p).optimize(toy.graph, toy.initial));
  }
  return 0;
}
