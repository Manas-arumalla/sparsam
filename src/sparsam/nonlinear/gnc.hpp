#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/nonlinear/solvers.hpp"
#include "sparsam/slam/robust_kernel.hpp"

// Graduated Non-Convexity (docs/math/06 §4, docs/design/07 §3): an outer
// μ-anneal over the standard GN/LM inner loop. The policy owns ONE mutable
// μ-kernel shared by exactly the factors the caller names (loop closures —
// anchors and odometry are never robustified, doc 06 §5), and ONE
// caller-owned linear backend across the whole anneal: the graph structure
// never changes with μ, so pattern/ordering/symbolics are built once — the
// M4 seam's named trigger.
//
// Schedules (Yang et al. RA-L 2020, adapted; doc 06 §4): GM starts convex at
// μ₀ = max(1, 2e_max²/c²) and anneals μ ← μ/factor down to exactly 1; TLS
// starts near-convex at μ₀ = c²/(2e_max² − c²) and anneals μ ← μ·factor
// until the weights stabilize. If every initial residual is already within
// the TLS inlier band (2e_max² ≤ c²), GNC degenerates to one plain solve.
// Fail-closed: empty/duplicate/out-of-range indices, factors that already
// carry kernels, non-finite residuals, and outer-budget exhaustion.

namespace sparsam {

enum class GncKernelType { GemanMcClure, Tls };

struct GncParams {
  GncKernelType kernel = GncKernelType::Tls;
  double c = 1.0;               // threshold in whitened units (doc 06 §2)
  double muFactor = 1.4;        // anneal rate (paper value)
  int maxOuterIterations = 50;  // fail-closed budget
  // Alternating minimization needs IMPROVEMENT per μ-stage, not exactness
  // (Yang et al. run few inner iterations per stage): anneal-stage inner
  // solves are capped here; only the FINAL stage (μ target reached / weights
  // stable) runs the full inner budget. Measured: the uncapped version
  // spent 434 s/row on M3500 and still hit the outer budget.
  int innerAnnealIterations = 20;
  double weightStableTol = 1e-3;  // TLS termination: Σ|Δwᵢ| < tol
  SolverParams inner;             // inner-solver criteria (doc 03 defaults)
  LmParams innerLm;               // inner LM policy (λ schedule)
};

struct GncIterationRecord {
  int outer = 0;
  double mu = 0.0;
  double cost = 0.0;  // robust objective after the inner solve
  double chi2 = 0.0;  // raw χ² after the inner solve
  int innerIterations = 0;
  double weightChange = 0.0;  // Σ|Δwᵢ| vs the previous outer iteration
};

struct GncResult {
  bool converged = false;
  int outerIterations = 0;
  double mu = 0.0;
  std::string message;
  std::vector<double> finalWeights;  // per robust factor, caller's index order —
                                     // the inlier classifier (threshold at ½;
                                     // TLS is exactly 0/1 away from the band)
  SolverResult lastInner;
  std::vector<GncIterationRecord> history;
  Values values;
};

template <typename LinearBackend = linear::DenseBackend>
class GncT {
 public:
  explicit GncT(GncParams params) : p_(std::move(params)) {
    if (!(p_.c > 0.0)) throw std::invalid_argument("Gnc: threshold c must be > 0");
    if (!(p_.muFactor > 1.0)) throw std::invalid_argument("Gnc: muFactor must be > 1");
  }

  GncResult optimize(const FactorGraph& graph, const Values& initial,
                     const std::vector<std::size_t>& robustFactorIndices) const {
    LinearBackend lin;
    return optimize(graph, initial, robustFactorIndices, lin);
  }

  GncResult optimize(const FactorGraph& graph, const Values& initial,
                     const std::vector<std::size_t>& robustFactorIndices,
                     LinearBackend& lin) const {
    const auto& factors = graph.factors();
    if (robustFactorIndices.empty()) {
      throw std::invalid_argument("Gnc: no robust factor indices");
    }
    std::vector<bool> seen(factors.size(), false);
    for (const auto idx : robustFactorIndices) {
      if (idx >= factors.size()) throw std::out_of_range("Gnc: factor index out of range");
      if (seen[idx]) throw std::invalid_argument("Gnc: duplicate factor index");
      seen[idx] = true;
      if (factors[idx]->kernel()) {
        throw std::invalid_argument("Gnc: factor already carries a kernel");
      }
    }

    // e_max over the robust factors at the initial values (doc 06 §4).
    double eMax2 = 0.0;
    for (const auto idx : robustFactorIndices) {
      const double e2 = factors[idx]->chi2(initial);
      if (!std::isfinite(e2)) throw std::runtime_error("Gnc: non-finite residual at init");
      eMax2 = std::max(eMax2, e2);
    }

    GncResult res;
    res.values = initial;

    const double c2 = p_.c * p_.c;
    const bool gm = p_.kernel == GncKernelType::GemanMcClure;

    // Degenerate TLS start: every residual already inside the inlier band —
    // one plain solve, all weights 1 (doc 06 §4.2).
    if (!gm && 2.0 * eMax2 <= c2) {
      res.lastInner =
          LevenbergMarquardtT<LinearBackend>(p_.inner, p_.innerLm).optimize(graph, initial, lin);
      res.values = res.lastInner.values;
      res.converged = res.lastInner.converged;
      res.mu = 0.0;
      res.message = "outlier-free at init (2*e_max^2 <= c^2) — single plain solve";
      res.finalWeights.assign(robustFactorIndices.size(), 1.0);
      return res;
    }

    // The ONE mutable kernel every robust factor shares.
    std::shared_ptr<GncGmKernel> gmKernel;
    std::shared_ptr<GncTlsKernel> tlsKernel;
    SharedKernel shared;
    double mu = 0.0;
    if (gm) {
      mu = std::max(1.0, 2.0 * eMax2 / c2);
      gmKernel = std::make_shared<GncGmKernel>(p_.c, mu);
      shared = gmKernel;
    } else {
      mu = c2 / (2.0 * eMax2 - c2);  // > 0 by the degenerate-start guard
      tlsKernel = std::make_shared<GncTlsKernel>(p_.c, mu);
      shared = tlsKernel;
    }
    for (const auto idx : robustFactorIndices) factors[idx]->setKernel(shared);

    // Detach on every exit path — the graph leaves kernel-free.
    struct Detach {
      const std::vector<std::shared_ptr<const Factor>>& factors;
      const std::vector<std::size_t>& indices;
      ~Detach() {
        for (const auto idx : indices) factors[idx]->setKernel(nullptr);
      }
    } detach{factors, robustFactorIndices};

    std::vector<double> weights(robustFactorIndices.size(), 1.0);
    const auto currentWeights = [&](const Values& v, std::vector<double>& out) {
      for (std::size_t k = 0; k < robustFactorIndices.size(); ++k) {
        const double e = std::sqrt(factors[robustFactorIndices[k]]->chi2(v));
        out[k] = gm ? gmKernel->weight(e) : tlsKernel->weight(e);
      }
    };
    std::vector<double> newWeights(weights.size(), 1.0);

    bool finalGmSolveDone = false;
    bool tlsStable = false;
    for (int outer = 1; outer <= p_.maxOuterIterations; ++outer) {
      if (gm) {
        gmKernel->setMu(mu);
      } else {
        tlsKernel->setMu(mu);
      }
      const bool finalStage = gm ? finalGmSolveDone : tlsStable;
      SolverParams innerParams = p_.inner;
      if (!finalStage) {
        innerParams.maxIterations = std::min(innerParams.maxIterations, p_.innerAnnealIterations);
      }
      res.lastInner = LevenbergMarquardtT<LinearBackend>(innerParams, p_.innerLm)
                          .optimize(graph, res.values, lin);
      res.values = res.lastInner.values;
      res.outerIterations = outer;
      res.mu = mu;

      currentWeights(res.values, newWeights);
      double dw = 0.0;
      for (std::size_t k = 0; k < weights.size(); ++k) dw += std::abs(newWeights[k] - weights[k]);
      weights = newWeights;
      res.history.push_back(
          {outer, mu, res.lastInner.cost, res.lastInner.chi2, res.lastInner.iterations, dw});

      if (gm) {
        if (finalGmSolveDone) {
          res.converged = res.lastInner.converged;
          res.message = "GNC-GM anneal complete (mu = 1)";  // full-budget final solve
          break;
        }
        const double next = mu / p_.muFactor;
        if (next <= 1.0) {
          mu = 1.0;  // one final solve at the exact GM kernel
          finalGmSolveDone = true;
        } else {
          mu = next;
        }
      } else {
        if (tlsStable) {  // the full-budget final solve just ran
          res.converged = res.lastInner.converged;
          res.message = "GNC-TLS weights stable";
          break;
        }
        if (outer > 1 && dw < p_.weightStableTol) {
          tlsStable = true;  // weights settled — one final full-budget solve
        } else {
          mu *= p_.muFactor;
        }
      }
    }
    if (res.message.empty()) {
      res.converged = false;
      res.message = "GNC outer-iteration budget exhausted";
    }
    res.finalWeights = weights;
    return res;
  }

 private:
  GncParams p_;
};

using Gnc = GncT<>;

}  // namespace sparsam
