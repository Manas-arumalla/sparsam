#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/linear/dense_backend.hpp"

// Gauss-Newton and Levenberg-Marquardt over the shared
// linearize → solve → retract loop (docs/math/03). The linear system lives
// behind a backend TEMPLATE PARAMETER (DenseBackend by default; M4's
// SparseBackend drops in) — the loop never changes. A caller-owned backend
// can be injected to reuse structure across optimize() calls (GNC, M7).
// Updates are always X ⊞ δ.

namespace sparsam {

struct SolverParams {
  int maxIterations = 100;
  double gradientTol = 1e-10;  // ε₁: ‖b‖∞ (doc 03 §3.1)
  double stepTol = 1e-12;      // ε₂: ‖δ‖ of an ACCEPTED step (§3.2)
  double relChi2Tol = 1e-12;   // ε₃: relative χ² decrease over an accepted step (§3.3)
};

// One outer iteration, accepted or rejected (doc 03 §4). Row 0 is the initial
// state (χ² at the initial values; λ/seconds 0, accepted by convention).
// Rejected rows carry the REJECTED candidate's χ² — that is the property the
// committed plots rely on.
struct IterationRecord {
  int iteration = 0;
  double chi2 = 0.0;    // raw unweighted χ² — bookkeeping (design 07 §2)
  double cost = 0.0;    // robust objective F — what the solver decided on;
                        // == chi2 when no kernels are attached
  double lambda = 0.0;  // 0 for GN
  bool accepted = true;
  double seconds = 0.0;  // wall time of this outer iteration (M5 harness hook)
};

struct SolverResult {
  bool converged = false;
  int iterations = 0;  // completed outer iterations == history.back().iteration
  double chi2 = 0.0;   // raw χ² at the final values
  double cost = 0.0;   // robust objective F (== chi2 without kernels).
                       // NOTE: message strings say "chi2" for record
                       // compatibility; under kernels read them as the cost.
  std::string message;
  std::vector<IterationRecord> history;
  Values values;
};

namespace detail {

inline constexpr double kChi2Floor = 1e-300;  // guards relative-decrease division

// Below this ABSOLUTE χ² increase, an uphill step can be double-precision
// rounding of the objective itself (doc 03 §3.3 plateau rule; the noiseless
// toys sit at χ² ~ 1e-22 where every difference is floor noise).
inline constexpr double kPlateauAbsolute = 1e-15;

inline double relativeDecrease(double oldChi2, double newChi2) {
  return (oldChi2 - newChi2) / std::max(oldChi2, kChi2Floor);
}

// A rejected (uphill) step is the rounding floor — i.e. convergence at the
// previous iterate — when the increase is below tolerance relatively, or
// below double-precision resolution absolutely with a near-zero gradient
// (√ε₁ relaxation: at the floor the gradient is noise above ε₁ but far below
// any real descent direction). Doc 03 §3.3.
inline bool isPlateau(double chi2Old, double chi2New, double bInf, const SolverParams& p) {
  if (relativeDecrease(chi2Old, chi2New) > -p.relChi2Tol) return true;
  return (chi2New - chi2Old) <= kPlateauAbsolute && bInf < std::sqrt(p.gradientTol);
}

inline double elapsedSeconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

}  // namespace detail

// Nielsen's λ shrink on acceptance (doc 03 §2) — free function so the exact
// polynomial is unit-testable (M3 review: mutants of the exponent survived
// every end-to-end toy).
inline double nielsenShrinkFactor(double rho) {
  return std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3.0));
}

template <typename LinearBackend = linear::DenseBackend>
class GaussNewtonT {
 public:
  explicit GaussNewtonT(SolverParams params = {}) : p_(params) {}

  SolverResult optimize(const FactorGraph& graph, const Values& initial) const {
    LinearBackend lin;
    return optimize(graph, initial, lin);
  }

  // Caller-owned backend: structure (pattern/ordering/symbolics) survives
  // across calls on the same graph shape — the M7 GNC reuse hook.
  SolverResult optimize(const FactorGraph& graph, const Values& initial, LinearBackend& lin) const {
    SolverResult res;
    res.values = initial;
    // Under kernels the backend's return is the weighted MODEL Σwᵢeᵢ², NOT
    // the objective F = Σρ(eᵢ) — accepting on it would corrupt every robust
    // decision (design 07 §2). The no-kernel path keeps the backend value
    // untouched — same code path as pre-M7; the regression diff against the
    // committed intel record matched at that CSV's full 12-digit precision
    // (e31, restated at the M8 review finding A-S4: "bit-identical" overclaimed what
    // a precision-12 diff can establish).
    const bool robust = graph.hasKernels();
    res.chi2 = lin.linearize(graph, res.values);
    res.cost = res.chi2;
    if (robust) graph.costAndChi2(res.values, res.cost, res.chi2);
    res.history.push_back({0, res.chi2, res.cost, 0.0, true, 0.0});
    if (lin.dim() == 0) {
      res.converged = true;
      res.message = "empty problem";
      return res;
    }
    for (int it = 1; it <= p_.maxIterations; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      if (lin.b().template lpNorm<Eigen::Infinity>() < p_.gradientTol) {
        res.converged = true;
        res.message = "gradient tolerance";
        return res;  // no step attempted: iterations stays at it-1
      }
      Eigen::VectorXd delta;
      if (!lin.solveDamped(0.0, delta)) {
        res.message = "Cholesky failed (H not SPD — gauge freedom or divergence)";
        return res;  // GN has no recovery mechanism (doc 03 §3)
      }
      res.iterations = it;
      Values candidate = res.values.retract(delta);
      // Linearize at the candidate: gives the accept number AND the next
      // iteration's (H, b) in one pass; on rejection GN returns anyway.
      const double modelNew = lin.linearize(graph, candidate);
      double costNew = modelNew;
      double chi2New = modelNew;
      if (robust) graph.costAndChi2(candidate, costNew, chi2New);
      const bool accepted = costNew <= res.cost;
      res.history.push_back({it, chi2New, costNew, 0.0, accepted, detail::elapsedSeconds(t0)});
      if (!accepted) {
        // Uphill at the rounding floor is convergence at the previous
        // iterate, not divergence (doc 03 §3.3 plateau rule; M3 exit review).
        // lin.b() is the candidate's gradient — at the floor it equals the
        // previous iterate's to noise.
        if (detail::isPlateau(res.cost, costNew, lin.b().template lpNorm<Eigen::Infinity>(), p_)) {
          res.converged = true;
          res.message = "chi2 plateau (increase below tolerance)";
          return res;
        }
        res.message = "chi2 increased — GN diverged";
        return res;  // report the failure; no backtracking by design (doc 03 §3)
      }
      const double rel = detail::relativeDecrease(res.cost, costNew);
      res.values = std::move(candidate);
      res.chi2 = chi2New;
      res.cost = costNew;
      if (delta.norm() < p_.stepTol) {
        res.converged = true;
        res.message = "step tolerance";  // the tiny step was applied first
        return res;
      }
      if (rel < p_.relChi2Tol) {
        res.converged = true;
        res.message = "relative chi2 tolerance";
        return res;
      }
    }
    res.message = "max iterations";
    return res;
  }

 private:
  SolverParams p_;
};

struct LmParams {
  double tau = 1e-5;          // λ₀ = τ·max(diag H) (doc 03 §2)
  double initialLambda = -1;  // >0 overrides τ·max(diag H) — warm-start hook (GNC, M7)
  double maxLambda = 1e12;    // explicit failure: no acceptable step (doc 03 §3)
  double minLambda = 1e-12;   // guards λ₀ = 0 when diag(H) is all zero
};

template <typename LinearBackend = linear::DenseBackend>
class LevenbergMarquardtT {
 public:
  explicit LevenbergMarquardtT(SolverParams params = {}, LmParams lm = {}) : p_(params), lm_(lm) {}

  SolverResult optimize(const FactorGraph& graph, const Values& initial) const {
    LinearBackend lin;
    return optimize(graph, initial, lin);
  }

  SolverResult optimize(const FactorGraph& graph, const Values& initial, LinearBackend& lin) const {
    SolverResult res;
    res.values = initial;
    const bool robust = graph.hasKernels();
    res.chi2 = lin.linearize(graph, res.values);
    res.cost = res.chi2;
    if (robust) graph.costAndChi2(res.values, res.cost, res.chi2);
    res.history.push_back({0, res.chi2, res.cost, 0.0, true, 0.0});
    if (lin.dim() == 0) {
      res.converged = true;
      res.message = "empty problem";
      return res;
    }

    double lambda = lm_.initialLambda > 0.0 ? lm_.initialLambda
                                            : std::max(lm_.tau * lin.maxDiagonal(), lm_.minLambda);
    double nu = 2.0;

    for (int it = 1; it <= p_.maxIterations; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      if (lin.b().template lpNorm<Eigen::Infinity>() < p_.gradientTol) {
        res.converged = true;
        res.message = "gradient tolerance";
        return res;
      }
      if (lambda > lm_.maxLambda) {
        res.message = "lambda exceeded maximum — no acceptable step (stalled)";
        return res;  // explicit failure, documented in doc 03 §3
      }
      res.iterations = it;
      Eigen::VectorXd delta;
      if (!lin.solveDamped(lambda, delta)) {
        // Not SPD even damped (extreme): damp harder, count as rejected. The
        // record keeps the current χ² (no candidate exists to report).
        res.history.push_back({it, res.chi2, res.cost, lambda, false, detail::elapsedSeconds(t0)});
        lambda *= nu;
        nu *= 2.0;
        continue;
      }
      Values candidate = res.values.retract(delta);
      // One pass yields both records; the χ² accumulation matches the old
      // graph.chi2(candidate) bitwise, and cost == chi2 without kernels
      // (design 07 §2) — the no-kernel path is unchanged.
      double costNew = 0.0;
      double chi2New = 0.0;
      graph.costAndChi2(candidate, costNew, chi2New);
      // Model decrease δᵀ(λδ + b) > 0 whenever the damped solve succeeded
      // (doc 03 §5 item 6) — a violation means (H, b) are inconsistent.
      const double denom = delta.dot(lambda * delta + lin.b());
      assert(denom > 0.0 && "LM model decrease must be positive");
      const bool accepted = denom > 0.0 && costNew < res.cost;
      res.history.push_back({it, chi2New, costNew, lambda, accepted, detail::elapsedSeconds(t0)});

      if (accepted) {
        const double rho = (res.cost - costNew) / denom;
        const double rel = detail::relativeDecrease(res.cost, costNew);
        res.values = std::move(candidate);
        res.chi2 = chi2New;
        res.cost = costNew;
        lambda *= nielsenShrinkFactor(rho);
        nu = 2.0;
        // Step/χ² tolerances are meaningful only for applied steps (doc 03
        // §3.2 — a heavily damped tiny δ is a stall, not convergence).
        if (delta.norm() < p_.stepTol) {
          res.converged = true;
          res.message = "step tolerance";
          return res;
        }
        if (rel < p_.relChi2Tol) {
          res.converged = true;
          res.message = "relative chi2 tolerance";
          return res;
        }
        lin.linearize(graph, res.values);
      } else {
        // Rejected micro-step at the rounding floor = optimum reached (doc 03
        // §3.3 plateau rule) — without this, λ doubles forever and a solved
        // problem is misreported as 'stalled'.
        if (detail::isPlateau(res.cost, costNew, lin.b().template lpNorm<Eigen::Infinity>(), p_)) {
          res.converged = true;
          res.message = "chi2 plateau (no acceptable decrease beyond tolerance)";
          return res;
        }
        lambda *= nu;
        nu *= 2.0;
      }
    }
    res.message = "max iterations";
    return res;
  }

 private:
  SolverParams p_;
  LmParams lm_;
};

// Default (dense, M3) instantiations — M4's SparseBackend plugs into the
// same templates: the loop never changes, only the backend type.
using GaussNewton = GaussNewtonT<>;
using LevenbergMarquardt = LevenbergMarquardtT<>;

}  // namespace sparsam
