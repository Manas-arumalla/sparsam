#pragma once

#include <Eigen/Core>
#include <type_traits>

// Central-difference Jacobians — the numeric side of the Jacobian gate
// (docs/math/01-lie-groups.md §8). Step h = 1e-6: truncation O(h²) = 1e-12
// and rounding O(ε/h) ≈ 2e-10, both well under the 1e-6 gate tolerance.
//
// Outputs are forced through .eval() into plain matrices: a callable that
// returns an Eigen expression (e.g. `sqrtInfo * residual`) would otherwise
// have its type deduced as the expression, which dangles once the callable's
// temporaries die — silently corrupting the gate.

namespace sparsam::testing {

inline constexpr double kNumericDiffStep = 1e-6;

// Jacobian of f: R^N → R^M at x (vector-valued f).
template <typename F, int N>
auto numericJacobian(F&& f, const Eigen::Matrix<double, N, 1>& x, double h = kNumericDiffStep) {
  using Out = std::decay_t<decltype(f(x).eval())>;
  constexpr int kM = Out::RowsAtCompileTime;
  static_assert(kM != Eigen::Dynamic, "gate requires fixed-size outputs");
  Eigen::Matrix<double, kM, N> jac;
  for (int i = 0; i < N; ++i) {
    Eigen::Matrix<double, N, 1> dx = Eigen::Matrix<double, N, 1>::Zero();
    dx(i) = h;
    const Out plus = f(x + dx).eval();
    const Out minus = f(x - dx).eval();
    jac.col(i) = (plus - minus) / (2.0 * h);
  }
  return jac;
}

// Right-perturbation Jacobian of a group-valued map g: G → H at X, i.e. the
// matrix J with g(X ⊞ δ) = g(X) ⊞ Jδ. Columns via local() on the output side.
template <typename G, typename F>
auto numericGroupJacobian(F&& g, const G& x, double h = kNumericDiffStep) {
  using HOut = decltype(g(x));
  static_assert(!std::is_reference_v<HOut>, "callable must return a group by value");
  using TangentIn = typename G::Tangent;
  using TangentOut = typename HOut::Tangent;
  constexpr int kN = TangentIn::RowsAtCompileTime;
  constexpr int kM = TangentOut::RowsAtCompileTime;
  const HOut gx = g(x);
  Eigen::Matrix<double, kM, kN> jac;
  for (int i = 0; i < kN; ++i) {
    TangentIn d = TangentIn::Zero();
    d(i) = h;
    const TangentOut plus = gx.local(g(x.retract(d)));
    d(i) = -h;
    const TangentOut minus = gx.local(g(x.retract(d)));
    jac.col(i) = (plus - minus) / (2.0 * h);
  }
  return jac;
}

// Right-perturbation Jacobian of a vector-valued map on a group, f: G → R^M.
template <typename G, typename F>
auto numericGroupToVectorJacobian(F&& f, const G& x, double h = kNumericDiffStep) {
  using Out = std::decay_t<decltype(f(x).eval())>;
  constexpr int kM = Out::RowsAtCompileTime;
  static_assert(kM != Eigen::Dynamic, "gate requires fixed-size outputs");
  using TangentIn = typename G::Tangent;
  constexpr int kN = TangentIn::RowsAtCompileTime;
  Eigen::Matrix<double, kM, kN> jac;
  for (int i = 0; i < kN; ++i) {
    TangentIn d = TangentIn::Zero();
    d(i) = h;
    const Out plus = f(x.retract(d)).eval();
    d(i) = -h;
    const Out minus = f(x.retract(d)).eval();
    jac.col(i) = (plus - minus) / (2.0 * h);
  }
  return jac;
}

}  // namespace sparsam::testing
