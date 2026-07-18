#pragma once

#include <Eigen/Core>
#include <map>
#include <stdexcept>
#include <variant>

#include "sparsam/graph/bal_camera.hpp"
#include "sparsam/graph/key.hpp"
#include "sparsam/lie/se2.hpp"
#include "sparsam/lie/se3.hpp"
#include "sparsam/lie/so2.hpp"
#include "sparsam/lie/so3.hpp"

// Values — the manifold container (docs/math/02 §5). Vector-space variables
// (landmarks, calibration blocks) are manifolds with retract = +. Solvers use
// only dim/offsets/retract and the factor interfaces — never group internals.

namespace sparsam {

using Vector1d = Eigen::Matrix<double, 1, 1>;
// BalCamera (M8): the first variant extension since M2 — a product manifold
// with the group-style kDof/Tangent/retract interface, so the generic
// dispatch below covers it without special cases (docs/design/08 §1).
using Variable =
    std::variant<SO2, SE2, SO3, SE3, BalCamera, Vector1d, Eigen::Vector2d, Eigen::Vector3d>;

namespace detail {
template <typename T>
constexpr int variableDofOf() {
  if constexpr (requires { T::kDof; }) {
    return T::kDof;
  } else {
    static_assert(T::RowsAtCompileTime > 0,
                  "Variable variant members must be fixed-size (no Eigen::Dynamic)");
    return T::RowsAtCompileTime;
  }
}
}  // namespace detail

inline int variableDof(const Variable& v) {
  return std::visit(
      [](const auto& x) { return detail::variableDofOf<std::decay_t<decltype(x)>>(); }, v);
}

// x ⊞ δ with the variable's own retraction (group: X·exp(δ); vector: x + δ).
inline Variable retractVariable(const Variable& v, const Eigen::Ref<const Eigen::VectorXd>& d) {
  return std::visit(
      [&](const auto& x) -> Variable {
        using T = std::decay_t<decltype(x)>;
        if constexpr (requires { T::kDof; }) {
          return x.retract(typename T::Tangent(d));
        } else {
          return T(x + d);
        }
      },
      v);
}

class Values {
 public:
  template <typename T>
  void insert(Key k, const T& value) {
    if (!data_.emplace(k, Variable(value)).second) {
      throw std::invalid_argument("Values::insert: duplicate key");
    }
  }

  template <typename T>
  const T& at(Key k) const {
    const T* p = std::get_if<T>(&variable(k));
    if (p == nullptr) throw std::invalid_argument("Values::at: wrong type for key");
    return *p;
  }

  const Variable& variable(Key k) const {
    const auto it = data_.find(k);
    if (it == data_.end()) throw std::out_of_range("Values::variable: missing key");
    return it->second;
  }

  bool exists(Key k) const { return data_.count(k) > 0; }
  std::size_t size() const { return data_.size(); }

  int dof(Key k) const { return variableDof(variable(k)); }

  // Total tangent dimension D = Σ dof.
  int dim() const {
    int d = 0;
    for (const auto& [k, v] : data_) d += variableDof(v);
    return d;
  }

  // Contiguous tangent-block offsets in ascending-Key order (std::map order) —
  // the binding variable ordering for (H, b) assembly and retract().
  std::map<Key, int> offsets() const {
    std::map<Key, int> off;
    int at = 0;
    for (const auto& [k, v] : data_) {
      off.emplace(k, at);
      at += variableDof(v);
    }
    return off;
  }

  // X ⊞ δ over the whole container; δ laid out per offsets().
  Values retract(const Eigen::VectorXd& delta) const {
    if (delta.size() != dim()) throw std::invalid_argument("Values::retract: bad delta size");
    Values out;
    int at = 0;
    for (const auto& [k, v] : data_) {
      const int d = variableDof(v);
      out.data_.emplace(k, retractVariable(v, delta.segment(at, d)));
      at += d;
    }
    return out;
  }

  const std::map<Key, Variable>& map() const { return data_; }

 private:
  std::map<Key, Variable> data_;
};

}  // namespace sparsam
