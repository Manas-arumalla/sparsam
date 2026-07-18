#pragma once

#include <Eigen/Core>
#include <vector>

#include "sparsam/graph/factor.hpp"

// BetweenFactor⟨G⟩: r = log(Z⁻¹·Xᵢ⁻¹Xⱼ), h = Xᵢ⁻¹Xⱼ.
//   ∂r/∂δⱼ = Jr⁻¹(r)                (2.8)
//   ∂r/∂δᵢ = −Jr⁻¹(r)·Ad_{h⁻¹}      (2.9)
// Derivation: docs/math/02 §4.2.

namespace sparsam {

template <typename G>
class BetweenFactor : public Factor {
 public:
  BetweenFactor(Key i, Key j, const G& measured, SharedNoise noise)
      : Factor({i, j}, std::move(noise)), measured_(measured) {}

  Eigen::VectorXd evaluate(const Values& v,
                           std::vector<Eigen::MatrixXd>* jacobians) const override {
    const G& xi = v.at<G>(keys_[0]);
    const G& xj = v.at<G>(keys_[1]);
    const G h = xi.inverse() * xj;
    const typename G::Tangent r = measured_.local(h);
    if (jacobians != nullptr) {
      const typename G::Jacobian jrinv = G::JrInv(r);
      jacobians->resize(2);
      (*jacobians)[0] = -jrinv * h.inverse().Adjoint();
      (*jacobians)[1] = jrinv;
    }
    return r;
  }

  const G& measured() const { return measured_; }

 private:
  G measured_;
};

}  // namespace sparsam
