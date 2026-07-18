#pragma once

#include <Eigen/Core>
#include <vector>

#include "sparsam/graph/factor.hpp"

// PriorFactor⟨G⟩: r = log(Z⁻¹X) = local(Z, X); ∂r/∂δₓ = Jr⁻¹(r).
// Derivation: docs/math/02 §4.1 (from the 01 §1.1 log rule).

namespace sparsam {

template <typename G>
class PriorFactor : public Factor {
 public:
  PriorFactor(Key key, const G& prior, SharedNoise noise)
      : Factor({key}, std::move(noise)), prior_(prior) {}

  Eigen::VectorXd evaluate(const Values& v,
                           std::vector<Eigen::MatrixXd>* jacobians) const override {
    const G& x = v.at<G>(keys_[0]);
    const typename G::Tangent r = prior_.local(x);
    if (jacobians != nullptr) {
      jacobians->resize(1);
      (*jacobians)[0] = G::JrInv(r);  // (2.7)
    }
    return r;
  }

 private:
  G prior_;
};

}  // namespace sparsam
