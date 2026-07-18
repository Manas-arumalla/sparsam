#pragma once

#include <Eigen/Core>
#include <memory>
#include <stdexcept>

#include "sparsam/linear/dense_cholesky.hpp"

// Gaussian noise model in square-root-information form (docs/math/02 §2):
// ‖r‖²_Σ = ‖W r‖² with WᵀW = Σ⁻¹. Factors expose unwhitened (r, J); the Factor
// base class whitens through this model.

namespace sparsam {

class GaussianNoise;
using SharedNoise = std::shared_ptr<const GaussianNoise>;

class GaussianNoise {
 public:
  // W = diag(1/σᵢ)
  static SharedNoise Sigmas(const Eigen::VectorXd& sigmas) {
    Eigen::MatrixXd w = Eigen::MatrixXd::Zero(sigmas.size(), sigmas.size());
    for (Eigen::Index i = 0; i < sigmas.size(); ++i) {
      if (!(sigmas(i) > 0.0)) throw std::invalid_argument("GaussianNoise: sigma <= 0");
      w(i, i) = 1.0 / sigmas(i);
    }
    return SharedNoise(new GaussianNoise(std::move(w)));
  }

  static SharedNoise SqrtInformation(const Eigen::MatrixXd& w) {
    if (w.rows() != w.cols()) throw std::invalid_argument("GaussianNoise: W not square");
    return SharedNoise(new GaussianNoise(w));
  }

  // Σ = LLᵀ (our Cholesky, ADR-5), W = L⁻¹.
  static SharedNoise Covariance(const Eigen::MatrixXd& cov) {
    if (cov.rows() != cov.cols()) throw std::invalid_argument("GaussianNoise: cov not square");
    Eigen::MatrixXd l = cov;
    if (!linear::choleskyInPlace(l)) {
      throw std::invalid_argument("GaussianNoise: covariance not SPD");
    }
    return SharedNoise(new GaussianNoise(linear::lowerInverse(l)));
  }

  int dim() const { return static_cast<int>(sqrtInfo_.rows()); }

  Eigen::VectorXd whiten(const Eigen::VectorXd& r) const { return sqrtInfo_ * r; }
  Eigen::MatrixXd whitenJacobian(const Eigen::MatrixXd& j) const { return sqrtInfo_ * j; }
  const Eigen::MatrixXd& sqrtInformation() const { return sqrtInfo_; }

 private:
  explicit GaussianNoise(Eigen::MatrixXd w) : sqrtInfo_(std::move(w)) {}
  Eigen::MatrixXd sqrtInfo_;
};

}  // namespace sparsam
