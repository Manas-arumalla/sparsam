#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>

// Robust kernels (docs/math/06, docs/design/07 §1): ρ acts on the WHITENED
// residual norm e = ‖Wr‖ ≥ 0, in the UNHALVED convention — least squares is
// ρ(e) = e², weight w(e) = ρ'(e)/(2e) with w ≡ 1 for LS. Kernels are pure
// functions of e; the Factor layer applies √w to the whitened system
// (weights are constants at each linearization point, so the Jacobian gate
// is structurally unaffected). w(0) is the analytic limit (= 1 for every
// kernel here), implemented directly — never a division by e.
//
// Threshold c is in whitened (σ-normalized) units, chosen a priori from χ²
// quantiles (doc 06 §2) — never tuned per dataset.

namespace sparsam {

class RobustKernel {
 public:
  virtual ~RobustKernel() = default;
  virtual double rho(double e) const = 0;
  virtual double weight(double e) const = 0;
};

using SharedKernel = std::shared_ptr<const RobustKernel>;

namespace detail {
inline double checkedThreshold(double c) {
  if (!(c > 0.0)) throw std::invalid_argument("RobustKernel: threshold c must be > 0");
  return c;
}
}  // namespace detail

// ρ = e² (e ≤ c), 2ce − c² beyond: linear tail, bounded influence, C¹ at c.
class Huber : public RobustKernel {
 public:
  explicit Huber(double c) : c_(detail::checkedThreshold(c)) {}
  double rho(double e) const override { return e <= c_ ? e * e : 2.0 * c_ * e - c_ * c_; }
  double weight(double e) const override { return e <= c_ ? 1.0 : c_ / e; }

 private:
  double c_;
};

// ρ = c²·ln(1 + e²/c²): logarithmic tail, redescending influence.
class Cauchy : public RobustKernel {
 public:
  explicit Cauchy(double c) : c_(detail::checkedThreshold(c)) {}
  double rho(double e) const override { return c_ * c_ * std::log1p((e * e) / (c_ * c_)); }
  double weight(double e) const override { return 1.0 / (1.0 + (e * e) / (c_ * c_)); }

 private:
  double c_;
};

// ρ = c²e²/(c² + e²): bounded cost (ρ(∞) = c²), hard redescender — the GNC
// target; hopeless from a bad init on its own (doc 06 §2).
class GemanMcClure : public RobustKernel {
 public:
  explicit GemanMcClure(double c) : c_(detail::checkedThreshold(c)) {}
  double rho(double e) const override {
    const double c2 = c_ * c_;
    return c2 * e * e / (c2 + e * e);
  }
  double weight(double e) const override {
    const double c2 = c_ * c_;
    const double s = c2 / (c2 + e * e);
    return s * s;
  }

 private:
  double c_;
};

// GNC-GM surrogate (doc 06 (6.7)/(6.8), Yang et al. RA-L 2020 adapted to the
// unhalved convention): ρ_μ = μc²e²/(μc² + e²). μ → ∞ is convex LS; μ = 1 is
// GemanMcClure exactly. μ is annealed by the GNC policy (design 07 §3) —
// setMu is the ONLY mutation, owned by the policy object.
class GncGmKernel : public RobustKernel {
 public:
  explicit GncGmKernel(double c, double mu = 1.0) : c_(detail::checkedThreshold(c)) { setMu(mu); }
  void setMu(double mu) {
    if (!(mu >= 1.0)) throw std::invalid_argument("GncGmKernel: mu must be >= 1");
    mu_ = mu;
  }
  double mu() const { return mu_; }
  double rho(double e) const override {
    const double muc2 = mu_ * c_ * c_;
    return muc2 * e * e / (muc2 + e * e);
  }
  double weight(double e) const override {
    const double muc2 = mu_ * c_ * c_;
    const double s = muc2 / (muc2 + e * e);
    return s * s;
  }

 private:
  double c_;
  double mu_ = 1.0;
};

// GNC-TLS surrogate (doc 06 (6.9), Yang et al. eq. 13/14 adapted): target is
// truncated least squares ρ = min(e², c²). Weights have a three-branch closed
// form; the middle-branch cost 2ce√(μ(μ+1)) − μ(c²+e²) is continuous with e²
// and c² at the band edges (hand-verified in doc 06 / tests). μ → 0⁺ is
// near-convex; μ → ∞ is the hard 0/1 gate at e = c (NOTE: opposite direction
// to GM's μ).
class GncTlsKernel : public RobustKernel {
 public:
  explicit GncTlsKernel(double c, double mu = 1.0) : c_(detail::checkedThreshold(c)) { setMu(mu); }
  void setMu(double mu) {
    if (!(mu > 0.0)) throw std::invalid_argument("GncTlsKernel: mu must be > 0");
    mu_ = mu;
  }
  double mu() const { return mu_; }
  double rho(double e) const override {
    const double c2 = c_ * c_;
    const double e2 = e * e;
    if (e2 <= c2 * mu_ / (mu_ + 1.0)) return e2;
    if (e2 >= c2 * (mu_ + 1.0) / mu_) return c2;
    return 2.0 * c_ * e * std::sqrt(mu_ * (mu_ + 1.0)) - mu_ * (c2 + e2);
  }
  double weight(double e) const override {
    const double c2 = c_ * c_;
    const double e2 = e * e;
    if (e2 <= c2 * mu_ / (mu_ + 1.0)) return 1.0;
    if (e2 >= c2 * (mu_ + 1.0) / mu_) return 0.0;
    return c_ / e * std::sqrt(mu_ * (mu_ + 1.0)) - mu_;
  }

 private:
  double c_;
  double mu_ = 1.0;
};

}  // namespace sparsam
