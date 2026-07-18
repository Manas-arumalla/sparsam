#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/linear/block_cholesky.hpp"
#include "sparsam/linear/block_matrix.hpp"
#include "sparsam/linear/block_pattern.hpp"
#include "sparsam/linear/dense_cholesky.hpp"
#include "sparsam/linear/ordering.hpp"

// The Schur-complement backend for bundle adjustment (docs/math/07 §§3–5,
// docs/design/08 §4): implements the M3 solver seam over the partitioned
// system (7.14) — cameras kept, points eliminated. Binding partition (the
// BAL key scheme, design 08 §3): keys 0…nc−1 are 9-dof cameras, keys ≥ nc
// are 3-dof points. Supported factors: binary camera–point (projection) and
// unary priors on a camera or a point; anything else throws (fail-closed —
// this backend's structure assumptions are exactly BA's).
//
// solveDamped: damp BOTH diagonals (+λI, matching Dense/SparseBackend), then
// Jacobi-scale the damped system (doc 07 (7.17), Ceres' default — flag on by
// default), form S = H_cc − H_cp H_pp⁻¹ H_cpᵀ into a co-visibility
// BlockMatrix, factor with the M4 BlockCholesky under AMD, back-substitute
// the points, un-scale. Seam contracts honored from day one: b() is the RAW
// gradient in the NATURAL full-variable layout (the M4 permuted-b lesson),
// δ likewise natural. Structure (patterns, orderings, symbolics, slot maps)
// builds once on the first linearize and is reused across iterations and λ
// retries (the M4/M7 seam discipline).

namespace sparsam::linear {

class SchurBackend {
 public:
  explicit SchurBackend(int numCameras, bool jacobiScaling = true)
      : nc_(numCameras), jacobi_(jacobiScaling) {
    if (numCameras <= 0) throw std::invalid_argument("SchurBackend: numCameras must be > 0");
  }

  double linearize(const FactorGraph& graph, const Values& v) {
    if (!built_) build(graph, v);
    for (auto& h : hcc_) h.setZero();
    for (auto& h : hpp_) h.setZero();
    for (auto& blocks : hcp_) {
      for (auto& w : blocks) w.setZero();
    }
    bc_.setZero();
    bp_.setZero();

    double cost = 0.0;
    Eigen::VectorXd r;
    std::vector<Eigen::MatrixXd> jac;
    for (const auto& f : graph.factors()) {
      f->linearize(v, r, jac);
      cost += r.squaredNorm();
      const auto& keys = f->keys();
      if (keys.size() == 2) {  // camera–point
        const auto cam = static_cast<int>(keys[0]);
        const auto pt = static_cast<int>(keys[1]) - nc_;
        // Structure is cached from the FIRST graph (build); a different
        // graph here must fail closed like SparseBackend does, not index
        // out of bounds (M8 review finding A-C2). New camera–point
        // PAIRS are caught by slotOf below; this catches wrong partitions.
        if (cam < 0 || cam >= nc_ || pt < 0 || pt >= np_) {
          throw std::logic_error("SchurBackend: factor keys outside the built structure");
        }
        hcc_[static_cast<std::size_t>(cam)].noalias() += jac[0].transpose() * jac[0];
        hpp_[static_cast<std::size_t>(pt)].noalias() += jac[1].transpose() * jac[1];
        hcp_[static_cast<std::size_t>(pt)][slotOf(pt, cam)].noalias() +=
            jac[0].transpose() * jac[1];
        bc_.segment<9>(9 * cam).noalias() -= jac[0].transpose() * r;
        bp_.segment<3>(3 * pt).noalias() -= jac[1].transpose() * r;
      } else {  // unary prior
        const auto key = static_cast<int>(keys[0]);
        if (key < 0 || key >= nc_ + np_) {
          throw std::logic_error("SchurBackend: factor keys outside the built structure");
        }
        if (key < nc_) {
          hcc_[static_cast<std::size_t>(key)].noalias() += jac[0].transpose() * jac[0];
          bc_.segment<9>(9 * key).noalias() -= jac[0].transpose() * r;
        } else {
          hpp_[static_cast<std::size_t>(key - nc_)].noalias() += jac[0].transpose() * jac[0];
          bp_.segment<3>(3 * (key - nc_)).noalias() -= jac[0].transpose() * r;
        }
      }
    }
    bNat_.segment(0, 9 * nc_) = bc_;
    bNat_.segment(9 * nc_, 3 * np_) = bp_;
    return cost;
  }

  const Eigen::VectorXd& b() const { return bNat_; }
  int dim() const { return built_ ? 9 * nc_ + 3 * np_ : 0; }

  double maxDiagonal() const {
    if (!built_) return 0.0;
    double m = 0.0;
    for (const auto& h : hcc_) m = std::max(m, h.diagonal().maxCoeff());
    for (const auto& h : hpp_) m = std::max(m, h.diagonal().maxCoeff());
    return m;
  }

  bool solveDamped(double lambda, Eigen::VectorXd& delta) {
    if (!built_) {
      throw std::logic_error("SchurBackend: solveDamped before linearize");
    }
    // 1. Damped diagonals (+λI, matching the other backends), then the
    //    Jacobi scale factors from the DAMPED diagonal (doc 07 §5).
    for (int c = 0; c < nc_; ++c) {
      hccWork_[static_cast<std::size_t>(c)] = hcc_[static_cast<std::size_t>(c)];
      hccWork_[static_cast<std::size_t>(c)].diagonal().array() += lambda;
    }
    for (int p = 0; p < np_; ++p) {
      hppWork_[static_cast<std::size_t>(p)] = hpp_[static_cast<std::size_t>(p)];
      hppWork_[static_cast<std::size_t>(p)].diagonal().array() += lambda;
    }
    if (jacobi_) {
      for (int c = 0; c < nc_; ++c) {
        for (int i = 0; i < 9; ++i) {
          const double d = hccWork_[static_cast<std::size_t>(c)](i, i);
          dc_(9 * c + i) = d > 0.0 ? 1.0 / std::sqrt(d) : 1.0;
        }
      }
      for (int p = 0; p < np_; ++p) {
        for (int i = 0; i < 3; ++i) {
          const double d = hppWork_[static_cast<std::size_t>(p)](i, i);
          dp_(3 * p + i) = d > 0.0 ? 1.0 / std::sqrt(d) : 1.0;
        }
      }
    } else {
      dc_.setOnes();
      dp_.setOnes();
    }

    // 2. Scaled damped point blocks, inverted (3×3, our Cholesky). A non-PD
    //    block fails the solve — LM's damping path handles it (doc 03).
    for (int p = 0; p < np_; ++p) {
      const auto dp = dp_.segment<3>(3 * p);
      Eigen::Matrix3d m = dp.asDiagonal() * hppWork_[static_cast<std::size_t>(p)] * dp.asDiagonal();
      Eigen::MatrixXd l = m;
      if (!choleskyInPlace(l)) return false;
      const Eigen::MatrixXd li = lowerInverse(l);
      hppInv_[static_cast<std::size_t>(p)] = li.transpose() * li;
    }

    // 3. Form the scaled S and reduced RHS into the co-visibility matrix.
    s_->setZero();
    for (int c = 0; c < nc_; ++c) {
      const auto dc = dc_.segment<9>(9 * c);
      const int pc = perm_[static_cast<std::size_t>(c)];
      s_->diag(pc).noalias() +=
          dc.asDiagonal() * hccWork_[static_cast<std::size_t>(c)] * dc.asDiagonal();
    }
    bcScaled_ = dc_.cwiseProduct(bc_);
    bTilde_ = bcScaled_;
    for (int p = 0; p < np_; ++p) {
      const auto& cams = observers_[static_cast<std::size_t>(p)];
      const auto dp = dp_.segment<3>(3 * p);
      const Eigen::Vector3d bpS = dp.cwiseProduct(bp_.segment<3>(3 * p));
      const Eigen::Vector3d mb = hppInv_[static_cast<std::size_t>(p)] * bpS;
      wScaled_.resize(cams.size());
      for (std::size_t a = 0; a < cams.size(); ++a) {
        const auto dc = dc_.segment<9>(9 * cams[a]);
        wScaled_[a].noalias() =
            dc.asDiagonal() * hcp_[static_cast<std::size_t>(p)][a] * dp.asDiagonal();
        bTilde_.segment<9>(9 * cams[a]).noalias() -= wScaled_[a] * mb;
      }
      for (std::size_t a = 0; a < cams.size(); ++a) {
        const Eigen::Matrix<double, 9, 3> wm = wScaled_[a] * hppInv_[static_cast<std::size_t>(p)];
        for (std::size_t bIdx = a; bIdx < cams.size(); ++bIdx) {
          const int pa = perm_[static_cast<std::size_t>(cams[a])];
          const int pb = perm_[static_cast<std::size_t>(cams[bIdx])];
          if (pa == pb) {
            s_->diag(pa).noalias() -= wm * wScaled_[bIdx].transpose();
          } else {
            const int col = std::min(pa, pb);
            const int row = std::max(pa, pb);
            const int slot = s_->offIndex(col, row);
            if (slot < 0) throw std::logic_error("SchurBackend: co-visibility slot missing");
            // Lower block (row, col) holds S(row, col) = W_row M W_colᵀ.
            if (pa > pb) {
              s_->off(col, slot).noalias() -= wm * wScaled_[bIdx].transpose();
            } else {
              s_->off(col, slot).noalias() -= (wm * wScaled_[bIdx].transpose()).transpose();
            }
          }
        }
      }
    }

    // 4. Factor and solve the reduced camera system (damping is already in).
    if (!chol_->factor(*s_, 0.0)) return false;
    yPerm_.resize(9 * nc_);
    for (int c = 0; c < nc_; ++c) {
      yPerm_.segment<9>(sPattern_->offset(perm_[static_cast<std::size_t>(c)])) =
          bTilde_.segment<9>(9 * c);
    }
    chol_->solveInPlace(yPerm_);
    yc_.resize(9 * nc_);
    for (int c = 0; c < nc_; ++c) {
      yc_.segment<9>(9 * c) =
          yPerm_.segment<9>(sPattern_->offset(perm_[static_cast<std::size_t>(c)]));
    }

    // 5. Back-substitute the points (7.16), un-scale, emit natural δ.
    delta.resize(dim());
    delta.segment(0, 9 * nc_) = dc_.cwiseProduct(yc_);
    for (int p = 0; p < np_; ++p) {
      const auto& cams = observers_[static_cast<std::size_t>(p)];
      const auto dp = dp_.segment<3>(3 * p);
      Eigen::Vector3d rhs = dp.cwiseProduct(bp_.segment<3>(3 * p));
      for (std::size_t a = 0; a < cams.size(); ++a) {
        const auto dc = dc_.segment<9>(9 * cams[a]);
        const Eigen::Matrix<double, 9, 3> w =
            dc.asDiagonal() * hcp_[static_cast<std::size_t>(p)][a] * dp.asDiagonal();
        rhs.noalias() -= w.transpose() * yc_.segment<9>(9 * cams[a]);
      }
      delta.segment<3>(9 * nc_ + 3 * p) =
          dp.cwiseProduct(hppInv_[static_cast<std::size_t>(p)] * rhs);
    }
    return true;
  }

 private:
  int slotOf(int point, int cam) const {
    const auto& cams = observers_[static_cast<std::size_t>(point)];
    const auto it = std::lower_bound(cams.begin(), cams.end(), cam);
    if (it == cams.end() || *it != cam) throw std::logic_error("SchurBackend: unknown observer");
    return static_cast<int>(it - cams.begin());
  }

  void build(const FactorGraph& graph, const Values& v) {
    np_ = static_cast<int>(v.size()) - nc_;
    if (np_ <= 0) throw std::invalid_argument("SchurBackend: no points in Values");
    // Keys must be exactly 0…nc+np−1 (the BAL scheme, design 08 §3): the
    // point index is key − nc, so a gapped key set would index observers_/
    // bp_ out of bounds — heap corruption, not a wrong answer (M8 exit
    // review, review finding A-C1). The map is key-ordered, so equality with a
    // running counter checks both bounds and contiguity.
    Key expected = 0;
    for (const auto& [key, var] : v.map()) {
      if (key != expected++) {
        throw std::invalid_argument("SchurBackend: keys must be contiguous 0..nc+np-1");
      }
      const int dof = variableDof(var);
      if (static_cast<int>(key) < nc_ ? dof != 9 : dof != 3) {
        throw std::invalid_argument("SchurBackend: key/partition dof mismatch");
      }
    }
    observers_.assign(static_cast<std::size_t>(np_), {});
    for (const auto& f : graph.factors()) {
      const auto& keys = f->keys();
      if (keys.size() == 1) {
        continue;  // unary priors touch only a diagonal block
      }
      if (keys.size() != 2 || static_cast<int>(keys[0]) >= nc_ || static_cast<int>(keys[1]) < nc_) {
        throw std::invalid_argument(
            "SchurBackend: only camera-point binaries and unary priors are supported");
      }
      observers_[static_cast<std::size_t>(static_cast<int>(keys[1]) - nc_)].push_back(
          static_cast<int>(keys[0]));
    }
    std::vector<std::pair<int, int>> edges;
    for (auto& cams : observers_) {
      std::sort(cams.begin(), cams.end());
      cams.erase(std::unique(cams.begin(), cams.end()), cams.end());
      for (std::size_t a = 0; a < cams.size(); ++a) {
        for (std::size_t bIdx = a + 1; bIdx < cams.size(); ++bIdx) {
          edges.emplace_back(cams[a], cams[bIdx]);
        }
      }
    }
    const BlockPattern natural(std::vector<int>(static_cast<std::size_t>(nc_), 9), edges);
    order_ = orderingFor(OrderingChoice::Amd, natural);
    sPattern_ = std::make_unique<BlockPattern>(permutePattern(natural, order_));
    s_ = std::make_unique<BlockMatrix>(*sPattern_);
    chol_ = std::make_unique<BlockCholesky>(*sPattern_);
    perm_.resize(order_.size());
    for (std::size_t k = 0; k < order_.size(); ++k) {
      perm_[static_cast<std::size_t>(order_[k])] = static_cast<int>(k);
    }

    hcc_.assign(static_cast<std::size_t>(nc_), Eigen::Matrix<double, 9, 9>::Zero());
    hccWork_ = hcc_;
    hpp_.assign(static_cast<std::size_t>(np_), Eigen::Matrix3d::Zero());
    hppWork_ = hpp_;
    hppInv_.assign(static_cast<std::size_t>(np_), Eigen::Matrix3d::Zero());
    hcp_.resize(static_cast<std::size_t>(np_));
    for (int p = 0; p < np_; ++p) {
      hcp_[static_cast<std::size_t>(p)].assign(observers_[static_cast<std::size_t>(p)].size(),
                                               Eigen::Matrix<double, 9, 3>::Zero());
    }
    bc_.setZero(9 * nc_);
    bp_.setZero(3 * np_);
    bNat_.setZero(9 * nc_ + 3 * np_);  // NOT dim(): built_ is still false here
    dc_.setOnes(9 * nc_);
    dp_.setOnes(3 * np_);
    built_ = true;
  }

  int nc_;
  int np_ = 0;
  bool jacobi_;
  bool built_ = false;

  std::vector<std::vector<int>> observers_;  // per point, sorted unique cameras
  std::vector<Eigen::Matrix<double, 9, 9>> hcc_, hccWork_;
  std::vector<Eigen::Matrix3d> hpp_, hppWork_, hppInv_;
  std::vector<std::vector<Eigen::Matrix<double, 9, 3>>> hcp_;  // by point, by observer slot
  std::vector<Eigen::Matrix<double, 9, 3>> wScaled_;           // per-point workspace
  Eigen::VectorXd bc_, bp_, bNat_, bcScaled_, bTilde_, dc_, dp_, yc_, yPerm_;

  std::vector<int> order_;  // AMD over the co-visibility graph
  std::vector<int> perm_;   // camera → permuted block
  std::unique_ptr<BlockPattern> sPattern_;
  std::unique_ptr<BlockMatrix> s_;
  std::unique_ptr<BlockCholesky> chol_;
};

}  // namespace sparsam::linear
