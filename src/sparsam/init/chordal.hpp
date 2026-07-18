#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <map>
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
#include "sparsam/slam/between_factor.hpp"

// Chordal initialization (docs/math/05, docs/design/06 §4): relax rotation
// averaging to a linear least squares over matrix entries (row-decoupled —
// three subproblems sharing ONE coefficient matrix in 3D, one in 2D), project
// each relaxed block back to the group (Davenport q-method — SVD-free per
// ADR-5), then solve the exactly-linear translation problem, and return
// Values gauge-transported so the anchor node equals the caller's anchorPose
// (the harness prior pins that pose; an identity-gauge result would fight it).
//
// The linear systems live on the pose-graph block sparsity and are solved by
// the M4 stack directly (BlockPattern → AMD → BlockCholesky): one symbolic +
// one numeric factorization per system, multiple right-hand sides. The
// initializer consumes BetweenFactor<G> edges only; it returns values for
// exactly the keys that appear in those edges. Fail-closed: no edges,
// self-loop edges, anchor not in the edge set, disconnected graphs (non-SPD
// Cholesky), and projection stalls all throw.

namespace sparsam::init {

namespace detail {

// Davenport K(M) (doc 05 (2.2), w-first): tr(R(q)ᵀM) = qᵀ K(M) q.
inline Eigen::Matrix4d davenportK(const Eigen::Matrix3d& m) {
  Eigen::Matrix4d k;
  const Eigen::Vector3d z(m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1));
  k(0, 0) = m.trace();
  k.block<1, 3>(0, 1) = z.transpose();
  k.block<3, 1>(1, 0) = z;
  k.block<3, 3>(1, 1) = m + m.transpose() - m.trace() * Eigen::Matrix3d::Identity();
  return k;
}

// λ is the TOP eigenvalue of symmetric K iff (λ+tol)·I − K ⪰ 0 — checked
// with our own 4×4 Cholesky. This is the acceptance certificate for the
// power iteration below: a converged iterate can be a NON-top eigenvector
// (any eigenvector is a fixed point of the iteration), and no sign/trace
// heuristic detects that — the M6 exit review proved the previous tr>0 gate
// both rejected legitimate 180° rotations and accepted non-optimal ones
// (max_R tr(RᵀM) = σ₁+σ₂±σ₃ > 0 for every M ≠ 0, so a non-positive trace
// never meant "ambiguous"; it always meant "wrong eigenvector").
inline bool isTopEigenpair(const Eigen::Matrix4d& k, double lambda, double tol) {
  Eigen::MatrixXd test = (lambda + tol) * Eigen::Matrix4d::Identity() - k;
  return linear::choleskyInPlace(test);
}

// Frobenius-nearest PROPER rotation to m (doc 05 §2, amended at the M6 exit
// review): CERTIFIED top eigenvector of K(M) via power iteration on the
// Gershgorin-shifted (PSD) matrix. Handles det(m) < 0 without an SVD
// det-correction. A rejected certificate restarts from a deterministically
// perturbed iterate — the perturbation re-injects the top-eigenvector
// component the previous fixed point lacked, so the restart provably
// escapes. Fail-closed on zero input or exhausted restarts. Ties in the top
// eigenvalue certify either maximizer — the chordal-nearest rotation is
// genuinely non-unique there and any maximizer is a valid projection.
inline SO3 projectToSO3(const Eigen::Matrix3d& m) {
  const Eigen::Matrix4d k = davenportK(m);
  const double shift = k.cwiseAbs().rowwise().sum().maxCoeff();
  if (!(shift > 0.0)) throw std::runtime_error("chordal: projecting a zero block");
  const Eigen::Matrix4d kp = k + shift * Eigen::Matrix4d::Identity();
  constexpr int kMaxIters = 2000;  // 4×4 mults are ~free; widens the small-gap window
  constexpr double kTol = 1e-14;   // unit-norm iterates; extra 4×4 mults are free
  // Generic directions (no symmetry, no zero/equal components): orthogonality
  // to the top eigenspace of a given K is measure-zero, and rounding plus
  // re-perturbation breaks even a contrived exact orthogonality.
  const Eigen::Vector4d generic0 = Eigen::Vector4d(0.5377, -0.7761, 0.2531, 0.2117).normalized();
  const Eigen::Vector4d generic1 = Eigen::Vector4d(-0.1841, 0.3562, 0.8177, -0.4149).normalized();
  Eigen::Vector4d q = generic0;
  constexpr int kMaxRestarts = 8;
  for (int attempt = 0; attempt < kMaxRestarts; ++attempt) {
    for (int it = 0; it < kMaxIters; ++it) {
      Eigen::Vector4d next = kp * q;
      const double n = next.norm();
      if (n < 1e-300) break;  // annihilated — restart perturbed
      next /= n;
      const bool converged = (next - q).norm() < kTol;
      q = next;
      if (converged) break;
    }
    if (isTopEigenpair(kp, q.dot(kp * q), 1e-9 * shift)) {
      return SO3(Eigen::Quaterniond(q(0), q(1), q(2), q(3)));
    }
    // Converged to a non-top eigenvector: mix in a generic direction and
    // resume — the top component is now O(0.1) and must dominate.
    q = (q + 0.25 * (attempt % 2 == 0 ? generic1 : generic0)).normalized();
  }
  throw std::runtime_error("chordal: rotation projection did not converge");
}

inline SO2 projectToSO2(const Eigen::Vector2d& v) {
  const double n = v.norm();
  if (n < 1e-12) throw std::runtime_error("chordal: projecting a zero block");
  return SO2(v.x() / n, v.y() / n);
}

// Anchored block LS on the pose-graph sparsity (doc 05 §1.3): assemble A
// once, factor once (AMD-ordered, M4 stack), solve many right-hand sides.
// Follows SparseBackend's permutation plumbing; uniform block dimension.
class BlockLs {
 public:
  BlockLs(int numBlocks, int blockDim, const std::vector<std::pair<int, int>>& edges)
      : d_(blockDim),
        natural_(std::vector<int>(static_cast<std::size_t>(numBlocks), blockDim), edges),
        order_(linear::orderingFor(linear::OrderingChoice::Amd, natural_)),
        pattern_(linear::permutePattern(natural_, order_)),
        a_(pattern_),
        chol_(pattern_) {
    perm_.resize(order_.size());
    for (std::size_t k = 0; k < order_.size(); ++k) {
      perm_[static_cast<std::size_t>(order_[k])] = static_cast<int>(k);
    }
    a_.setZero();
  }

  void addDiag(int i, const Eigen::MatrixXd& m) {
    a_.diag(perm_[static_cast<std::size_t>(i)]) += m;
  }

  // A(i, j) += m for i ≠ j (the symmetric mirror is implicit — lower storage).
  void addOff(int i, int j, const Eigen::MatrixXd& m) {
    const int pi = perm_[static_cast<std::size_t>(i)];
    const int pj = perm_[static_cast<std::size_t>(j)];
    const int col = std::min(pi, pj);
    const int row = std::max(pi, pj);
    const int slot = a_.offIndex(col, row);
    if (slot < 0) throw std::logic_error("chordal: edge missing from pattern");
    // Lower-triangle block (row, col) holds A(row, col); transpose if the
    // permutation flipped which index is the row.
    if (pi > pj) {
      a_.off(col, slot) += m;
    } else {
      a_.off(col, slot) += m.transpose();
    }
  }

  // Disconnected graphs make the anchored system singular — surfaced here.
  void factor() {
    if (!chol_.factor(a_, 0.0)) {
      throw std::runtime_error("chordal: normal equations not SPD (disconnected graph?)");
    }
  }

  Eigen::VectorXd solve(const Eigen::VectorXd& cNatural) const {
    Eigen::VectorXd cp(pattern_.dim());
    for (int j = 0; j < pattern_.numBlocks(); ++j) {
      cp.segment(pattern_.offset(j), d_) =
          cNatural.segment(order_[static_cast<std::size_t>(j)] * d_, d_);
    }
    chol_.solveInPlace(cp);
    Eigen::VectorXd x(pattern_.dim());
    for (int j = 0; j < pattern_.numBlocks(); ++j) {
      x.segment(order_[static_cast<std::size_t>(j)] * d_, d_) = cp.segment(pattern_.offset(j), d_);
    }
    return x;
  }

 private:
  int d_;
  linear::BlockPattern natural_;
  std::vector<int> order_;
  linear::BlockPattern pattern_;  // permuted
  linear::BlockMatrix a_;
  linear::BlockCholesky chol_;
  std::vector<int> perm_;  // natural block → permuted block
};

template <typename G>
struct ChordalTraits;

// 3D (doc 05 §1.1): unknowns are the ROWS of each Mᵢ; residual per edge is
// mⱼ − R̃ᵀmᵢ, three subproblems (anchor rows e₁,e₂,e₃) share one matrix.
template <>
struct ChordalTraits<SE3> {
  static constexpr int kRotDim = 3;
  static constexpr int kNumRhs = 3;
  static Eigen::Matrix3d edgeMatrix(const SE3& z) { return z.rotation().matrix().transpose(); }
  static Eigen::Vector3d anchorValue(int rhs) { return Eigen::Vector3d::Unit(rhs); }
  static SO3 recover(const std::vector<Eigen::VectorXd>& x, int node) {
    Eigen::Matrix3d m;
    for (int a = 0; a < 3; ++a) m.row(a) = x[static_cast<std::size_t>(a)].segment<3>(3 * node);
    return projectToSO3(m);
  }
};

// 2D (doc 05 §1.4): unknown is the first COLUMN vᵢ of each Rᵢ; residual is
// vⱼ − R(θ̃)vᵢ (2D rotations commute), one subproblem, anchor v = (1, 0).
template <>
struct ChordalTraits<SE2> {
  static constexpr int kRotDim = 2;
  static constexpr int kNumRhs = 1;
  static Eigen::Matrix2d edgeMatrix(const SE2& z) { return z.rotation().matrix(); }
  static Eigen::Vector2d anchorValue(int) { return {1.0, 0.0}; }
  static SO2 recover(const std::vector<Eigen::VectorXd>& x, int node) {
    return projectToSO2(x[0].segment<2>(2 * node));
  }
};

}  // namespace detail

template <typename G>
Values chordalInit(const FactorGraph& graph, Key anchorKey, const G& anchorPose) {
  using Traits = detail::ChordalTraits<G>;
  using Rot = decltype(Traits::recover(std::declval<const std::vector<Eigen::VectorXd>&>(), 0));
  constexpr int d = Traits::kRotDim;

  // Collect BetweenFactor<G> edges; everything else (priors, other groups)
  // belongs to the refinement objective, not to rotation averaging.
  struct Edge {
    Key i, j;
    const G* z;
  };
  std::vector<Edge> edges;
  std::map<Key, int> index;  // ascending-Key node indexing, deterministic
  for (const auto& f : graph.factors()) {
    const auto* between = dynamic_cast<const BetweenFactor<G>*>(f.get());
    if (between == nullptr) continue;
    const Key i = between->keys()[0];
    const Key j = between->keys()[1];
    if (i == j) throw std::runtime_error("chordal: self-loop edge");
    edges.push_back({i, j, &between->measured()});
    index.emplace(i, 0);
    index.emplace(j, 0);
  }
  if (edges.empty()) throw std::runtime_error("chordal: no between factors in graph");
  if (index.find(anchorKey) == index.end()) {
    throw std::runtime_error("chordal: anchor key not in any between factor");
  }
  int next = 0;
  for (auto& [key, idx] : index) idx = next++;
  const int n = next;
  const int anchor = index.at(anchorKey);

  // Pattern edges over ALL nodes (anchor included — its blocks are assembled
  // as identity with zero coupling, which keeps node indexing trivial and the
  // system SPD; its solution is exactly the anchor value by construction).
  std::vector<std::pair<int, int>> patternEdges;
  patternEdges.reserve(edges.size());
  for (const auto& e : edges) patternEdges.emplace_back(index.at(e.i), index.at(e.j));

  // ---- Rotations (doc 05 §1): residual x_j − B x_i, B orthogonal ⇒ BᵀB = I.
  detail::BlockLs rot(n, d, patternEdges);
  std::vector<Eigen::VectorXd> c(Traits::kNumRhs, Eigen::VectorXd::Zero(n * d));
  const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(d, d);
  rot.addDiag(anchor, identity);  // pins the anchor block: x_anchor = anchor value
  for (int r = 0; r < Traits::kNumRhs; ++r) {
    c[static_cast<std::size_t>(r)].segment(anchor * d, d) = Traits::anchorValue(r);
  }
  for (const auto& e : edges) {
    const int i = index.at(e.i);
    const int j = index.at(e.j);
    const Eigen::MatrixXd b = Traits::edgeMatrix(*e.z);
    if (i == anchor) {  // x_j = B·e known ⇒ A(j,j) += I, c_j += B·e
      rot.addDiag(j, identity);
      for (int r = 0; r < Traits::kNumRhs; ++r) {
        c[static_cast<std::size_t>(r)].segment(j * d, d) += b * Traits::anchorValue(r);
      }
    } else if (j == anchor) {  // B·x_i = e ⇒ A(i,i) += I, c_i += Bᵀ·e
      rot.addDiag(i, identity);
      for (int r = 0; r < Traits::kNumRhs; ++r) {
        c[static_cast<std::size_t>(r)].segment(i * d, d) += b.transpose() * Traits::anchorValue(r);
      }
    } else {  // A(i,i) += I, A(j,j) += I, A(i,j) += −Bᵀ
      rot.addDiag(i, identity);
      rot.addDiag(j, identity);
      rot.addOff(i, j, -b.transpose());
    }
  }
  rot.factor();
  std::vector<Eigen::VectorXd> x;
  x.reserve(static_cast<std::size_t>(Traits::kNumRhs));
  for (int r = 0; r < Traits::kNumRhs; ++r) x.push_back(rot.solve(c[static_cast<std::size_t>(r)]));

  std::vector<Rot> rotations;
  rotations.reserve(static_cast<std::size_t>(n));
  for (int node = 0; node < n; ++node) {
    rotations.push_back(node == anchor ? Rot() : Traits::recover(x, node));
  }

  // ---- Translations (doc 05 §3): exactly linear given rotations; identity
  // gauge (anchor t = 0). Residual t_j − t_i − R_i·t̃.
  constexpr int t = G::kAmbientDim;
  detail::BlockLs trans(n, t, patternEdges);
  Eigen::VectorXd ct = Eigen::VectorXd::Zero(n * t);
  const Eigen::MatrixXd identityT = Eigen::MatrixXd::Identity(t, t);
  trans.addDiag(anchor, identityT);  // t_anchor = 0 (ct segment already zero)
  for (const auto& e : edges) {
    const int i = index.at(e.i);
    const int j = index.at(e.j);
    const Eigen::VectorXd y = rotations[static_cast<std::size_t>(i)] * e.z->translation();
    if (i == anchor) {  // t_j = y
      trans.addDiag(j, identityT);
      ct.segment(j * t, t) += y;
    } else if (j == anchor) {  // −t_i = y ⇒ A(i,i) += I, c_i += −y
      trans.addDiag(i, identityT);
      ct.segment(i * t, t) -= y;
    } else {
      trans.addDiag(i, identityT);
      trans.addDiag(j, identityT);
      trans.addOff(i, j, -identityT);
      ct.segment(i * t, t) -= y;
      ct.segment(j * t, t) += y;
    }
  }
  trans.factor();
  const Eigen::VectorXd tsol = trans.solve(ct);

  // ---- Compose and gauge-transport (docs/design/06 §4): the solve gauge has
  // the anchor at identity, so T = anchorPose and X_i ← anchorPose · X_i.
  Values out;
  for (const auto& [key, node] : index) {
    const G solved(rotations[static_cast<std::size_t>(node)], tsol.segment(node * t, t));
    out.insert(key, anchorPose * solved);
  }
  return out;
}

}  // namespace sparsam::init
