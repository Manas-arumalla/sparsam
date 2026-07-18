#pragma once

#include <Eigen/Core>
#include <cctype>
#include <istream>
#include <stdexcept>
#include <string>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/graph/values.hpp"
#include "sparsam/linear/dense_cholesky.hpp"
#include "sparsam/slam/prior_factor.hpp"

// Shared fail-closed core for the pose-graph readers (docs/design/06 §1):
// everything contract-bearing lives here ONCE, so a fail-closed fix can never
// fork between the 2D and 3D readers; only the format loops stay per-format.
// Policy: unknown tags throw (silently skipping 3D/landmark content would
// hand the optimizer a different problem than the file describes); negative
// ids throw (Keys are unsigned — a negative id would wrap into a huge
// valid-looking key and break anchorFirstPose's lowest-key contract);
// duplicate vertices throw; self-loop edges throw; edges to missing vertices
// throw at end-of-parse;
// only blank lines and '#' comments are skipped. Readers are gauge-NEUTRAL —
// anchoring is the harness's job (anchorFirstPose below).

namespace sparsam::io {

template <typename G>
struct PoseGraphT {
  FactorGraph graph;
  Values initial;
};

namespace detail {

[[noreturn]] inline void fail(int lineNo, const std::string& what) {
  throw std::runtime_error("pose_graph: line " + std::to_string(lineNo) + ": " + what);
}

inline void checkId(long long id, int lineNo) {
  if (id < 0) fail(lineNo, "negative vertex id " + std::to_string(id));
}

// Ids must be pure non-negative integers: "0.5" would silently extract as 0
// and shift every following field one slot (M6 review) — a single corrupted
// byte in the id column must throw, not reinterpret the line.
inline long long readId(std::istream& ls, int lineNo) {
  ls >> std::ws;
  if (ls.peek() == '+') fail(lineNo, "non-integer vertex id");  // '+5' is corruption too
  long long id = 0;
  if (!(ls >> id)) fail(lineNo, "malformed vertex id");
  const int next = ls.peek();
  if (next != std::char_traits<char>::eof() && std::isspace(next) == 0) {
    fail(lineNo, "non-integer vertex id");
  }
  checkId(id, lineNo);
  return id;
}

// Trailing content after the last expected field means the line describes a
// different problem than the parser understood (M6 review: a 36-entry
// full-matrix Ω dump would otherwise be silently truncated to 21).
inline void requireLineEnd(std::istream& ls, int lineNo) {
  std::string extra;
  if (ls >> extra) fail(lineNo, "trailing content '" + extra + "'");
}

// Ω = LLᵀ (our Cholesky) ⇒ whitening W = Lᵀ, so WᵀW = Ω (doc 02).
template <int N>
SharedNoise noiseFromInformation(const Eigen::Matrix<double, N, N>& omega, int lineNo) {
  Eigen::MatrixXd l = omega;
  if (!linear::choleskyInPlace(l)) fail(lineNo, "information matrix not SPD");
  return GaussianNoise::SqrtInformation(l.transpose());
}

template <typename G>
void insertVertex(PoseGraphT<G>& out, long long id, const G& pose, int lineNo) {
  checkId(id, lineNo);
  if (out.initial.exists(static_cast<Key>(id))) fail(lineNo, "duplicate vertex");
  out.initial.insert(static_cast<Key>(id), pose);
}

template <typename G>
void finish(const PoseGraphT<G>& out) {
  for (const auto& f : out.graph.factors()) {
    for (Key k : f->keys()) {
      if (!out.initial.exists(k)) {
        throw std::runtime_error("pose_graph: edge references missing vertex " + std::to_string(k));
      }
    }
  }
}

}  // namespace detail

// Harness-side gauge anchor (docs/design/05): tight prior on the LOWEST key —
// deterministic and identical across solvers. Sigma documented in benchmarks.
template <typename G>
void anchorFirstPose(PoseGraphT<G>& pg, double sigma = 1e-3) {
  if (pg.initial.size() == 0) throw std::runtime_error("anchorFirstPose: empty problem");
  const Key first = pg.initial.map().begin()->first;
  pg.graph.template emplace<PriorFactor<G>>(
      first, pg.initial.template at<G>(first),
      GaussianNoise::Sigmas(Eigen::VectorXd::Constant(G::kDof, sigma)));
}

}  // namespace sparsam::io
