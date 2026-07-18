#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sparsam/graph/factor_graph.hpp"
#include "sparsam/io/pose_graph_common.hpp"
#include "sparsam/slam/between_factor.hpp"

// Deterministic outlier injection for the M7 robustness bench
// (docs/design/07 §5, doc 06 §8): three false-loop-closure patterns per
// Sünderhauf's taxonomy, committed seeds, and outlier noise models COPIED
// from an existing closure — an outlier must not be detectable by its Ω
// (that would leak the labels). The harness returns the ground-truth outlier set
// (per closure ORDINAL — the factor's position among the graph's
// BetweenFactors, which equals its line position in a re-dumped g2o file, so
// the GTSAM oracle can consume the same truth).

namespace sparsam::bench {

enum class InjectionPattern { Random, Local, Clustered };

inline const char* patternName(InjectionPattern p) {
  switch (p) {
    case InjectionPattern::Random:
      return "random";
    case InjectionPattern::Local:
      return "local";
    default:
      return "clustered";
  }
}

struct Injection {
  // Indices into graph.factors() for every closure (dataset + injected) —
  // the robust set handed to GNC / the kernel harness.
  std::vector<std::size_t> closureFactorIndices;
  std::vector<bool> isOutlier;  // parallel to closureFactorIndices
  // Closure ordinals among ALL BetweenFactors (for the oracle CSV).
  std::vector<std::size_t> closureEdgeOrdinals;
};

namespace detail {

// A closure is any between-edge whose keys are not consecutive.
template <typename G>
bool isClosure(const Factor& f) {
  const auto* between = dynamic_cast<const BetweenFactor<G>*>(&f);
  if (between == nullptr) return false;
  const auto& k = f.keys();
  return k[1] > k[0] + 1 || k[0] > k[1] + 1;
}

template <typename G>
G randomOutlierPose(std::mt19937_64& rng);

template <>
inline SE2 randomOutlierPose<SE2>(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  return SE2::exp(Eigen::Vector3d(5.0 * u(rng), 5.0 * u(rng), 3.0 * u(rng)));
}

template <>
inline SE3 randomOutlierPose<SE3>(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Eigen::Matrix<double, 6, 1> xi;
  xi << 5.0 * u(rng), 5.0 * u(rng), 5.0 * u(rng), 2.0 * u(rng), 2.0 * u(rng), 2.0 * u(rng);
  return SE3::exp(xi);
}

}  // namespace detail

// Contaminates `pg` in place so that `ratio` of all closures are false, and
// returns the truth. `ratio` counts injected/(injected + existing): the
// dataset's own closures are presumed inliers.
template <typename G>
Injection injectOutliers(io::PoseGraphT<G>& pg, InjectionPattern pattern, double ratio,
                         std::uint64_t seed) {
  if (!(ratio >= 0.0 && ratio < 1.0)) throw std::invalid_argument("injectOutliers: bad ratio");
  std::mt19937_64 rng(seed);

  Injection out;
  // Existing closures + the ordinal bookkeeping.
  std::size_t edgeOrdinal = 0;
  SharedNoise closureNoise;
  Key minKey = 0, maxKey = 0;
  bool first = true;
  for (const auto& [key, var] : pg.initial.map()) {
    if (first) {
      minKey = maxKey = key;
      first = false;
    }
    minKey = std::min(minKey, key);
    maxKey = std::max(maxKey, key);
  }
  for (std::size_t i = 0; i < pg.graph.factors().size(); ++i) {
    const auto& f = *pg.graph.factors()[i];
    if (dynamic_cast<const BetweenFactor<G>*>(&f) == nullptr) continue;
    if (detail::isClosure<G>(f)) {
      out.closureFactorIndices.push_back(i);
      out.isOutlier.push_back(false);
      out.closureEdgeOrdinals.push_back(edgeOrdinal);
      if (!closureNoise) {
        closureNoise = GaussianNoise::SqrtInformation(f.noise().sqrtInformation());
      }
    }
    ++edgeOrdinal;
  }
  const std::size_t nTrue = out.closureFactorIndices.size();
  if (nTrue == 0) throw std::runtime_error("injectOutliers: dataset has no loop closures");
  const auto nFalse =
      static_cast<std::size_t>(std::llround(ratio / (1.0 - ratio) * static_cast<double>(nTrue)));

  const auto span = static_cast<long long>(maxKey - minKey);
  std::uniform_int_distribution<long long> pickKey(0, span);
  const auto randomPair = [&](long long minGap, long long maxGap) {
    for (int attempt = 0; attempt < 1000; ++attempt) {
      const long long i = pickKey(rng);
      const long long j = pickKey(rng);
      const long long gap = std::abs(i - j);
      if (gap < minGap || gap > maxGap) continue;
      const Key a = minKey + static_cast<Key>(std::min(i, j));
      const Key b = minKey + static_cast<Key>(std::max(i, j));
      if (pg.initial.exists(a) && pg.initial.exists(b)) return std::make_pair(a, b);
    }
    throw std::runtime_error("injectOutliers: could not sample a valid pair");
  };

  const auto addFalse = [&](Key a, Key b, const G& z) {
    out.closureFactorIndices.push_back(pg.graph.size());
    out.isOutlier.push_back(true);
    out.closureEdgeOrdinals.push_back(edgeOrdinal++);
    pg.graph.template emplace<BetweenFactor<G>>(a, b, z, closureNoise);
  };

  std::size_t injected = 0;
  if (pattern == InjectionPattern::Clustered) {
    // Groups of mutually-consistent false closures (they vote together —
    // the hard case): consecutive pairs sharing ONE false relative pose.
    constexpr std::size_t kCluster = 5;
    while (injected < nFalse) {
      const auto [a, b] = randomPair(20, span);
      const G z = detail::randomOutlierPose<G>(rng);
      for (std::size_t t = 0; t < kCluster && injected < nFalse; ++t) {
        const Key at = a + static_cast<Key>(t);
        const Key bt = b + static_cast<Key>(t);
        if (!pg.initial.exists(at) || !pg.initial.exists(bt)) break;
        addFalse(at, bt, z);
        ++injected;
      }
    }
  } else {
    const long long minGap = 2;
    const long long maxGap = pattern == InjectionPattern::Local ? 20 : span;
    while (injected < nFalse) {
      const auto [a, b] = randomPair(minGap, maxGap);
      addFalse(a, b, detail::randomOutlierPose<G>(rng));
      ++injected;
    }
  }
  return out;
}

}  // namespace sparsam::bench
