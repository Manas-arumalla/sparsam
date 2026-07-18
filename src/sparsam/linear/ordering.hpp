#pragma once

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

#include "sparsam/linear/block_pattern.hpp"

// Fill-reducing orderings (docs/math/04 §3), both self-implemented from the
// derivations — no SuiteSparse (the dependency policy). An ordering is returned as the
// elimination sequence: order[k] = block eliminated k-th. Any permutation is
// CORRECT; quality is measured by the committed fill table (doc §3.3), never
// assumed.

namespace sparsam::linear {

// Choice enum lives here so the dispatch below is single-sourced (backend,
// benchmark, and tests all use orderingFor — M4 review: three drifting copies).
enum class OrderingChoice { Natural, Rcm, Amd };

namespace detail {

// Allocation-free degree — fullAdj() allocates and must NOT be called just
// for a size (M4 review: it sat inside RCM's sort comparator).
inline int degree(const BlockPattern& p, int i) {
  return static_cast<int>(p.earlierCols(i).size() + p.lowerRows(i).size());
}

// Full undirected adjacency of block i: earlier neighbors (< i) then later
// ones (> i) — both sorted, and every earlier index < i < every later index,
// so the concatenation is sorted.
inline std::vector<int> fullAdj(const BlockPattern& p, int i) {
  std::vector<int> adj = p.earlierCols(i);
  const auto& later = p.lowerRows(i);
  adj.insert(adj.end(), later.begin(), later.end());
  return adj;
}

// BFS level structure from `start`; returns (farthest vertex of minimum
// degree in the last level, eccentricity). visited/level are reused buffers.
inline std::pair<int, int> bfsFarthest(const BlockPattern& p, int start, std::vector<int>& level) {
  level.assign(static_cast<std::size_t>(p.numBlocks()), -1);
  std::vector<int> queue{start};
  level[static_cast<std::size_t>(start)] = 0;
  int ecc = 0;
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const int v = queue[head];
    for (int w : fullAdj(p, v)) {
      if (level[static_cast<std::size_t>(w)] < 0) {
        level[static_cast<std::size_t>(w)] = level[static_cast<std::size_t>(v)] + 1;
        ecc = std::max(ecc, level[static_cast<std::size_t>(w)]);
        queue.push_back(w);
      }
    }
  }
  int best = start;
  int bestDeg = degree(p, start);
  for (int v : queue) {
    if (level[static_cast<std::size_t>(v)] == ecc) {
      const int deg = degree(p, v);
      if (level[static_cast<std::size_t>(best)] != ecc || deg < bestDeg) {
        best = v;
        bestDeg = deg;
      }
    }
  }
  return {best, ecc};
}

}  // namespace detail

// Reverse Cuthill–McKee (doc 04 §3.1): pseudo-peripheral start via George–Liu
// double BFS, level-set traversal in increasing-degree order, reversed.
// Handles disconnected graphs component by component.
inline std::vector<int> rcmOrdering(const BlockPattern& p) {
  const int n = p.numBlocks();
  std::vector<int> order;
  order.reserve(static_cast<std::size_t>(n));
  std::vector<bool> done(static_cast<std::size_t>(n), false);
  std::vector<int> level;

  for (int seed = 0; seed < n; ++seed) {
    if (done[static_cast<std::size_t>(seed)]) continue;
    // George–Liu: iterate BFS-to-farthest until eccentricity stops growing.
    int start = seed;
    int ecc = -1;
    for (;;) {
      const auto [far, e] = detail::bfsFarthest(p, start, level);
      if (e <= ecc) break;
      ecc = e;
      start = far;
    }
    // Cuthill–McKee from `start` over this component.
    const std::size_t componentBegin = order.size();
    order.push_back(start);
    done[static_cast<std::size_t>(start)] = true;
    for (std::size_t head = componentBegin; head < order.size(); ++head) {
      std::vector<int> next;
      for (int w : detail::fullAdj(p, order[head])) {
        if (!done[static_cast<std::size_t>(w)]) {
          done[static_cast<std::size_t>(w)] = true;
          next.push_back(w);
        }
      }
      std::sort(next.begin(), next.end(),
                [&](int a, int b) { return detail::degree(p, a) < detail::degree(p, b); });
      order.insert(order.end(), next.begin(), next.end());
    }
  }
  std::reverse(order.begin(), order.end());
  return order;
}

// Approximate minimum degree (doc 04 §3.2, re-derived from ADD96): quotient
// graph with elements, element absorption, and the approximate external
// degree bound (4.2). Simplifications, journaled: linear-scan minimum (O(n²)
// total — fine at pose-graph scale) and no supervariable detection (identical
// ordering-quality class; revisit if M8's BA graphs demand it).
inline std::vector<int> amdOrdering(const BlockPattern& p) {
  const int n = p.numBlocks();
  std::vector<std::vector<int>> varAdj(static_cast<std::size_t>(n));   // A_i: live variable edges
  std::vector<std::vector<int>> elemAdj(static_cast<std::size_t>(n));  // E_i: adjacent elements
  std::vector<std::vector<int>> members(static_cast<std::size_t>(n));  // L_e for element e
  std::vector<bool> eliminated(static_cast<std::size_t>(n), false);
  std::vector<bool> elementAlive(static_cast<std::size_t>(n), false);
  std::vector<int> degree(static_cast<std::size_t>(n), 0);  // d̂
  std::vector<int> stamp(static_cast<std::size_t>(n), -1);  // scratch marker

  for (int i = 0; i < n; ++i) {
    varAdj[static_cast<std::size_t>(i)] = detail::fullAdj(p, i);
    degree[static_cast<std::size_t>(i)] =
        static_cast<int>(varAdj[static_cast<std::size_t>(i)].size());
  }

  std::vector<int> order;
  order.reserve(static_cast<std::size_t>(n));

  for (int k = 0; k < n; ++k) {
    // 1. Pick the live variable of minimum approximate degree.
    int pMin = -1;
    for (int i = 0; i < n; ++i) {
      if (!eliminated[static_cast<std::size_t>(i)] &&
          (pMin < 0 ||
           degree[static_cast<std::size_t>(i)] < degree[static_cast<std::size_t>(pMin)])) {
        pMin = i;
      }
    }
    order.push_back(pMin);
    eliminated[static_cast<std::size_t>(pMin)] = true;

    // 2. Form element p: L_p = (A_p ∪ ∪_{e∈E_p} L_e) minus dead vertices.
    std::vector<int>& lp = members[static_cast<std::size_t>(pMin)];
    lp.clear();
    const int myStamp = k;
    const auto absorb = [&](int v) {
      if (!eliminated[static_cast<std::size_t>(v)] &&
          stamp[static_cast<std::size_t>(v)] != myStamp) {
        stamp[static_cast<std::size_t>(v)] = myStamp;
        lp.push_back(v);
      }
    };
    for (int v : varAdj[static_cast<std::size_t>(pMin)]) absorb(v);
    for (int e : elemAdj[static_cast<std::size_t>(pMin)]) {
      if (!elementAlive[static_cast<std::size_t>(e)]) continue;
      for (int v : members[static_cast<std::size_t>(e)]) absorb(v);
      elementAlive[static_cast<std::size_t>(e)] = false;  // absorbed into p (doc §3.2)
    }
    elementAlive[static_cast<std::size_t>(pMin)] = true;

    // 3+4. Update each member: prune A_i, attach element p, recompute d̂ (4.2).
    // |L_e \ L_p| is computed per member below by scanning e's (short, at
    // pose-graph sparsity) member list against the L_p stamps — a journaled
    // simplification of ADD96's single-scan w[e] bookkeeping.
    const int lpSize = static_cast<int>(lp.size());
    for (int i : lp) {
      auto& ai = varAdj[static_cast<std::size_t>(i)];
      ai.erase(std::remove_if(ai.begin(), ai.end(),
                              [&](int v) {
                                return eliminated[static_cast<std::size_t>(v)] ||
                                       stamp[static_cast<std::size_t>(v)] == myStamp;
                              }),
               ai.end());
      auto& ei = elemAdj[static_cast<std::size_t>(i)];
      ei.erase(std::remove_if(ei.begin(), ei.end(),
                              [&](int e) { return !elementAlive[static_cast<std::size_t>(e)]; }),
               ei.end());
      ei.push_back(pMin);
      // Approximate degree (4.2): |A_i| + |L_p \ {i}| + Σ_{e ∈ E_i, e≠p} |L_e \ L_p|,
      // capped by n−k−1 and by the previous bound's growth.
      long long sumExternal = 0;
      for (int e : ei) {
        if (e == pMin) continue;
        int cnt = 0;  // |L_e \ L_p| — small element lists at pose-graph sparsity
        for (int v : members[static_cast<std::size_t>(e)]) {
          if (!eliminated[static_cast<std::size_t>(v)] &&
              stamp[static_cast<std::size_t>(v)] != myStamp) {
            ++cnt;
          }
        }
        sumExternal += cnt;
      }
      const long long bound1 = n - k - 1;
      const long long bound2 =
          static_cast<long long>(degree[static_cast<std::size_t>(i)]) + (lpSize - 1);
      const long long bound3 = static_cast<long long>(ai.size()) + (lpSize - 1) + sumExternal;
      degree[static_cast<std::size_t>(i)] =
          static_cast<int>(std::min(bound1, std::min(bound2, bound3)));
    }
  }
  return order;
}

// Single-source ordering dispatch. NO default case: a new OrderingChoice
// must be handled here or the build fails — never silently mapped to natural
// (M4 review: the benchmark's copy had exactly that failure mode).
inline std::vector<int> orderingFor(OrderingChoice c, const BlockPattern& p) {
  switch (c) {
    case OrderingChoice::Natural: {
      std::vector<int> o(static_cast<std::size_t>(p.numBlocks()));
      for (int i = 0; i < p.numBlocks(); ++i) o[static_cast<std::size_t>(i)] = i;
      return o;
    }
    case OrderingChoice::Rcm:
      return rcmOrdering(p);
    case OrderingChoice::Amd:
      return amdOrdering(p);
  }
  return {};  // unreachable
}

inline const char* orderingName(OrderingChoice c) {
  switch (c) {
    case OrderingChoice::Natural:
      return "natural";
    case OrderingChoice::Rcm:
      return "rcm";
    case OrderingChoice::Amd:
      return "amd";
  }
  return "?";
}

// New block indices from an elimination order: block order[k] becomes k.
inline BlockPattern permutePattern(const BlockPattern& p, const std::vector<int>& order) {
  const int n = p.numBlocks();
  assert(static_cast<int>(order.size()) == n);
  std::vector<int> newIndex(static_cast<std::size_t>(n), -1);
  for (int k = 0; k < n; ++k) newIndex[static_cast<std::size_t>(order[k])] = k;
  std::vector<int> dims(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    dims[static_cast<std::size_t>(newIndex[static_cast<std::size_t>(i)])] = p.blockDim(i);
  }
  std::vector<std::pair<int, int>> edges;
  for (int j = 0; j < n; ++j) {
    for (int i : p.lowerRows(j)) {
      edges.emplace_back(newIndex[static_cast<std::size_t>(j)],
                         newIndex[static_cast<std::size_t>(i)]);
    }
  }
  return BlockPattern(std::move(dims), edges);
}

}  // namespace sparsam::linear
