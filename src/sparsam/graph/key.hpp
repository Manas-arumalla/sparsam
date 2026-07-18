#pragma once

#include <cstdint>

namespace sparsam {

// Variable identifier. symbol('x', 3) packs a one-char tag into the top byte
// for readable debug output; plain integers work too.
using Key = std::uint64_t;

constexpr Key symbol(char c, std::uint64_t index) {
  return (static_cast<Key>(static_cast<unsigned char>(c)) << 56) | (index & 0x00FFFFFFFFFFFFFFULL);
}
constexpr char symbolChar(Key k) { return static_cast<char>(k >> 56); }
constexpr std::uint64_t symbolIndex(Key k) { return k & 0x00FFFFFFFFFFFFFFULL; }

}  // namespace sparsam
