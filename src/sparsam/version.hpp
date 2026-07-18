#pragma once

namespace sparsam {

// Library version as "major.minor.patch". The value is injected by the build
// system from the CMake project version (SPARSAM_VERSION compile definition),
// so CMakeLists.txt is the single source of truth.
const char* version();

}  // namespace sparsam
