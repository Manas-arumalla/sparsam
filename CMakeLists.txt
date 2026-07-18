cmake_minimum_required(VERSION 3.22)

project(sparsam
  VERSION 0.1.0
  DESCRIPTION "Sparse Smoothing And Mapping, built from scratch"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Static lib will be linked into pybind11 shared modules later — needs PIC.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Release Debug RelWithDebInfo MinSizeRel)
endif()

option(SPARSAM_BUILD_TESTS "Build unit tests" ON)
option(SPARSAM_BUILD_EXAMPLES "Build example/experiment binaries" ON)
option(SPARSAM_SANITIZE "Build with ASan/UBSan" OFF)
# the dependency policy bench tier: baselines link only behind this switch — core CI and the
# default configure never touch Ceres (docs/design/08 §5).
option(SPARSAM_BUILD_BENCH "Build baseline-oracle bench binaries (links system Ceres)" OFF)

# Build-wide so every target — including FetchContent'd GoogleTest — is
# instrumented; mixed instrumentation causes ASan false positives.
# -fno-sanitize-recover makes UBSan abort (its default is report-and-continue
# with exit code 0, which would leave CI green on real UB).
if(SPARSAM_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# One place to change warning policy for every in-repo target.
add_library(sparsam_warnings INTERFACE)
target_compile_options(sparsam_warnings INTERFACE -Wall -Wextra -Wpedantic)

# Dense fixed-size types only — the sparse modules are forbidden in core and
# CI greps for them (the dependency policy, scripts/check_forbidden_includes.sh).
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

add_library(sparsam STATIC
  src/sparsam/version.cpp)

target_link_libraries(sparsam PUBLIC Eigen3::Eigen)

target_include_directories(sparsam PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

# Single source of truth for the version string: the project() call above.
target_compile_definitions(sparsam PRIVATE SPARSAM_VERSION="${PROJECT_VERSION}")

target_link_libraries(sparsam PRIVATE sparsam_warnings)

if(SPARSAM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SPARSAM_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# Always built (docs/design/05): the bench harness has no external deps, and
# the committed benchmark regeneration commands must work on every configure.
add_subdirectory(bench)
