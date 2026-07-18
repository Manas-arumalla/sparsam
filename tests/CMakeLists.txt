include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE)

# Keep gtest out of the install set; skip gmock (unused) to halve its build.
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(sparsam_tests
  test_sanity.cpp
  test_lie_anchors.cpp
  test_lie_so2.cpp
  test_lie_se2.cpp
  test_lie_so3.cpp
  test_lie_se3.cpp
  test_dense_cholesky.cpp
  test_values.cpp
  test_factors_se2.cpp
  test_factors_se3.cpp
  test_solvers.cpp
  test_symbolic.cpp
  test_ordering.cpp
  test_block_cholesky.cpp
  test_sparse_backend.cpp
  test_io.cpp
  test_io_3d.cpp
  test_chordal.cpp
  test_robust_kernels.cpp
  test_robust_factors.cpp
  test_gnc.cpp
  test_ba_factors.cpp
  test_bal_io.cpp
  test_schur_backend.cpp)

target_link_libraries(sparsam_tests PRIVATE sparsam sparsam_warnings gtest_main)
# Shared test headers (numeric_diff.hpp, lie_test_utils.hpp) must resolve from
# future test subdirectories too, not just via same-directory quoted lookup.
target_include_directories(sparsam_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The test asserts the runtime version string against this same definition,
# guarding the CMake→code plumbing.
target_compile_definitions(sparsam_tests PRIVATE SPARSAM_VERSION="${PROJECT_VERSION}")

include(GoogleTest)
# Discovery runs the binary at build time; default 5s timeout can flake on
# loaded runners under ASan as the binary grows.
gtest_discover_tests(sparsam_tests DISCOVERY_TIMEOUT 30)
