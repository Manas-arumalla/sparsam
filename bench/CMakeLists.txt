add_executable(pgo2d_bench pgo2d_bench.cpp)
target_link_libraries(pgo2d_bench PRIVATE sparsam sparsam_warnings)

add_executable(pgo3d_bench pgo3d_bench.cpp)
target_link_libraries(pgo3d_bench PRIVATE sparsam sparsam_warnings)

add_executable(pgo_robust_bench pgo_robust_bench.cpp)
target_link_libraries(pgo_robust_bench PRIVATE sparsam sparsam_warnings)

add_executable(ba_bench ba_bench.cpp)
target_link_libraries(ba_bench PRIVATE sparsam sparsam_warnings)

if(SPARSAM_BUILD_BENCH)
  # The Ceres oracle (docs/design/08 §5): standalone baseline — deliberately
  # NOT linked against sparsam, and without sparsam_warnings (Ceres headers
  # do not compile warning-clean under our -Werror set).
  find_package(Ceres REQUIRED)
  add_executable(ceres_ba_oracle ceres_ba_oracle.cpp)
  target_link_libraries(ceres_ba_oracle PRIVATE Ceres::ceres)
endif()
