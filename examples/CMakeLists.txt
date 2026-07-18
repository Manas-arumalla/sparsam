add_executable(m3_convergence m3_convergence.cpp)
target_link_libraries(m3_convergence PRIVATE sparsam sparsam_warnings)
# Toy-problem generator is shared with the test suite.
# PROJECT_SOURCE_DIR (not CMAKE_SOURCE_DIR): stays correct if sparsam is
# consumed via add_subdirectory. Shared-home decision for toy_problems.hpp is
# parked until bench/ becomes the third consumer.
target_include_directories(m3_convergence PRIVATE ${PROJECT_SOURCE_DIR}/tests)

add_executable(m4_fill_benchmark m4_fill_benchmark.cpp)
target_link_libraries(m4_fill_benchmark PRIVATE sparsam sparsam_warnings)
target_include_directories(m4_fill_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/tests)

add_executable(m6_probe m6_probe.cpp)
target_link_libraries(m6_probe PRIVATE sparsam sparsam_warnings)

add_executable(m6_init_cost m6_init_cost.cpp)
target_link_libraries(m6_init_cost PRIVATE sparsam sparsam_warnings)

add_executable(m6_m3500c_probe m6_m3500c_probe.cpp)
target_link_libraries(m6_m3500c_probe PRIVATE sparsam sparsam_warnings)

add_executable(m8_jacobi_kappa_probe m8_jacobi_kappa_probe.cpp)
target_link_libraries(m8_jacobi_kappa_probe PRIVATE sparsam sparsam_warnings)

add_executable(m8_stage_timing m8_stage_timing.cpp)
target_link_libraries(m8_stage_timing PRIVATE sparsam sparsam_warnings)
