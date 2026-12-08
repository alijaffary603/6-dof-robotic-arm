add_library(rac_core
  src/kinematics.cpp
  src/ik.cpp
  src/rotation.cpp
  src/robot_state.cpp
  src/fault_monitor.cpp
  src/motion_limiter.cpp)
add_library(rac::core ALIAS rac_core)
target_include_directories(rac_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rac_core PUBLIC rac_eigen)
set_target_properties(rac_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
rac_set_warnings(rac_core)

if(RAC_BUILD_PYTHON)
  pybind11_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE rac_core)
  install(TARGETS _core LIBRARY DESTINATION robot_assistant)
endif()

if(RAC_BUILD_TESTS)
  add_executable(rac_tests
    tests/test_kinematics.cpp
    tests/test_ik.cpp
    tests/test_rotation.cpp
    tests/test_robot_state.cpp
    tests/test_fault_monitor.cpp
    tests/test_motion_limiter.cpp
    tests/test_no_alloc.cpp)
  target_link_libraries(rac_tests PRIVATE rac_core GTest::gtest_main)
  rac_set_warnings(rac_tests)
  include(GoogleTest)
  gtest_discover_tests(rac_tests)
endif()

if(RAC_BUILD_BENCHMARKS)
  add_executable(rac_bench bench/bench_kinematics.cpp)
  target_link_libraries(rac_bench PRIVATE rac_core)
  rac_set_warnings(rac_bench)
endif()
