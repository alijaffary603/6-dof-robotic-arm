add_library(rac_core
  src/kinematics.cpp
  src/ik.cpp
  src/rotation.cpp
  src/robot_state.cpp
  src/fault_monitor.cpp
  src/motion_limiter.cpp
  src/safety_shield.cpp
  src/control_core.cpp)
add_library(rac::core ALIAS rac_core)

# Laptop <-> board protocol and the firmware's logic: also compiled into the ESP32 firmware
# (protocol/ is an Arduino library), so both ends share one implementation.
set(RAC_PROTOCOL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../protocol/src)
add_library(rac_protocol ${RAC_PROTOCOL_DIR}/rac_protocol.cpp ${RAC_PROTOCOL_DIR}/rac_board.cpp)
target_include_directories(rac_protocol PUBLIC ${RAC_PROTOCOL_DIR})
set_target_properties(rac_protocol PROPERTIES POSITION_INDEPENDENT_CODE ON)
rac_set_warnings(rac_protocol)

# The only C++ that does I/O: serial port, board link, and the fake board for dry runs.
find_package(Threads REQUIRED)
add_library(rac_io src/serial_port.cpp src/board_link.cpp src/esp32_hardware.cpp src/runtime.cpp)
if(NOT WIN32)
  # The fake board sits behind a POSIX pseudo-terminal; Windows has no equivalent.
  target_sources(rac_io PRIVATE src/fake_board.cpp)
  target_compile_definitions(rac_io PUBLIC RAC_HAVE_FAKE_BOARD=1)
endif()
target_include_directories(rac_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rac_io PUBLIC rac_core rac_protocol Threads::Threads)
set_target_properties(rac_io PROPERTIES POSITION_INDEPENDENT_CODE ON)
rac_set_warnings(rac_io)
target_include_directories(rac_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rac_core PUBLIC rac_eigen)
set_target_properties(rac_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
rac_set_warnings(rac_core)

if(RAC_BUILD_PYTHON)
  pybind11_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE rac_core rac_io)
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
    tests/test_protocol.cpp
    tests/test_board_logic.cpp
    tests/test_safety_shield.cpp
    tests/test_control_core.cpp)
  if(NOT WIN32)
    target_sources(rac_tests PRIVATE tests/test_board_link.cpp tests/test_runtime.cpp)  # need the FakeBoard
  endif()
  target_link_libraries(rac_tests PRIVATE rac_core rac_io GTest::gtest_main)
  rac_set_warnings(rac_tests)
  include(GoogleTest)
  gtest_discover_tests(rac_tests)

  # The allocation-counting test replaces global operator new/delete, which sanitizers also replace
  # (TSan links its own: duplicate symbols; ASan flags the mix). Counting allocations under a
  # sanitizer would measure the sanitizer anyway, so this one is built only without sanitizers.
  if(NOT RAC_SANITIZE)
    add_executable(rac_alloc_tests tests/test_no_alloc.cpp)
    target_link_libraries(rac_alloc_tests PRIVATE rac_core GTest::gtest_main)
    rac_set_warnings(rac_alloc_tests)
    gtest_discover_tests(rac_alloc_tests)
  endif()
endif()

if(RAC_BUILD_BENCHMARKS)
  add_executable(rac_bench bench/bench_kinematics.cpp)
  target_link_libraries(rac_bench PRIVATE rac_core)
  rac_set_warnings(rac_bench)
endif()
