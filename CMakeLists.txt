cmake_minimum_required(VERSION 3.24)
project(robot_assistant_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RAC_BUILD_TESTS "Build the C++ unit tests (GoogleTest)" ON)
option(RAC_BUILD_BENCHMARKS "Build the C++ benchmarks" ON)
option(RAC_BUILD_PYTHON "Build the pybind11 module robot_assistant._core" OFF)
option(RAC_WERROR "Treat compiler warnings as errors" OFF)
set(RAC_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. 'address,undefined' or 'thread'")

# Built through pip (scikit-build-core): only the Python module is needed.
if(SKBUILD)
  set(RAC_BUILD_PYTHON ON)
  set(RAC_BUILD_TESTS OFF)
  set(RAC_BUILD_BENCHMARKS OFF)
endif()

if(RAC_SANITIZE)
  add_compile_options(-fsanitize=${RAC_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${RAC_SANITIZE})
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(Dependencies)
include(Warnings)

if(RAC_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(cpp)
