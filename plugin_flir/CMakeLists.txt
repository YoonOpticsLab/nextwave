cmake_minimum_required(VERSION 3.1...3.27)

project(plugin_flir)

list(APPEND SOURCES
  Acquisition.cpp
  VERSION 1.0
  LANGUAGES CXX)

set(SPINNAKER_DIR "C:/Program Files/Teledyne/Spinnaker")

include_directories(${SPINNAKER_DIR}/include)

include_directories(..)
include_directories(../../nextwave_include)

# include_directories(${XIMEA_DIR}/_libs/xiAPI)
include(add_spinnaker.cmake)
#include(add_executable.cmake)

add_library(plugin_flir SHARED Acquisition.cpp)

# Output folder is set once in the top-level CMakeLists.txt.
