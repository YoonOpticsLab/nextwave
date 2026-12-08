cmake_minimum_required(VERSION 3.1...3.27)

project(plugin_ximea)

list(APPEND SOURCES
  plugin_ximea.cpp
  VERSION 1.0
  LANGUAGES CXX)

set(XIMEA_DIR "D:/XIMEA")

include_directories(../)
include_directories(../common/include)

# include_directories(${XIMEA_DIR}/_libs/xiAPI)
include(add_xiapi.cmake)
#include(add_executable.cmake)

add_library(plugin_ximea SHARED plugin_ximea.cpp ../nextwave_plugin.hpp)
# Output folder is set once in the top-level CMakeLists.txt.
