cmake_minimum_required(VERSION 3.1...3.27)

project(plugin_rawplayer)

list(APPEND SOURCES
  plugin_rawplayer.cpp
  VERSION 1.0
  LANGUAGES CXX)

include_directories(..)
include_directories(../../nextwave_include)

add_library(plugin_rawplayer SHARED plugin_rawplayer.cpp ../nextwave_plugin.hpp)
# Output folder is set once in the top-level CMakeLists.txt.
