cmake_minimum_required(VERSION 3.1...3.27)

project(plugin_alpao)

list(APPEND SOURCES
  plugin_alpao.cpp
  VERSION 1.0
  LANGUAGES CXX)

include_directories(..)
include_directories(../../nextwave_include)

include_directories("C:/Program Files/Alpao/SDK/Include")
include_directories(C:/Program Files/Alpao/SDK)

#include_directories(sdk/include)

#link_libraries(plugin_alpao ASDK.dll )
#link_directories(c:/nextwave/sdk/lib/x64)
#target_link_libraries(target_name C:/Users/username/libabcd.
#https://discourse.cmake.org/t/windows-libraries-find-modules-and-target-runtime-dlls-re-re-revisited/4286

add_library(plugin_alpao SHARED plugin_alpao.cpp)
link_libraries(ASDK)
target_link_libraries(plugin_alpao "C:/Program Files/Alpao/SDK/lib/x64/asdk.lib")
	
# Output folder is set once in the top-level CMakeLists.txt.
