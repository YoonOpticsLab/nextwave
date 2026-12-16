cmake_minimum_required(VERSION 3.1...3.27)

project(plugin_goldeye LANGUAGES CXX)

# Allied Vision Vimba X: its installer sets VIMBA_X_HOME (e.g. <Program Files>\Allied Vision\Vimba X).
# Override with -DVIMBA_X_DIR=<folder> if needed.
set(VIMBA_X_DIR "$ENV{VIMBA_X_HOME}" CACHE PATH "Vimba X install folder (holds api/include and api/lib)")
file(TO_CMAKE_PATH "${VIMBA_X_DIR}" VIMBA_X_DIR_CMAKE)

find_path(VMBC_INCLUDE_DIR VmbC/VmbC.h HINTS "${VIMBA_X_DIR_CMAKE}/api/include")
find_library(VMBC_LIBRARY VmbC HINTS "${VIMBA_X_DIR_CMAKE}/api/lib")

if(NOT VMBC_INCLUDE_DIR OR NOT VMBC_LIBRARY)
  message(WARNING "Vimba X (VmbC) not found: plugin_goldeye is not built. Install Vimba X or set VIMBA_X_DIR.")
  return()
endif()

add_library(plugin_goldeye SHARED plugin_goldeye.cpp ../nextwave_plugin.hpp)
target_include_directories(plugin_goldeye PRIVATE .. ${VMBC_INCLUDE_DIR})
target_link_libraries(plugin_goldeye ${VMBC_LIBRARY} delayimp)
# VmbC.dll is delay-loaded: init() loads it from %VIMBA_X_HOME%\api\bin, so Vimba X needn't be on PATH.
target_link_options(plugin_goldeye PRIVATE "/DELAYLOAD:VmbC.dll")

# Output folder is set once in the top-level CMakeLists.txt.
