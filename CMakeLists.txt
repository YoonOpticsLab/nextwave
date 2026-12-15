# CMake simple example

# Almost all CMake files should start with this
# You should always specify a range with the newest
# and oldest tested versions of CMake. This will ensure
# you pick up the best policies.
cmake_minimum_required(VERSION 3.1...3.27)

# Not sure if/why this is needed. E.g., might be easier to deploy with this included:
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# This is your project statement. You should always list languages;
# Listing the version is nice here since it sets lots of useful variables
project(
  nextwave_engine
  VERSION 1.0
  LANGUAGES CXX)

# Put engine.exe and every plugin DLL in one folder, so LoadLibrary("plugin_x.dll") finds the
# plugins next to the exe. Visual Studio adds the configuration: build/Debug or build/Release.
# Single-config generators (Ninja, Makefiles on Linux) use build/ itself.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# Third-party libraries come from vcpkg (manifest mode, see vcpkg.json and CMakePresets.json).
find_package(boost_asio CONFIG REQUIRED)
find_package(boost_interprocess CONFIG REQUIRED)
find_package(boost_chrono CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)

# Sources use #include <json.hpp> (the single-header layout), so also expose vcpkg's nlohmann/ folder.
get_target_property(NEXTWAVE_JSON_INCLUDES nlohmann_json::nlohmann_json INTERFACE_INCLUDE_DIRECTORIES)
list(TRANSFORM NEXTWAVE_JSON_INCLUDES APPEND "/nlohmann")

# Link a target against the third-party libraries used by nextwave.
function(nextwave_use_deps target)
  # Plain signature (no PRIVATE): the existing target_link_libraries calls use it, and CMake forbids mixing.
  target_link_libraries(${target} Boost::asio Boost::interprocess Boost::chrono
                        nlohmann_json::nlohmann_json spdlog::spdlog_header_only)
  target_include_directories(${target} PRIVATE ${NEXTWAVE_JSON_INCLUDES})
  if(WIN32)
    target_compile_definitions(${target} PRIVATE _WIN32_WINNT=0x0A00 NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
endfunction()

# https://stackoverflow.com/questions/29657195/how-to-test-if-cmake-found-a-library-with-find-library
if (UNIX) # For Dan
  SET(GCC_OPT "")
  SET(CMAKE_CXX_FLAGS  ${CMAKE_CXX_FLAGS} ${GCC_OPT} )
  SET(CMAKE_EXE_LINKER_FLAGS  ${CMAKE_EXE_LINKER_FLAG} ${GCC_OPT} )
else() # For Windows, need AF here
	set(ArrayFire_DIR "C:/Program Files/ArrayFire/v3/cmake")
	find_package(ArrayFire REQUIRED)

	include_directories(${ArrayFire_INCLUDE_DIRS})

	# - WIN32_LEAN_AND_MEAN & VC_EXTRALEAN reduces the number of
	#   windows headers being included.
	# - NOMINMAX is required for ArrayFire code that uses
	#   functions af::min & af::max. Having a namespace doesn't help also.
	add_definitions(-DWIN32_LEAN_AND_MEAN -DVC_EXTRALEAN -DNOMINMAX -DAF_TRACE -DAF_PRINT_ERRORS)
	#  unset(CMAKE_RUNTIME_OUTPUT_DIRECTORY)

endif()

# If you set any CMAKE_ variables, that can go here.
# (But usually don't do this, except maybe for C++ standard)

# Download this to include directory:
# https://github.com/nlohmann/json/blob/develop/single_include/nlohmann/json.hpp

include_directories(include)

add_library(plugin_test1 SHARED plugin_test1.cpp nextwave_plugin.hpp)
add_library(plugin_test2 SHARED plugin_test2.cpp nextwave_plugin.hpp)

if (UNIX) 
else()
    add_subdirectory(plugin_alpao)
    add_subdirectory(plugin_alpao_pci)
    add_subdirectory(plugin_flir)
    add_subdirectory(plugin_goldeye)
endif()

# add_subdirectory(plugin_ximea)
# add_subdirectory(plugin_fileplayer)
add_subdirectory(plugin_rawplayer)
#add_subdirectory(plugin_centroiding)

if (WIN32)
    include_directories(.)
	add_executable(engine engine.cpp plugin_centroiding/plugin_centroiding.cpp)
	#add_executable(engine engine.cpp plugin_centroiding/plugin_centroiding.cpp)
	#target_link_libraries(engine ${ArrayFire_Unified_LIBRARIES} )
	target_link_libraries(engine ArrayFire::af)
	#target_link_libraries(engine plugin_centroiding.lib) # TODO: need .lib?
else()
	add_executable(engine engine.cpp)
	target_link_libraries(engine plugin_rawplayer)
	target_link_libraries(engine plugin_centroiding)
endif()

# Every target that pulls in nextwave_plugin.cpp / socket.cpp / engine.cpp uses these libraries.
foreach(boost_target engine plugin_alpao plugin_alpao_pci plugin_flir plugin_goldeye plugin_rawplayer plugin_ximea plugin_fileplayer plugin_centroiding)
  if(TARGET ${boost_target})
    nextwave_use_deps(${boost_target})
  endif()
endforeach()
