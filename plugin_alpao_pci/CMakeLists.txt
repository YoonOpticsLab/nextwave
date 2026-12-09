cmake_minimum_required(VERSION 3.1...3.27)

project(plugin_alpao_pci)

# Alpao mirror on the DEV5 PCI card (PCI-DASK). The plugin is 64-bit like the engine; it drives
# alpao_pci_server.exe, which must be 32-bit because Alpao's acedev5/acecs DLLs are.

# Alpao's 32-bit acecs.dll and acedev5.dll (from Alpao's dmSoftware), copied next to alpao_pci_server.exe
set(ALPAO_DEV5_DLL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/alpao_dev5")

include_directories(..)
# Boost, spdlog and json come from vcpkg (nextwave_use_deps in the top-level CMakeLists.txt).

add_library(plugin_alpao_pci SHARED plugin_alpao_pci.cpp)

# The 32-bit server can't be a compiled target of this (x64) build, so a script builds it,
# into the same folder as the plugin, whenever its source changes.
file(TO_NATIVE_PATH "${ALPAO_DEV5_DLL_DIR}" ALPAO_DEV5_DLL_DIR_NATIVE)
file(TO_NATIVE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/build_server_x86.bat" ALPAO_PCI_BUILD_BAT)
# Same folder as the plugin DLL. (OUTPUT can't use $<TARGET_FILE_DIR>, so spell it out:
# the top-level output folder, plus Debug/Release with Visual Studio.)
if(CMAKE_CONFIGURATION_TYPES)
  set(ALPAO_PCI_OUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/$<CONFIG>")
else()
  set(ALPAO_PCI_OUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
endif()
add_custom_command(
  OUTPUT "${ALPAO_PCI_OUT_DIR}/alpao_pci_server.exe"
  COMMAND cmd /c "${ALPAO_PCI_BUILD_BAT}" "$<SHELL_PATH:${ALPAO_PCI_OUT_DIR}>" "${ALPAO_DEV5_DLL_DIR_NATIVE}"
  DEPENDS alpao_pci_server.cpp alpao_pci_shm.h build_server_x86.bat ../memory_layout.h ../layout_boxes.h
          alpao_dev5/acecs.dll alpao_dev5/acedev5.dll
  COMMENT "Building alpao_pci_server.exe (x86)"
  VERBATIM)
add_custom_target(alpao_pci_server ALL DEPENDS "${ALPAO_PCI_OUT_DIR}/alpao_pci_server.exe")
add_dependencies(alpao_pci_server plugin_alpao_pci)

# Output folder is set once in the top-level CMakeLists.txt.
