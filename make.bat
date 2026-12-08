@echo off
rem Build nextwave. Run from the source folder:  make.bat [Debug|Release]   (default: Debug)
rem Output: build\Debug\ or build\Release\ holds engine.exe, every plugin DLL and the vcpkg DLLs.
setlocal
cd /d "%~dp0"

set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=Debug"

rem Use Visual Studio's bundled vcpkg if VCPKG_ROOT isn't set
if not defined VCPKG_ROOT set "VCPKG_ROOT=C:\Program Files\Microsoft Visual Studio\18\Community\VC\vcpkg"

rem First run only: configure. This also installs everything listed in vcpkg.json.
rem Later changes to CMakeLists.txt or vcpkg.json are picked up by the build step automatically.
if not exist build\CMakeCache.txt (
  cmake --preset x64-windows || exit /b 1
)

cmake --build build --config %CONFIG% || exit /b 1
