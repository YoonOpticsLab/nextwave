@echo off
rem Build nextwave. Run from the source folder:  make.bat [Debug|Release]   (default: Debug)
rem Output: build\Debug\ or build\Release\ holds engine.exe, every plugin DLL and the vcpkg DLLs.
rem Works with Visual Studio 2026 or 2022 (whichever is newest with the C++ tools).
rem vcpkg: C:\vcpkg if present (see below). One-time setup on a new machine:
rem   git clone https://github.com/microsoft/vcpkg C:\vcpkg  and  C:\vcpkg\bootstrap-vcpkg.bat
setlocal
cd /d "%~dp0"

set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=Debug"

rem --- Find Visual Studio ---
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo ERROR: vswhere.exe not found. Is Visual Studio installed?
  exit /b 1
)
set "VSDIR="
set "VSVER="
for /f "usebackq delims=" %%i in (`call "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
for /f "usebackq delims=." %%i in (`call "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion`) do set "VSVER=%%i"
if not defined VSDIR (
  echo ERROR: No Visual Studio with C++ build tools found.
  exit /b 1
)

rem --- Pick the preset for that Visual Studio (see CMakePresets.json) ---
if "%VSVER%"=="18" (
  set "PRESET=x64-windows"
) else if "%VSVER%"=="17" (
  set "PRESET=x64-windows-vs2022"
) else (
  echo ERROR: Visual Studio version %VSVER% in %VSDIR% is not supported: need 2026 [18] or 2022 [17].
  exit /b 1
)

rem --- vcpkg: C:\vcpkg if it's there (a git clone of microsoft/vcpkg, kept current with git pull).
rem It wins even over VCPKG_ROOT, because VS developer prompts set that to VS's bundled copy, which
rem can be too old to install the packages (its download links go stale).
rem Otherwise VCPKG_ROOT, otherwise the copy bundled with Visual Studio.
if exist "C:\vcpkg\vcpkg.exe" (
  set "VCPKG_ROOT=C:\vcpkg"
) else if not defined VCPKG_ROOT (
  set "VCPKG_ROOT=%VSDIR%\VC\vcpkg"
)
rem --- cmake: on PATH, otherwise the one bundled with Visual Studio ---
where cmake >nul 2>&1 || set "PATH=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%"

rem First run only: configure. This also installs everything listed in vcpkg.json.
rem Later changes to CMakeLists.txt or vcpkg.json are picked up by the build step automatically.
rem (Switching Visual Studio versions: delete the build folder first.)
if not exist build\CMakeCache.txt (
  echo Configuring with preset %PRESET% [%VSDIR%], vcpkg in %VCPKG_ROOT%
  cmake --preset %PRESET% || exit /b 1
)

cmake --build build --config %CONFIG% || exit /b 1
