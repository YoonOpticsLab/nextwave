@echo off
rem Build alpao_pci_server.exe as a 32-bit (x86) program and copy Alpao's DEV5 DLLs next to it.
rem   build_server_x86.bat <output folder> [folder holding acecs.dll and acedev5.dll, default alpao_dev5\]
rem CMake runs this after building plugin_alpao_pci, with the engine's output folder.
rem PCI-Dask.dll is deliberately NOT copied: the system copy in SysWOW64 matches the installed driver.
setlocal
set "HERE=%~dp0"
set "OUT=%~1"
set "DLLDIR=%~2"
if "%OUT%"=="" set "OUT=%HERE%..\build\Debug"
if "%DLLDIR%"=="" set "DLLDIR=%HERE%alpao_dev5"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo ERROR: vswhere.exe not found. Is Visual Studio installed?
    exit /b 1
)
set "VSDIR="
for /f "usebackq delims=" %%i in (`call "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo ERROR: No Visual Studio with C++ build tools found.
    exit /b 1
)

rem Inside an x64 MSBuild build: start from a clean environment for the x86 compiler.
set "VSCMD_SKIP_SENDTELEMETRY=1"
set "INCLUDE="
set "LIB="
set "LIBPATH="
call "%VSDIR%\VC\Auxiliary\Build\vcvarsall.bat" x86 >nul 2>&1
if errorlevel 1 (
    echo ERROR: vcvarsall.bat x86 failed.
    exit /b 1
)

if not exist "%OUT%" mkdir "%OUT%"
set "OBJDIR=%TEMP%\alpao_pci_server_obj"
if not exist "%OBJDIR%" mkdir "%OBJDIR%"

cl /nologo /W3 /EHsc /MT /O2 /DWIN32 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /std:c++17 /I"%HERE%.." ^
   "%HERE%alpao_pci_server.cpp" /Fo"%OBJDIR%\\" /Fe"%OUT%\alpao_pci_server.exe" /link /SUBSYSTEM:CONSOLE
if errorlevel 1 (
    echo ERROR: alpao_pci_server.exe build failed.
    exit /b 1
)

for %%f in (acecs.dll acedev5.dll) do (
    if exist "%DLLDIR%\%%f" (
        copy /y "%DLLDIR%\%%f" "%OUT%\" >nul
    ) else (
        echo WARNING: %DLLDIR%\%%f not found. Copy Alpao's 32-bit %%f next to alpao_pci_server.exe.
    )
)
echo alpao_pci_server.exe built in %OUT%
exit /b 0
