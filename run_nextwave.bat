@echo off
rem set KMP_DUPLICATE_LIB_OK=TRUE
cd /d "%~dp0"
rem Settings for THIS computer: config\<computer name>\ (config.json, XML, influence matrix,
rem DM files; ui_state.json is local only). To use another folder: run_nextwave.bat <folder>
rem New machine: copy config\example to config\%COMPUTERNAME% and edit it.
rem Files the program writes go to output\ (logs in output\logs).
set "NW_CONFIG=%~1"
if "%NW_CONFIG%"=="" set "NW_CONFIG=%~dp0config\%COMPUTERNAME%"
if not exist "%NW_CONFIG%\config.json" (
  echo No config for this computer: "%NW_CONFIG%\config.json" not found.
  echo Copy config\example to config\%COMPUTERNAME% and edit it, or give a folder: run_nextwave.bat ^<folder^>
  pause
  exit /b 1
)
echo Config: %NW_CONFIG%
start /b build\debug\engine.exe "%NW_CONFIG%"
.venv\Scripts\python.exe nextwave_ui.py "%NW_CONFIG%"
