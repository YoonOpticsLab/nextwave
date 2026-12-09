@echo off
cd /d "%~dp0"
rem Influence-matrix calibration. Run while NextWave is running with live spots and the loop OPEN.
rem Config folder as run_nextwave.bat: config\<computer name>, or run_calibration.bat <folder>
set "NW_CONFIG=%~1"
if "%NW_CONFIG%"=="" set "NW_CONFIG=%~dp0config\%COMPUTERNAME%"
set "NW_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%NW_PYTHON%" set "NW_PYTHON=python"
"%NW_PYTHON%" calibration.py "%NW_CONFIG%"
if errorlevel 1 pause
