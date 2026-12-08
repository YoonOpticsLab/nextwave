rem set KMP_DUPLICATE_LIB_OK=TRUE
cd /d "%~dp0"
rem This system's settings (config.json, ui_state.json, XML, influence matrix, DM files).
rem Files the program writes go to output\ (logs in output\logs).
set "NW_CONFIG=%~dp0config"
start /b build\debug\engine.exe "%NW_CONFIG%"
.venv\Scripts\python.exe nextwave_ui.py "%NW_CONFIG%"
