rem set KMP_DUPLICATE_LIB_OK=TRUE
cd /d "%~dp0"
start /b build\debug\engine.exe config.json
.venv\Scripts\python.exe nextwave_ui.py
