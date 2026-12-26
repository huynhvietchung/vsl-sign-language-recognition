@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe "%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python download_mediapipe_tasks.py
if errorlevel 1 goto fail
echo Mo http://127.0.0.1:8765 sau khi thay Running on.
.venv\Scripts\python server.py
:fail
pause
