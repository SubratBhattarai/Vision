@echo off
cd /d "%~dp0"
title VISION (console / debug mode)
if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment is missing. Run setup.bat first.
    pause
    exit /b 1
)
echo Running VISION with live logs. Close this window or press Ctrl+C to stop.
".venv\Scripts\python.exe" main.py %*
pause
