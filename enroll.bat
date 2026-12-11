@echo off
cd /d "%~dp0"
title VISION enrollment
if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment is missing. Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" enroll.py %*
echo.
pause
