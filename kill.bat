@echo off
cd /d "%~dp0"
title VISION emergency kill
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py --kill
) else (
    python main.py --kill
)
if errorlevel 2 (
    echo.
    echo Last resort: open Task Manager ^(Ctrl+Shift+Esc^), Details tab,
    echo end the "pythonw.exe" process whose command line contains main.py.
)
pause
