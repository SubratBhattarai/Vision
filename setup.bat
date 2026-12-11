@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title VISION setup
echo ============================================================
echo   VISION setup
echo   - builds a fresh .venv with Python 3.12 or 3.11 (64-bit)
echo   - installs an exact, pre-verified set of prebuilt packages
echo   - no compiler / Visual Studio needed
echo ============================================================
echo.

rem ---------------------------------------------------------------- find Python 3.12 / 3.11
set "PY="
py -3.12 -c "import sys; sys.exit(0 if sys.maxsize > 2**32 else 1)" >nul 2>nul && set "PY=py -3.12"
if not defined PY py -3.11 -c "import sys; sys.exit(0 if sys.maxsize > 2**32 else 1)" >nul 2>nul && set "PY=py -3.11"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) and sys.maxsize > 2**32 else 1)" >nul 2>nul && set "PY=python"
if not defined PY (
    echo [X] VISION needs 64-bit Python 3.12 or 3.11 - not found.
    echo     Install Python 3.12 64-bit from https://www.python.org/downloads/windows/
    echo     and tick "Add python.exe to PATH". Other versions are not supported
    echo     because several packages publish no Windows builds for them.
    goto :fail
)
echo Using: %PY%
%PY% -c "import sys; print('Python', sys.version)"

rem ---------------------------------------------------------------- fresh virtual environment
echo.
echo [1/5] Creating a fresh virtual environment (.venv) ...
if exist ".venv" (
    rmdir /s /q ".venv"
    if exist ".venv" (
        echo [X] Could not delete the old .venv. Close VISION / any terminal using it
        echo     ^(run kill.bat^), then run setup.bat again.
        goto :fail
    )
)
%PY% -m venv .venv || goto :fail
set "VPY=%~dp0.venv\Scripts\python.exe"

echo.
echo [2/5] Upgrading pip ...
"%VPY%" -m pip install --upgrade --disable-pip-version-check pip || goto :fail

rem ---------------------------------------------------------------- core (must succeed)
echo.
echo [3/5] Installing core packages (exact versions, prebuilt wheels only) ...
"%VPY%" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt || goto :fail

rem ---------------------------------------------------------------- optional (never fatal)
echo.
echo [4/5] Installing optional extras (audio control, liveness check) ...
"%VPY%" -m pip install --disable-pip-version-check --only-binary=:all: pycaw==20260927 comtypes==1.5.0 psutil==7.2.2 || echo [!] pycaw not installed - panic mute will use the mute key and media pause skips the audio check.
"%VPY%" -m pip install --disable-pip-version-check --only-binary=:all: mediapipe==0.10.21 || echo [!] MediaPipe not installed - the optional blink check will stay disabled.

rem ---------------------------------------------------------------- verify
echo.
echo [5/5] Verifying ...
"%VPY%" -c "import sys, cv2, numpy, onnxruntime, onnx, PySide6, pystray, keyboard, win32gui, PIL; print('Core OK | Python', sys.version.split()[0], '| numpy', numpy.__version__, '| OpenCV', cv2.__version__, '| ONNX Runtime', onnxruntime.__version__, onnxruntime.get_available_providers())" || goto :fail
"%VPY%" -c "import pycaw.pycaw; print('pycaw OK')" 2>nul || echo [!] pycaw unavailable (optional)
"%VPY%" -c "import mediapipe; print('MediaPipe', mediapipe.__version__, 'OK')" 2>nul || echo [!] MediaPipe unavailable (optional)
"%VPY%" -m pip check --disable-pip-version-check || echo [!] pip reported a dependency warning above - VISION will most likely still work.

echo.
echo Downloading face models (one-time, ~15 MB) ...
"%VPY%" -c "from core.face_backend import ensure_model_files; print('Models ready:', *[p.name for p in ensure_model_files()])" || echo [!] Model download failed - check your internet connection. enroll.bat will retry.

echo.
echo ============================================================
echo   Setup complete.  Next step: double-click enroll.bat
echo ============================================================
pause
exit /b 0

:fail
echo.
echo Setup FAILED at the step shown above. See "Troubleshooting" in README.md.
pause
exit /b 1
