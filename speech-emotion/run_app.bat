@echo off
setlocal EnableDelayedExpansion
REM Run the web app - prefer the local venv when it is runnable, then try the bundled runtime.
echo Starting Speech Emotion Detection App...
set "APP_IMPORT_CHECK=import numpy, flask, flask_cors, sklearn, librosa, torch, transformers"
set "EXIT_CODE=1"

if exist "venv\Scripts\python.exe" if exist "venv\pyvenv.cfg" (
    venv\Scripts\python.exe --version >nul 2>nul
    if !errorlevel! equ 0 (
        venv\Scripts\python.exe -c "%APP_IMPORT_CHECK%" >nul 2>nul
        if !errorlevel! equ 0 (
            venv\Scripts\python.exe app.py
            set "EXIT_CODE=!errorlevel!"
            pause
            exit /b !EXIT_CODE!
        )
    )
)

if exist "tools\python-runtime\python.exe" (
    tools\python-runtime\python.exe -c "%APP_IMPORT_CHECK%" >nul 2>nul
    if !errorlevel! equ 0 (
        tools\python-runtime\python.exe app.py
        set "EXIT_CODE=!errorlevel!"
        pause
        exit /b !EXIT_CODE!
    ) else (
        echo Bundled Python runtime is missing required packages. Skipping it.
    )
)

echo Local venv launcher is not usable. Falling back to system Python plus saved site-packages...
py -3 --version >nul 2>nul
if !errorlevel! neq 0 (
    echo ERROR: Python 3 was not found via the py launcher.
    pause
    exit /b 1
)

py -3 launch_with_system_python.py app.py
set "EXIT_CODE=!errorlevel!"
pause
exit /b !EXIT_CODE!
