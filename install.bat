@echo off
setlocal
REM Speech Emotion Detection - Installation Script
REM Double-click this file or run: install.bat

cd /d "%~dp0"
set "ROOT_DIR=%CD%"
set "VENV_DIR=%ROOT_DIR%\venv"
set "REQUIREMENTS_FILE=%ROOT_DIR%\requirements.txt"
set "PYTHON_CMD="
set "BUNDLED_INSTALLER=%ROOT_DIR%\tools\python\python-3.12.7-installer.exe"
set "LOCAL_PYTHON_DIR=%ROOT_DIR%\tools\python-runtime"
set "LOCAL_PYTHON_EXE=%LOCAL_PYTHON_DIR%\python.exe"

echo === Speech Emotion Detection - Installer ===

if defined VIRTUAL_ENV set "ACTIVE_VENV=%VIRTUAL_ENV%"
if defined ACTIVE_VENV if /I "%ACTIVE_VENV%"=="%VENV_DIR%" (
    echo.
    echo Project virtual environment is currently active.
    echo Recreating it with system Python so the install can complete safely.
)

echo.
py -3 --version >nul 2>nul
if %errorlevel% equ 0 (
    set "PYTHON_CMD=py -3"
)

if not defined PYTHON_CMD if exist "%LOCAL_PYTHON_EXE%" (
    set "PYTHON_CMD="%LOCAL_PYTHON_EXE%""
)

if not defined PYTHON_CMD if exist "%BUNDLED_INSTALLER%" (
    echo Python 3 launcher is not usable. Installing local Python runtime...
    "%BUNDLED_INSTALLER%" /quiet InstallAllUsers=0 PrependPath=0 Include_test=0 Include_launcher=0 Include_pip=1 Include_dev=0 Include_tcltk=0 Include_doc=0 Include_tools=0 Shortcuts=0 SimpleInstall=1 TargetDir="%LOCAL_PYTHON_DIR%"
    if exist "%LOCAL_PYTHON_EXE%" (
        set "PYTHON_CMD="%LOCAL_PYTHON_EXE%""
    )
)

if not defined PYTHON_CMD (
    echo Python 3 could not be resolved automatically.
    echo Install Python 3 or use the bundled installer in tools\python, then run this script again.
    pause
    exit /b 1
)

if exist "%VENV_DIR%" (
    echo Existing virtual environment found. Clearing it first...
)

echo Creating virtual environment...
%PYTHON_CMD% -m venv --clear "%VENV_DIR%"
if %errorlevel% neq 0 (
    echo Failed to create venv
    pause
    exit /b 1
)

echo.
echo Installing packages...
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo Failed to upgrade pip
    pause
    exit /b 1
)

"%VENV_DIR%\Scripts\python.exe" -m pip install -r "%REQUIREMENTS_FILE%"
if %errorlevel% neq 0 (
    echo Installation had errors.
    pause
    exit /b 1
)

nvidia-smi >nul 2>nul
if %errorlevel% equ 0 (
    echo.
    echo NVIDIA GPU detected. Attempting CUDA-enabled PyTorch install...
    "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu124 torch
    if %errorlevel% neq 0 (
        echo CUDA-enabled PyTorch install failed. Keeping the current torch package.
    )
)

echo.
echo === Installation Complete! ===
echo.
echo Next steps:
echo   1. If your prompt still shows an old ^(venv^), run: deactivate
echo   2. Train: venv\Scripts\python.exe train.py
echo   3. Run app: venv\Scripts\python.exe app.py
pause
