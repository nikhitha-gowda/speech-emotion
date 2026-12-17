@echo off
setlocal EnableDelayedExpansion
REM Train the model - prefer a CUDA-capable Python when available, then the local venv, then the bundled runtime.
echo Training Speech Emotion Model...

set "PYTHON_CMD="
set "PYTHON_LABEL="
set "PACKAGE_PROBE=import importlib.util; required=('numpy','sklearn','librosa','torch','transformers'); raise SystemExit(0 if all(importlib.util.find_spec(name) is not None for name in required) else 1)"
set "CUDA_PROBE=import importlib.util,sys; spec=importlib.util.find_spec('torch'); raise SystemExit(0 if spec and __import__('torch').cuda.is_available() else 1)"

if not "%~1"=="" (
    set "SER_EPOCHS=%~1"
    echo Epoch override: !SER_EPOCHS!
)

if defined SER_PYTHON if exist "%SER_PYTHON%" (
    set "PYTHON_CMD=%SER_PYTHON%"
    set "PYTHON_LABEL=SER_PYTHON override"
)

if not defined PYTHON_CMD if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    "%CONDA_PREFIX%\python.exe" -c "%CUDA_PROBE%" >nul 2>nul
    if !errorlevel! equ 0 (
        set "PYTHON_CMD=%CONDA_PREFIX%\python.exe"
        set "PYTHON_LABEL=active conda Python with CUDA"
    )
)

if not defined PYTHON_CMD (
    python -c "%CUDA_PROBE%" >nul 2>nul
    if !errorlevel! equ 0 (
        set "PYTHON_CMD=python"
        set "PYTHON_LABEL=active shell Python with CUDA"
    )
)

if not defined PYTHON_CMD if exist "venv\Scripts\python.exe" if exist "venv\pyvenv.cfg" (
    venv\Scripts\python.exe -c "%PACKAGE_PROBE%" >nul 2>nul
    if !errorlevel! equ 0 (
        set "PYTHON_CMD=venv\Scripts\python.exe"
        set "PYTHON_LABEL=local venv"
    )
)

if not defined PYTHON_CMD if exist "tools\python-runtime\python.exe" (
    tools\python-runtime\python.exe -c "%PACKAGE_PROBE%" >nul 2>nul
    if !errorlevel! equ 0 (
        set "PYTHON_CMD=tools\python-runtime\python.exe"
        set "PYTHON_LABEL=bundled local Python runtime"
    ) else (
        echo Bundled Python runtime is missing required packages. Skipping it.
    )
)

if defined PYTHON_CMD (
    echo Using %PYTHON_LABEL%...
    "%PYTHON_CMD%" -c "import torch; print('torch', torch.__version__); print('cuda_build', torch.version.cuda); print('cuda_available', torch.cuda.is_available())"
    set "EXIT_CODE=!errorlevel!"
    if !EXIT_CODE! neq 0 (
        echo.
        echo Runtime validation failed under %PYTHON_LABEL%.
        pause
        exit /b !EXIT_CODE!
    )
    "%PYTHON_CMD%" train.py
    set "EXIT_CODE=!errorlevel!"
    if !EXIT_CODE! neq 0 (
        echo.
        echo Training failed under %PYTHON_LABEL%.
    )
    pause
    exit /b !EXIT_CODE!
)

echo Local venv launcher is not usable. Falling back to system Python plus saved site-packages...
py -3 --version >nul 2>nul
if !errorlevel! neq 0 (
    echo ERROR: Python 3 was not found via the py launcher.
    pause
    exit /b 1
)

py -3 launch_with_system_python.py train.py
set "EXIT_CODE=!errorlevel!"
if !EXIT_CODE! neq 0 (
    echo.
    echo Training failed under the system Python fallback.
)
pause
exit /b !EXIT_CODE!
