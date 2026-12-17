# Speech Emotion Detection - Installation Script
# Run this script: Right-click -> Run with PowerShell
# Or in PowerShell: .\install.ps1

$projectRoot = $PSScriptRoot
$venvDir = Join-Path $projectRoot "venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$requirements = Join-Path $projectRoot "requirements.txt"
$bundledInstaller = Join-Path $projectRoot "tools\python\python-3.12.7-installer.exe"
$localPythonDir = Join-Path $projectRoot "tools\python-runtime"
$localPython = Join-Path $localPythonDir "python.exe"
$pythonCommand = $null

Write-Host "=== Speech Emotion Detection - Installer ===" -ForegroundColor Cyan

if ($env:VIRTUAL_ENV) {
    $activeVenv = [System.IO.Path]::GetFullPath($env:VIRTUAL_ENV).TrimEnd("\")
    $targetVenv = [System.IO.Path]::GetFullPath($venvDir).TrimEnd("\")
    if ($activeVenv -ieq $targetVenv) {
        Write-Host "`nProject virtual environment is currently active." -ForegroundColor Yellow
        Write-Host "Recreating it with system Python so the install can complete safely." -ForegroundColor Yellow
    }
}

Write-Host "`nChecking Python 3 launcher..." -ForegroundColor Cyan
& py -3 --version *> $null
if ($LASTEXITCODE -eq 0) {
    $pythonCommand = @("py", "-3")
} elseif (Test-Path $localPython) {
    $pythonCommand = @($localPython)
} elseif (Test-Path $bundledInstaller) {
    Write-Host "Python 3 launcher is not usable. Installing local Python runtime..." -ForegroundColor Yellow
    & $bundledInstaller /quiet InstallAllUsers=0 PrependPath=0 Include_test=0 Include_launcher=0 Include_pip=1 Include_dev=0 Include_tcltk=0 Include_doc=0 Include_tools=0 Shortcuts=0 SimpleInstall=1 TargetDir=$localPythonDir
    if (Test-Path $localPython) {
        $pythonCommand = @($localPython)
    }
}

if (-not $pythonCommand) {
    Write-Host "Python 3 could not be resolved automatically." -ForegroundColor Red
    Write-Host "Install Python 3 or use the bundled installer in tools\python, then run this script again." -ForegroundColor Red
    exit 1
}

$pythonArgs = @()
if ($pythonCommand.Count -gt 1) {
    $pythonArgs = $pythonCommand[1..($pythonCommand.Count - 1)]
}

Write-Host "`nCreating virtual environment..." -ForegroundColor Cyan
if (Test-Path $venvDir) {
    Write-Host "Existing virtual environment found. Clearing it first..." -ForegroundColor Yellow
}

& $pythonCommand[0] @pythonArgs -m venv --clear $venvDir
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to create venv" -ForegroundColor Red
    exit 1
}

Write-Host "`nUpgrading pip..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to upgrade pip" -ForegroundColor Red
    exit 1
}

Write-Host "`nInstalling packages (this may take several minutes)..." -ForegroundColor Cyan
& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nInstallation had errors. Check above for details." -ForegroundColor Red
    exit 1
}

& nvidia-smi *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host "`nNVIDIA GPU detected. Attempting CUDA-enabled PyTorch install..." -ForegroundColor Cyan
    & $venvPython -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu124 torch
    if ($LASTEXITCODE -ne 0) {
        Write-Host "CUDA-enabled PyTorch install failed. Keeping the current torch package." -ForegroundColor Yellow
    }
}

Write-Host "`n=== Installation Complete! ===" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "  1. If your prompt still shows an old (venv), run: deactivate"
Write-Host "  2. Train model: venv\Scripts\python.exe train.py"
Write-Host "  3. Run app:     venv\Scripts\python.exe app.py"
