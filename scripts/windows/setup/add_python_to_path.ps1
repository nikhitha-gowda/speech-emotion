# Add Python 3.12 to PATH Script
# Run this in Cursor terminal: .\add_python_to_path.ps1

Write-Host "=== Finding Python 3.12 Installation ===" -ForegroundColor Cyan

# Common installation paths
$possiblePaths = @(
    "$env:LOCALAPPDATA\Programs\Python\Python312",
    "$env:LOCALAPPDATA\Programs\Python\Python312-32",
    "C:\Program Files\Python312",
    "C:\Python312"
)

$pythonPath = $null

# Search for Python 3.12
foreach ($path in $possiblePaths) {
    $pythonExe = Join-Path $path "python.exe"
    if (Test-Path $pythonExe) {
        $version = & $pythonExe --version 2>&1
        if ($version -match "3\.12") {
            $pythonPath = $path
            Write-Host "Found Python 3.12 at: $pythonPath" -ForegroundColor Green
            Write-Host "Version: $version" -ForegroundColor Green
            break
        }
    }
}

if (-not $pythonPath) {
    Write-Host "`nPython 3.12 not found in common locations." -ForegroundColor Red
    Write-Host "Please find it manually and add to PATH using ADD_PYTHON_TO_PATH.md" -ForegroundColor Yellow
    Write-Host "`nOr reinstall Python 3.12 with 'Add to PATH' checked." -ForegroundColor Yellow
    exit 1
}

$scriptsPath = Join-Path $pythonPath "Scripts"

# Check if already in PATH
$currentPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($currentPath -like "*$pythonPath*") {
    Write-Host "`nPython 3.12 is already in PATH!" -ForegroundColor Green
    Write-Host "Close and reopen Cursor, then run: py -3.12 --version" -ForegroundColor Yellow
    exit 0
}

# Add to PATH
Write-Host "`nAdding Python 3.12 to PATH..." -ForegroundColor Cyan

try {
    $newPath = $currentPath + ";$pythonPath;$scriptsPath"
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    
    # Also add to current session
    $env:Path += ";$pythonPath;$scriptsPath"
    
    Write-Host "`nSuccessfully added to PATH!" -ForegroundColor Green
    Write-Host "`nIMPORTANT: Close Cursor completely and reopen it for changes to take effect." -ForegroundColor Yellow
    Write-Host "`nAfter reopening, verify with:" -ForegroundColor Cyan
    Write-Host "  py -3.12 --version" -ForegroundColor White
    Write-Host "  python --version" -ForegroundColor White
} catch {
    Write-Host "`nFailed to add to PATH. Error: $_" -ForegroundColor Red
    Write-Host "`nPlease add manually using ADD_PYTHON_TO_PATH.md" -ForegroundColor Yellow
}
