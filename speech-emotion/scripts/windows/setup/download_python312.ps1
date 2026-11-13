# Download Python 3.12 Installer Script
# Run this in Cursor terminal: .\download_python312.ps1

Write-Host "Downloading Python 3.12.7 installer..." -ForegroundColor Cyan

$url = "https://www.python.org/ftp/python/3.12.7/python-3.12.7-amd64.exe"
$output = "$PSScriptRoot\python-3.12.7-installer.exe"

try {
    Invoke-WebRequest -Uri $url -OutFile $output -UseBasicParsing
    Write-Host "`nDownload complete!" -ForegroundColor Green
    Write-Host "Installer saved to: $output" -ForegroundColor Green
    Write-Host "`nNext steps:" -ForegroundColor Yellow
    Write-Host "1. Double-click: python-3.12.7-installer.exe"
    Write-Host "2. Check 'Add python.exe to PATH'"
    Write-Host "3. Click 'Install Now'"
    Write-Host "4. Close and reopen Cursor"
    Write-Host "5. Run: py -3.12 --version"
} catch {
    Write-Host "`nDownload failed. Error: $_" -ForegroundColor Red
    Write-Host "`nAlternative: Download manually from:" -ForegroundColor Yellow
    Write-Host "https://www.python.org/downloads/" -ForegroundColor Cyan
}
