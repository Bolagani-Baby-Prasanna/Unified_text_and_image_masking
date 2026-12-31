$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$pythonExe = "C:\Users\HOME\anaconda3\envs\layoutlm\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

Write-Host "Starting LayoutLMv3 Studio (Offline Document Intelligence)..." -ForegroundColor Cyan
Write-Host "Open in browser: http://127.0.0.1:8000" -ForegroundColor Green
& $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
