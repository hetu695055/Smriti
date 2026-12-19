Set-Location $PSScriptRoot
Write-Host "Starting SMRITI Prototype on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
python -m uvicorn smriti.api.main:app --host 127.0.0.1 --port 8000
