# One-time setup: creates .venv, installs dependencies, creates config.toml.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

# Prefer Python 3.12 (best wheel coverage for faster-whisper / ctranslate2); fall back to any 3.11+.
$pyExe = "python"; $pyArgs = @()
foreach ($v in @("3.12", "3.13", "3.11")) {
    & py "-$v" -c "import sys" 2>$null
    if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-$v"); break }
}
Write-Host "Using: $pyExe $pyArgs"

if (-not (Test-Path ".venv")) {
    & $pyExe @pyArgs -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

if (-not (Test-Path "config.toml")) {
    Copy-Item config.example.toml config.toml
    Write-Host "Created config.toml - edit llama_server_path and model_path before starting the server."
}
& .\.venv\Scripts\python.exe scripts\make_icon.py
& powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1
Write-Host "Setup done. Double-click AREIS.lnk to start the app."
