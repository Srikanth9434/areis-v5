@echo off
rem Double-click to start AREIS. Starts the local model if needed and stops it when you quit.
rem Extra flags pass through, e.g.:  AREIS.bat --debug   or   AREIS.bat --keep-server
title AREIS
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. Run this once first:
    echo   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m areis.launch %*
if errorlevel 1 pause
