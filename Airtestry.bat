@echo off
setlocal
title Airtestry 3D Art AI Studio
cd /d "%~dp0"

if exist "%~dp0.venv\Scripts\python.exe" (
    echo [Airtestry] Launching with .venv\Scripts\python.exe...
    "%~dp0.venv\Scripts\python.exe" -u "%~dp0main.py" %*
    if errorlevel 1 pause
    exit /b %errorlevel%
)

echo [Airtestry] Could not find .venv\Scripts\python.exe.
echo Please create the virtual environment first (see README.md).
pause
exit /b 1
