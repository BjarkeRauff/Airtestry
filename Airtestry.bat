@echo off
setlocal
cd /d "%~dp0"

if /I "%~1"=="--console" (
    shift
    if exist "%~dp0.venv\Scripts\python.exe" (
        "%~dp0.venv\Scripts\python.exe" "%~dp0main.py" %*
    ) else (
        python "%~dp0main.py" %*
    )
    if errorlevel 1 pause
    exit /b %errorlevel%
)

if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py" %*
    exit /b 0
)

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0main.py" %*
    if errorlevel 1 pause
    exit /b %errorlevel%
)

echo [Airtestry] Could not find .venv\Scripts\pythonw.exe.
echo Please create the virtual environment first (see README.md).
pause
exit /b 1
