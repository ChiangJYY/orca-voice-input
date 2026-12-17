@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\pythonw.exe
    pause
    exit /b 1
)
if exist "%~dp0launch_detached.ps1" (
    powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0launch_detached.ps1" -VerifySeconds 0 %*
    if not errorlevel 1 exit /b 0
)
start "" ".venv\Scripts\pythonw.exe" "main.py"
