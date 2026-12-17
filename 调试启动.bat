@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\python.exe
    pause
    exit /b 1
)
echo 正在以调试模式启动语音输入工具（按 Ctrl+C 或右键托盘退出）...
".venv\Scripts\python.exe" "main.py" --debug
pause
