@echo off
chcp 65001 >nul
title RailMind Launcher

REM 进入项目根目录
cd /d "%~dp0"

REM 调用同目录的PowerShell启动脚本；Bypass仅作用于本次PowerShell进程。
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"

REM 脚本结束后保留终端输出，方便查看启动失败信息。
pause
