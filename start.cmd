@echo off
chcp 65001 >nul
title RailMind Launcher

REM 进入项目根目录
cd /d "%~dp0"

REM 执行启动脚本
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"

pause