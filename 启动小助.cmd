@echo off
cd /d "%~dp0"
title Xiaozhu Launcher
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_xiaozhu.ps1"
if errorlevel 1 pause
