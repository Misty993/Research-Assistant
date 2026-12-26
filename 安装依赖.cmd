@echo off
cd /d "%~dp0"
title Xiaozhu Setup
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_xiaozhu.ps1"
pause
