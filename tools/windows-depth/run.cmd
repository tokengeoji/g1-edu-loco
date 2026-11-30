@echo off
rem Author: Codex (IIC)
setlocal EnableExtensions DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1" %*
if not errorlevel 1 exit /b 0
if "%~1"=="" pause
exit /b 1
