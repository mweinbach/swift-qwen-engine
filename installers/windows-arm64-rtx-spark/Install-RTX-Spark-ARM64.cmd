@echo off
setlocal
title Qwen4 Blackwell Engine Installer (Windows ARM64 - RTX Spark N1X)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-rtx-spark-arm64.ps1" %*
set EXITCODE=%ERRORLEVEL%
echo.
if %EXITCODE% EQU 0 (
    echo Installation completed successfully.
) else (
    echo Installation exited with code %EXITCODE%.
)
pause
exit /b %EXITCODE%
