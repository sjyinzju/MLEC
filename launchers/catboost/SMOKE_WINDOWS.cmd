@echo off
setlocal
set "taskRoot=%~dp0"
if not exist "%taskRoot%launchers\bootstrap_catboost.ps1" set "taskRoot=%~dp0..\..\"
powershell -NoProfile -ExecutionPolicy Bypass -File "%taskRoot%launchers\bootstrap_catboost.ps1" -Action SMOKE %*
exit /b %ERRORLEVEL%
