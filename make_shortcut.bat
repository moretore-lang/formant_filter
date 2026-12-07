@echo off
rem Creates the "Analyzer" desktop shortcut with icon.ico
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make_shortcut.ps1"
pause
