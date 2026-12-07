@echo off
rem Native app without console window.
rem If nothing opens, run in terminal: python app_qt.py
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" app_qt.py
