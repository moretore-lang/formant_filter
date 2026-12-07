@echo off
rem Rebuild Explorer icon cache: old icon may be shown for icon.ico
taskkill /im explorer.exe /f >nul 2>&1
del /a /q "%localappdata%\IconCache.db" >nul 2>&1
del /a /q "%localappdata%\Microsoft\Windows\Explorer\iconcache_*.db" >nul 2>&1
timeout /t 2 /nobreak >nul
start explorer.exe
echo Icon cache rebuilt. Check the Analyzer shortcut on the desktop.
pause
