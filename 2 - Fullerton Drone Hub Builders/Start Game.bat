@echo off
rem Fullerton Drone Hub Builders - starts the desktop app on any Windows PC with Python 3.
rem Author: Nicholas Stafford (built with Claude Code)
cd /d "%~dp0"
where pyw >nul 2>nul && (start "" pyw "Hub Builders.pyw" & exit /b)
where pythonw >nul 2>nul && (start "" pythonw "Hub Builders.pyw" & exit /b)
echo Python 3 is needed to play. Get it free at https://www.python.org/downloads/
echo (check "Add python.exe to PATH" during install), then run this file again.
pause
