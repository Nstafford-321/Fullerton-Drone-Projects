@echo off
rem Air65 AI Pilot - watch the AI fly the Air65 in the Webots simulator.
rem Author: Nicholas Stafford (built with Claude Code)
setlocal
title Air65 AI Pilot - simulator
cd /d "%~dp0"
set "WORLD=%~dp0worlds\air65_practice.wbt"

set "WEBOTS="
if defined WEBOTS_HOME if exist "%WEBOTS_HOME%\msys64\mingw64\bin\webotsw.exe" set "WEBOTS=%WEBOTS_HOME%\msys64\mingw64\bin\webotsw.exe"
if not defined WEBOTS if exist "%ProgramFiles%\Webots\msys64\mingw64\bin\webotsw.exe" set "WEBOTS=%ProgramFiles%\Webots\msys64\mingw64\bin\webotsw.exe"
if not defined WEBOTS if exist "%LOCALAPPDATA%\Programs\Webots\msys64\mingw64\bin\webotsw.exe" set "WEBOTS=%LOCALAPPDATA%\Programs\Webots\msys64\mingw64\bin\webotsw.exe"
if not defined WEBOTS (
    echo Webots was not found. Install Webots R2025a from https://cyberbotics.com and try again.
    pause
    exit /b 1
)
call "%~dp0hardware\check_python.bat" || (pause & exit /b 1)

echo Starting the Air65 simulator in Webots...
echo  - 3 second countdown, then the AI switch flips and the laptop has the sticks
echo  - the "what the AI pilot sees" window opens top-right
echo  - lap 1 explores the room to find the gates, then it races and lands
start "" "%WEBOTS%" --mode=realtime "%WORLD%"
exit /b 0
