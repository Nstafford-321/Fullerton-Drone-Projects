@echo off
rem AI Grand Prix Practice - double-click to start the race.
rem Author: Nicholas Stafford (built with Claude Code)
rem Copyright (c) 2026 Nicholas Stafford. All rights reserved.
setlocal
title AI Grand Prix Practice
cd /d "%~dp0"
set "WORLD=%~dp0worlds\ai_grand_prix_practice.wbt"

rem --- 1. Find Webots R2025a ---
set "WEBOTS="
if defined WEBOTS_HOME if exist "%WEBOTS_HOME%\msys64\mingw64\bin\webotsw.exe" set "WEBOTS=%WEBOTS_HOME%\msys64\mingw64\bin\webotsw.exe"
if not defined WEBOTS if exist "%ProgramFiles%\Webots\msys64\mingw64\bin\webotsw.exe" set "WEBOTS=%ProgramFiles%\Webots\msys64\mingw64\bin\webotsw.exe"
if not defined WEBOTS if exist "%LOCALAPPDATA%\Programs\Webots\msys64\mingw64\bin\webotsw.exe" set "WEBOTS=%LOCALAPPDATA%\Programs\Webots\msys64\mingw64\bin\webotsw.exe"
if not defined WEBOTS (
    echo Webots was not found. Install Webots R2025a from https://cyberbotics.com
    echo then double-click this file again.
    pause
    exit /b 1
)

rem --- 2. Check Python and the two packages the drone's vision needs ---
where python >nul 2>nul
if errorlevel 1 (
    echo Python 3 was not found. Install it from https://www.python.org
    echo and tick "Add python.exe to PATH" during setup, then double-click this file again.
    pause
    exit /b 1
)
python -c "import numpy, cv2" >nul 2>nul
if errorlevel 1 (
    echo The race needs two Python packages: numpy and opencv-python.
    choice /c YN /m "Install them now"
    if errorlevel 2 exit /b 1
    python -m pip install numpy opencv-python
    python -c "import numpy, cv2" >nul 2>nul
    if errorlevel 1 (
        echo The install did not work. Run this in a terminal, then try again:
        echo     python -m pip install numpy opencv-python
        pause
        exit /b 1
    )
)

python -c "import sys, cv2, numpy; print('Python', sys.version.split()[0], '| OpenCV', cv2.__version__, '| numpy', numpy.__version__)"

rem --- 3. Start the race ---
echo Starting AI Grand Prix Practice in Webots...
echo The drone camera window opens in the top-right corner once the race starts.
start "" "%WEBOTS%" --mode=realtime "%WORLD%"
exit /b 0
