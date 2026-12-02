@echo off
rem Makes sure Python and the packages the Air65 AI pilot needs are installed.
rem Author: Nicholas Stafford (built with Claude Code)
where python >nul 2>nul
if errorlevel 1 (
    echo Python 3 was not found. Install it from https://www.python.org
    echo and tick "Add python.exe to PATH" during setup, then try again.
    exit /b 1
)
python -c "import numpy, cv2, serial" >nul 2>nul
if not errorlevel 1 exit /b 0
echo Installing the packages the AI pilot needs: numpy, opencv-python, pyserial...
python -m pip install numpy opencv-python pyserial
python -c "import numpy, cv2, serial" >nul 2>nul
if errorlevel 1 (
    echo The install did not work. In a terminal run:
    echo     python -m pip install numpy opencv-python pyserial
    exit /b 1
)
exit /b 0
