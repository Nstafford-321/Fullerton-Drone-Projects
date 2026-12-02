@echo off
rem The AI pilot flies the real Air65: FPV video in, sticks out through the TX12 trainer jack.
rem Author: Nicholas Stafford (built with Claude Code)
title Air65 AI Pilot - FLY
cd /d "%~dp0hardware"
call check_python.bat || (pause & exit /b 1)
echo.
echo  YOU ARE IN CHARGE:
echo    ARM switch on your radio  = yours (disarm = motors off, always)
echo    AI switch (trainer)       = off means YOU fly, instantly
echo    on the laptop:  SPACE take off,  ESC land now,  Q cut throttle and stop
echo.
echo  First time: do a full run with the PROPS OFF and watch Betaflight react.
echo  Drone on the pad facing gate 1 (about 2.5 m away). Soft floor, open space.
echo.
python fly_real.py
pause
