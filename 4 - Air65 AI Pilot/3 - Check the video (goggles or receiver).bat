@echo off
rem Shows the Air65's FPV picture on the laptop with the AI's gate detection on top.
rem Author: Nicholas Stafford (built with Claude Code)
title Air65 AI Pilot - video check
cd /d "%~dp0hardware"
call check_python.bat || (pause & exit /b 1)
echo Drone powered (props off), goggles/receiver on its channel, capture dongle plugged in.
python video_check.py
pause
