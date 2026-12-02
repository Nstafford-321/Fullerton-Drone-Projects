@echo off
rem Measures the Air65 camera's fisheye lens once so the AI can judge distances.
rem Author: Nicholas Stafford (built with Claude Code)
title Air65 AI Pilot - camera calibration
cd /d "%~dp0hardware"
call check_python.bat || (pause & exit /b 1)
python calibrate_camera.py
pause
