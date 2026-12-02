@echo off
rem Bench test: laptop -> Arduino -> TX12 trainer jack -> drone. PROPS OFF, drone disarmed.
rem Author: Nicholas Stafford (built with Claude Code)
title Air65 AI Pilot - stick test (PROPS OFF)
cd /d "%~dp0hardware"
call check_python.bat || (pause & exit /b 1)
echo.
echo  PROPS OFF. Leave the drone DISARMED. Throttle stays at minimum the whole test.
echo  Open Betaflight's Receiver tab, then flip your AI switch on the TX12.
echo.
python bench_sticks.py
pause
