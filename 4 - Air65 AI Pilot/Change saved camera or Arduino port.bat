@echo off
rem Forgets the saved camera number, Arduino port and course settings; you'll be asked again.
rem Author: Nicholas Stafford (built with Claude Code)
cd /d "%~dp0"
if exist air65_settings.json (
    del air65_settings.json
    echo Saved settings cleared. The next script will ask for the camera, port and course again.
) else (
    echo Nothing saved yet.
)
pause
