@echo off
rem Opens the Arduino sketch that turns the laptop's commands into the radio's trainer signal.
rem Author: Nicholas Stafford (built with Claude Code)
title Air65 AI Pilot - Arduino
cd /d "%~dp0"
echo.
echo  ARDUINO UNO SETUP (do this once)
echo  --------------------------------
echo  1. Install the Arduino IDE from https://www.arduino.cc/en/software if you don't have it.
echo  2. Plug the Arduino UNO into the laptop with its USB cable.
echo  3. In the Arduino IDE that opens now:  Tools ^> Board ^> Arduino Uno,
echo     Tools ^> Port ^> the COM port that appeared,  then click Upload (the arrow).
echo  4. Tools ^> Serial Monitor at 115200 should say "trainer_ppm ready". Close it after.
echo  5. Wiring and radio setup: see "HOW TO CONNECT EVERYTHING.md".
echo.
start "" "%~dp0hardware\trainer_ppm\trainer_ppm.ino"
if errorlevel 1 echo Could not open the sketch - is the Arduino IDE installed?
pause
