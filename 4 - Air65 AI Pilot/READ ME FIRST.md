# Air65 AI Pilot

Author: Nicholas Stafford, built with Claude Code

Your own version of what Droneforge's Nimbus does: **the laptop becomes the pilot of your BetaFPV Air65.**
It sees through the drone's analog FPV video and flies it by moving the sticks through your Radiomaster TX12,
using parts you already have (LAFVIN Arduino kit, analog goggles) plus a 3.5 mm cable and a cheap video capture
dongle. Nothing extra goes on the drone, and you keep the radio in your hands.

## Click and go, in order

| Double-click | What it does | Needs |
|---|---|---|
| **1 - Watch the AI fly (simulator)** | Webots: the AI flies a simulated Air65 through 6 gates in a 12 x 8 m room (explores, maps, races, lands) | Webots R2025a, nothing else |
| **2 - Set up the Arduino** | opens the sketch to upload to the UNO, with instructions | Arduino IDE (once) |
| **3 - Check the video** | your FPV picture on the laptop, with the AI's gate detection drawn on | goggles AV-out + capture dongle, or a USB receiver |
| **4 - Calibrate the camera** | measures the Air65's fisheye lens once (printable checkerboard included) | step 3 working |
| **5 - Test the sticks (PROPS OFF)** | laptop → Arduino → TX12 → drone; watch Betaflight's Receiver tab | Arduino wired, TX12 set up |
| **6 - Fly the real Air65 (AI pilot)** | the real thing: SPACE take off, ESC land, Q stop | all of the above |
| Change saved camera or Arduino port | forgets the saved devices so it asks again | |

Wiring, radio settings and safety are in **HOW TO CONNECT EVERYTHING.md**.
Developer notes and status are in **NOTES.md**.

## What it can do, compared with Nimbus

| Capability | Nimbus ($345 bundle) | Air65 AI Pilot (this folder) |
|---|---|---|
| Laptop runs the AI, drone carries nothing extra | yes | **yes** |
| Video from the drone into the AI | yes (their ground module) | **yes**: goggles AV-out + ~$15 dongle |
| Commands to the drone | yes (their module) | **yes**: Arduino UNO → TX12 trainer jack |
| Telemetry back from the drone | yes | not yet. The AI estimates tilt and motion from its own commands plus the camera (works in the sim). Could be added later. |
| Your own Python code flies it | yes (their SDK) | **yes**: `pilot/air65_pilot.py`, same code in the sim and on the real drone |
| Simulator to test before flying | not advertised | **yes**: Webots world with Betaflight angle mode, battery sag, video delay/noise, stick delay |
| Gate racing: finds an unknown course, maps it, races faster each lap | not a listed demo | **yes in the sim**, still being tuned (see NOTES.md); real flights not tested yet |
| Position hold | yes | building block is there (holds relative to a gate it sees); not a separate mode yet |
| Object / person tracking, follow, orbit | yes | **not yet**. Same video-in / sticks-out pipeline, next modes to add |
| Swarm | yes | not planned yet (needs one Arduino + radio per drone) |

## Honest status (2026-10-29)

- **Simulator:** the AI has explored the room, found all 6 gates, flown them and landed. On some test runs it
  then races clean laps (13–15 s, vs 22 s exploring). It isn't consistent yet across different random runs
  (wrong gate picked near the table gate, frame clips at race speed). Still being tuned.
- **Real hardware:** every script is written and syntax-checked. The video, calibration, stick and fly scripts
  haven't been run with your actual gear yet. Do steps 3 → 5 with the props off first.
- Folder is self-contained. The AI Grand Prix Practice project (7-inch race sim) is separate and unchanged.
