# HORUS SKYWORKS — autonomous racing with a DJI Tello EDU

**Author: Nicholas Stafford** · developed with Claude Code (Anthropic's AI coding assistant)
© 2026 Nicholas Stafford. All rights reserved — you may read and run it; copying or changing the code needs
Nicholas Stafford's written permission. See [LICENSE.txt](LICENSE.txt).

One app, one window, flown from a laptop (the Tello can't run code itself, so everything runs on the laptop):

- **RACE GATES**: fully autonomous racing through **real gates** of any colour (AI Grand Prix / A2RL style). RACE GO
  = 3-2-1, take-off, race, land, time saved. Computer vision finds each gate and measures where it is and which way
  it faces (PnP), then the racer lines up on the centre and commits through it. It learns the course on lap 1 and
  flies it faster after that.
- **VIRTUAL RACE**: racing gates that exist only on screen, in the real classroom. The course is fitted inside the
  room. Tello EDU mission pads on the floor stop the drift, and the gates are drawn into the live video as 3D frames,
  so students watch the drone race its own virtual world. Setup: **[VIRTUAL_RACE.md](VIRTUAL_RACE.md)**.
- **VICTORY LAP**: a finished race ends with a short show by itself (360, flip, 360, land). **SHOW 2 GRAND FINALE**
  is the full show.
- **MANUAL**: keyboard, **PS4** / Xbox controller, touch.
- **SIMULATOR**: the same code flies a simulated Tello with the real one's stick lag. There are 3 courses: AI-GP
  CHICANE, AI-GP PROCEDURAL (a new unknown course every time) and OVAL (your real 60 cm gates).

KILL (SPACE) always works. LAND = L, HOVER = H, and moving the sticks takes over from the autopilot at once. A flight
report (charts, path, events, what went wrong in each race) is built after every landing.

**Controls → [CONTROLS.md](CONTROLS.md)** · **Race day → [RACE_DAY.md](RACE_DAY.md)** · **Reading the code →
[CODE_GUIDE.md](CODE_GUIDE.md)**

## Start

- On this laptop's Desktop: **HORUS SKYWORKS** starts the app. **HORUS DATA** holds flights, race results and what
  it learned.
- **Professor / reviewer copy:** `python tools/make_professor_package.py` builds Desktop\HORUS SKYWORKS - Nicholas
  Stafford. It contains START HORUS SKYWORKS.bat (nothing to install), READ ME FIRST, LICENSE, `CODE\` and `program\`.

```
.venv\Scripts\python.exe tello_master.py          # START SCREEN: real drone / simulator / virtual race
.venv\Scripts\python.exe tello_master.py --sim    # straight into the simulator
```

Before a real flight: `python -m pytest tests -q`, then `preflight_check.py` (GO / NO-GO, never starts the motors).

## How it works (and what it's based on)

**Real gates.** Ideas from Swift (UZH, *Nature* 2023), the AI Grand Prix, A2RL and MonoRace:

- **Gate finder (any colour)**: framed openings in every hue band, plus contrast and edge passes. Corners are refined
  to sub-pixel accuracy, using RANSAC line fits when another gate bites into the opening. It is fused with a
  **YOLO-pose model** that predicts the 4 corners.
  - The model was trained on simulator renders, and on 11-05 it found only 8 % of the real classroom gates. The
    simulator now renders the real open-bottom noodle gates, and `tools/real_gate_labels.py` turns real flights into
    training labels, so the model can be retrained.
- **Gate pose by PnP**: where the gate is and which way it faces. The drone flies along the gate's centre line, not
  just toward its middle.
- **Commit**: it must be lined up before it commits, with a vertical and a lateral check (8 cm) on the real drone.
  Then it flies through blind and keeps correcting.
  - The Tello reacts about 0.4 s after a stick command, and the racer leads by that lag. `learning.py` measures the
    lag flight by flight.
- **Course memory**: lap 1 maps the gates. Later laps fly to an entry point on each gate's axis.
- **Clip recovery**: after a clipped gate it backs off and retries the same gate. Adaptive speed: clean passes speed
  it up, a lost gate slows it down.

**Virtual gates.** `arcourse.py` and `latency.py`:

- The course is a **fixed map** in the take-off frame, fitted inside the room's walls.
- The **mission pads** under the gates re-fix the position every pass.
- The **video delay is measured** live (the picture's pan vs the yaw telemetry). Each gate is drawn for the pose at
  the moment its frame was taken, including the camera's roll, so the gates stay glued to the room.
- A room guard slows the drone before any wall, and it goes round real obstacles.

## What the Tello can and can't do

- **Speed:** in SDK mode it tilts at most about 9°, so it tops out around 1.3-1.4 m/s indoors. Autonomy is
  calibrated to that.
- **No GPS, no depth sensor, no rear camera.** Position is dead reckoning, which drifts about 5 % of the distance
  flown. Mission pads (Tello EDU) and gates correct it.
- Flips need at least 50 % battery and 80 cm of height. A hot Tello refuses to take off, and the app says why.
- Set your real gate size (`--gate-size`, `--gate-profile small` / `aigp`): distance to a gate is only as good as
  that number.

## Simulator

`tello_core/sim.py` models:

- velocity lag and the real Tello's stick lag;
- a body-fixed camera that tilts with pitch;
- wind, odometry drift, coarse height readings and 120 ms video latency;
- collisions and gate passes;
- a rendered camera view that the **real** gate detectors run on.

`tools/race_lab.py` races every course with and without the real stick lag.
