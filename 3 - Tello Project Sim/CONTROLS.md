# HORUS SKYWORKS — controls (print this)

**Double-click HORUS SKYWORKS on the Desktop.** MAIN MENU → fly the real Tello, the SIMULATOR or a VIRTUAL RACE.
**Press I (or ?) any time for the CONTROLS menu.** It has two windows, **FLIGHT HUB** and **GROUND CONTROL**, and
every button works by touch or mouse. Keyboard, PS4 controller and touch all work at the same time.

## Safety — always available

| Action | Touch | Keyboard | PS4 / Xbox |
|---|---|---|---|
| **KILL motors** (drone drops!) | KILL (tap **twice**) | **SPACE** (instant) | **L1 + R1** |
| Land | LAND | L | Circle / B |
| Hover / stop the autopilot | HOVER | H | Share / Back |
| Return home + land | RETURN HOME | R | Options / Start |
| Take off | TAKEOFF | T | Cross / A |
| Quit (lands first) | close window | Q / ESC | — |

- Any stick or WASD input overrides the autopilot at once ("MANUAL OVERRIDE"). Release the sticks and it hovers.
- Automatic safety: lands at 12 % battery or less, or at 90 °C or more. Ceiling 3 m. Geofence 15 m (30 m racing).
  It hovers on a video stall or link loss.
- **Before every flight: RUN PREFLIGHT CHECKLIST** (FLIGHT HUB). TAKE OFF unlocks only when everything is GO.

## Modes (tabs · F1–F3 · M / TAB)

| Tab | What it does |
|---|---|
| **MANUAL** | You fly: keyboard / PS4 / Xbox. Flip buttons, ANGLE / HORIZON / ACRO |
| **RACE GATES** | Fully autonomous racing through real gates of any colour. START RACE · PAUSE · SPEED −/+ · STOP |
| **SHOWS** | SHOW 1 **VICTORY** (~20 s, lands) · SHOW 2 **GRAND FINALE** (~97 s, 4 flips, lands) |

## Racing in one button — **RACE GO**

1. **RACE GO (3-2-1)**: countdown, take-off, then the autopilot races. It finds each gate with the camera, centres
   on it and commits through, learns the course on lap 1 and flies faster after that.
2. At the finish it flies the **VICTORY lap** (360, flip if the battery is at least 50 %, 360) and lands.
3. The time is saved (`DATA/Race Results`) and a result card + leaderboard stays on screen.

- **VIRTUAL RACE GO** does the same on the virtual course in the room (below).
- Any stick, HOVER, LAND or KILL stops a race. It is saved as DNF (KILL in the air = CRASHED).
- A clean finish starts the next race on that course one speed level faster. A crash or DNF sets it one level back.
- Real Tello: after take-off it holds still about 1.5 s ("CALIBRATING") to lock home and heading.

## Virtual race in the room — VIRTUAL RACE tile / RACE GATES tab · key **K**

Gates drawn into the live video of the real room, as 3D frames standing on posts with a racing line on the floor.
The full classroom setup is in **[VIRTUAL_RACE.md](VIRTUAL_RACE.md)**.

- **ROOM**: the classroom size the course is fitted into (tape-measure it, pick the nearest size at or below).
- **Take-off spot** = start line: 1.2 m in front of the back wall, centred, facing down the room.
- **Mission pads m1–m4** on the floor where the log / map says (green squares). Each gate pass over a pad re-fixes
  the drone's position, so the course can't drift.
- **Layouts**:
  - **oval**: 4 gates, each over a pad.
  - **big oval**: the biggest loop the room allows, 4-8 gates.
  - **random**: the pads in a new order every time.
- **AUTO RACE** (the racer flies it) or **FLY MANUAL** (you fly it). **RESTART (Y)** flies back to the start line.
  **LAPS −/+**. **STYLE**: squares or hoops.
- Walls: the drone slows before a wall and slides along it. Real obstacles are flown round, never stopped at.

## Simulator courses — GROUND CONTROL → **SIM COURSE**

| Course | What it is |
|---|---|
| aigp chicane | AI Grand Prix: 5 standing 1.5 m gates in an S |
| aigp procedural | a NEW unknown AI Grand Prix course every time |
| oval | your real 60 cm gates |

## Gate settings

- Real gate size matters (distance comes from it): `--gate-profile small` (60 cm opening / 80 cm frame),
  `--gate-profile aigp` (150 / 270), or `--gate-size 70 --gate-outer 95`.
- See [RACE_DAY.md](RACE_DAY.md) for the race-day checklist.

## Speed modes — SPD chips · numpad **+ / −** · PS4 **L2**

| Mode | Autopilot stick limit | Manual rates | Race speed levels |
|---|---|---|---|
| **SLOW** | 35 % | 60 % | 1–2 |
| **NORMAL** | 85 % | 100 % | 1–3 |
| **FAST** (default) | 100 % | 100 % | 1–5 |

Use **SLOW** for the first flight of the day. The real Tello tops out around 1.3-1.4 m/s indoors in SDK mode.

## Keyboard

| Key | Does | Key | Does |
|---|---|---|---|
| **W / S, A / D** | left stick: up / down, yaw left / right | **arrows** | right stick: forward / back, left / right |
| **ENTER** / numpad **0** | GO: start the race | **K / Y** | virtual gates on-off / restart |
| **O** | obstacle avoidance mode | **F** | flip (MANUAL) |
| **F9 / F10** | SHOW 1 VICTORY / SHOW 2 GRAND FINALE | **V**, 1 / 2 / 3 (MANUAL) | flight mode ANGLE / HORIZON / ACRO |
| **I** or **?** | CONTROLS menu | **C** | reset home here |
| **U** | simulator view: drone camera / 3rd person / both | **N** or **/** | REC training data on / off |
| **F8** | simulator: swap battery (landed) | **BACKSPACE** | simulator: reset |

## PS4 (DualShock 4) / PS5 / Xbox / Switch Pro controller

Pair a DS4: hold **SHARE + PS** until the light flashes, then Windows Bluetooth → add device (or plug in USB). It is
found automatically, even if connected after the app started.

| Control | Action |
|---|---|
| Left stick | yaw / throttle (mode 2) |
| Right stick | roll / pitch, **R2 held = full rates** |
| **Cross (✕)** | landed: **TAKEOFF** · flying: **GO** (start the race) |
| Circle | land |
| Square | MANUAL: flip in the right-stick direction |
| Triangle | MANUAL: flight mode ANGLE → HORIZON → ACRO |
| L2 | speed mode SLOW → NORMAL → FAST |
| D-pad | MANUAL: flips · RACE: ↑↓ speed |
| PS / Guide | next mode |
| **L1 + R1** | **KILL** (rumbles) |

## FLIGHT HUB views

| Key / button | What |
|---|---|
| **;** · DETAILS | full telemetry (horizon, speed / altitude, sticks) |
| **'** · EDGES | what the gate vision sees: edges coloured by depth, the racer's gates (target in gold) |
| **,** · MAP | the map: room walls + pads (virtual race), flown path, home, gates (green done, orange next) |
| CLEAN / SHOW ALL | hide every panel / bring them back |

## Mission pads, markers, obstacles

- **Mission pads (Tello EDU)**: detected automatically (downward camera, 0.3–1.2 m up). **P** = precision land on one.
- **Fiducial markers**: `python tools/make_fiducials.py`, print at 100 %, tape on the walls, list them in
  `fiducials.json`. Every time the camera sees one, the position is fixed.
- **Obstacle avoidance** (one-camera depth): GROUND CONTROL → DETECTION → **OBSTACLES** cycles AVOID / BRAKE / WARN /
  OFF.
  - In a virtual race it always goes ROUND real obstacles.
  - It is off for real-gate races (gate frames are close on purpose).

## What it sees — object tracking + learning (MANUAL / RACE GATES)

- The object detector (YOLO + tracker IDs) runs 6 times a second.
  - Every object gets a track number, an estimated place in the room and its best snapshot.
  - After each flight: HORUS DATA → Learning → **Seen** (`seen.jsonl` + snapshots). The log says what it saw.
- **Learning in flight:**
  - Things that stay put (chair, table, bag) go into the obstacle memory, so avoidance remembers them when they
    leave the view.
  - A gate outline on a TV, laptop, book or similar is thrown out at once (not a gate).
- **Learning from the logs:**
  - Every look-alike is saved to Learning → **Not Gates**, as hard negatives for training the gate model.
  - An object class that fooled the gate finder 3+ times in past flights is treated as not-a-gate from the next
    flight on.

## Lock the drone's Wi-Fi (once per drone)

`python wifi_secure.py --lock`, with the laptop on the drone's TELLO-xxxxxx Wi-Fi. This sets WPA2 with a random
password, saved to `_tello_wifi_secret.txt` (never shown, never copied). `--check` tells you whether it is open or
protected. Holding the power button about 5 s resets the Wi-Fi to open.

## After the flight

- Every landing builds a flight report. The **FLIGHT LOG** button opens it: charts, path map, events, and what went
  right or wrong in each race.
- `python flight_logs.py` lists and opens them.
