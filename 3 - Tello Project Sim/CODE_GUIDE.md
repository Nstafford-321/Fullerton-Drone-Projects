# HORUS SKYWORKS — code guide

**Author: Nicholas Stafford** · developed with Claude Code (Anthropic's AI coding assistant)
© 2026 Nicholas Stafford. All rights reserved — you may read and run it; copying or changing the code needs
Nicholas Stafford's written permission ([LICENSE.txt](LICENSE.txt)).

A map for reading the code: what to open first, how one tick of flight works, and where each feature lives.
It is about 24,500 lines of Python in total. The six files in "Start here" are enough to understand the design.

The program does one thing: **fully autonomous racing with a DJI Tello EDU**. It races real gates (computer vision:
find each gate, centre on it, commit through it) and virtual gates drawn into the live video of the real room. It
ends a finished race with a short victory show.

## Try it first (no drone needed)

```
START HORUS SKYWORKS.bat              (or: python tello_master.py --sim)
```

MAIN MENU → **SIMULATOR**. Press **RACE GO** to watch the autonomous racer fly a gate course; **SPACE** = kill motors,
**L** = land. Every button also works with the mouse.

## Start here — reading order

| # | File | Why read it |
|---|---|---|
| 1 | `tello_core/drone.py` | One interface for the real Tello and the simulator (`connect`, `get_frame`, `get_state`, `set_rc`). Everything above it never knows which one it is flying. |
| 2 | `tello_core/runtime.py` → `FlightCore.tick()` | The heart: one control tick (many times a second) — sensors in, a "brain" decides, safety checks, stick commands out. The live app and the headless tests run the same code. |
| 3 | `tello_core/controllers.py` | The brains (pure logic, no I/O): `GateBrain` (the autonomous racer), `ManualBrain`, `ReturnHome`. Each has `update(ctx) -> BrainOutput`. |
| 4 | `tello_core/detection.py` | Vision: `GateFinder` (gates of any colour), `gate_pose` (gate position + facing by PnP), the YOLO gate-corner model. |
| 5 | `tello_core/safety.py` | Automatic safety checks applied every tick on top of the pilot's keys. |
| 6 | `tello_core/sim.py` → `SimWorld.step()` | The simulator: Tello physics with real stick lag, collisions, gate passes, and a rendered camera image the **real** vision runs on. |

`tello_core/config.py` holds every tunable number, with a comment on each.

## One tick of flight

```
 drone.py / sim.py          detection.py             runtime.FlightCore.tick()          drone.py
 ┌──────────────┐  frame   ┌───────────────┐  gates  ┌──────────────────────────┐  rc   ┌──────────┐
 │ camera image │ ───────► │ GateFinder    │ ──────► │ odometry (where am I?)   │ ────► │ set_rc() │
 │ state packet │ ───┐     │ depth (walls) │ obst.   │ brain.update(ctx)        │       │ 20 Hz    │
 └──────────────┘    │     └───────────────┘         │ safety.SafetyMonitor     │       └──────────┘
                     └──── height, speed, battery ──►│ flight_modes (stick feel)│
                                                     └──────────────────────────┘
```

The drone module sends the newest stick command 20 times a second on its own thread; if the main loop ever freezes,
the command goes stale and zeros are sent, so the Tello hovers. **KILL** (SPACE) cuts the motors immediately and
bypasses everything else.

## The autonomous racer in brief (`GateBrain`)

1. **See** — `GateFinder` looks for square framed openings in every colour, plus edge and contrast passes for
   white/grey/black gates; the 4 corners are refined to sub-pixel accuracy.
2. **Locate** — `GatePose` turns the corners into a 3D gate position and facing (OpenCV PnP), so the drone can fly
   along the gate's centre line instead of just toward its middle.
3. **Plan** — on lap 1 it learns the course (gate map); later laps use the map, fly faster, and correct position
   drift each time a mapped gate is seen again (like SLAM loop closure).
4. **Fly** — keeps the next gate in view, speeds up when aligned, commits for the last metre, and already turns
   toward the next gate while passing through. The Tello reacts ~0.5 s after a stick command; the racer leads its
   commands by that measured lag (`tello_core/learning.py` keeps learning it flight by flight).

Ideas credited in [README.md](README.md) → "How it works": Swift (UZH, *Nature* 2023), AlphaPilot, A2RL 2026,
the AI Grand Prix, MonoRace. State-estimation ideas (planned, `PLAN_440.md`) come from Nicholas Stafford's own
Webots AI Grand Prix practice project.

## Where each feature lives

| Feature | Files |
|---|---|
| App start, main menu, the one window | `HORUS SKYWORKS.pyw`, `tello_master.py`, `tello_core/launcher.py`, `hud.py`, `ui.py`, `style.py`, `icons.py` |
| Real drone link, Wi-Fi, reconnect | `drone.py`, `relink.py`, `swarm_wifi.py` (Wi-Fi helpers) |
| Position without GPS | `odometry.py` (dead reckoning), `estimator.py` (Kalman filter, shadow mode), mission pads (`runtime._pad_anchor`), `fiducials.py` (printed markers) |
| Real-gate racing | `controllers.py` (`GateBrain`), `detection.py`, `edgeview.py`, `racedirector.py` (3-2-1-GO, results), `courselib.py` (simulator courses) |
| Virtual race in the room | `arcourse.py` (room fit, mission pads, 3D gates drawn into the video), `latency.py` (measured video delay) - guide: `VIRTUAL_RACE.md` |
| Obstacles (walls, people) | `depth.py` (Depth Anything V2), `mapping.py` (occupancy grid), `runtime._avoid` (go round), `runtime._room_guard` |
| Victory show | `choreo.py`, `celebrate.py` (confetti / fireworks) |
| Controls: keyboard, PS4 | `inputs.py`, `controls.py`, `flight_modes.py` (`gestures.py`: hand gestures, off by default) |
| Simulator and its 3D view | `sim.py`, `gl_render.py` (GPU display only) |
| Learning between flights, logs | `learning.py` (stick lag, gate size, lessons), `digest.py`, `flight_report.py`, `recorder.py`, `readout.py`, `paths.py` |
| Safety | `safety.py`, `preflight.py`, KILL in `drone.py` |

## Testing

```
python -m pytest tests -q          unit + simulator tests (about 3 minutes)
python tools/race_lab.py           every race course with real-Tello stick lag; pass / contact report
python run_simulations.py -n 3     every mission, headless
```

## Folder layout

```
HORUS SKYWORKS.pyw, tello_master.py   start the app
tello_core/                            the library (everything above)
tools/                                 training, benchmarks, race lab, flight replay
tests/                                 automated tests
assets/, trackers/, models/           logo, tracker settings, the gate model
DATA/                                  flights, race results, learning (made while running; not in the code package)
```
