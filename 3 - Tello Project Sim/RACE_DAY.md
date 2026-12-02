# RACE DAY - live timed trial, unknown course (real Tello)

## 0. MOST IMPORTANT: close the gates' corners with colour
If the PVC corner joints (elbows) are bare WHITE where the pool noodles stop, **wrap each corner in bright coloured
tape** (electrical / duct tape, roughly the noodle's colour). The vision finds a gate as a closed coloured frame round
a hole: bare corners break the frame. The finder can bridge small corner gaps (it now sees such gates 1.5-6 m), but up
close / at an angle it loses them now and then - in the simulator closed noodle-size frames raced 40/42, bare-corner
ones far worse. Taped corners = closed frame = reliable.

## 1. The gates must match what the vision expects
- Set for YOUR gates: **2 ft PVC + pool noodles = 55 cm opening, 68 cm outer frame** (config SMALL_GATE_CM). The
  distance the racer flies by comes from this size: measure one gate's inside opening - if it isn't ~55 cm, change
  SMALL_GATE_CM in tello_core/config.py (or start with `--gate-size 52 --gate-outer 66`). Bright noodle colours are
  ideal; a white gate in front of a white wall is hard.
- Other size? Start from a terminal with it, e.g. 100 cm opening / 130 cm frame:
  `.venv\Scripts\python.exe tello_master.py --gate-size 100 --gate-outer 130`
  (AI-GP 1.5 m gates: `--gate-profile aigp`).
- Ladder (stacked gates): same gate size for every level, gates directly on top of each other. The racer spots a gate
  right below its target and enters the TOP one first. How it then flies the gate BELOW depends on the rule - tell it:
  - **helix (default)**: circle round the outside of the stack and go through the lower gate the SAME way.
  - `--ladder zigzag`: U-turn and come back through the lower gate the opposite way.
  Simulator, unknown course, noodle-size gates: 2-high helix 6/6.
- Different colours per gate are fine (the finder looks for any colour). Squares that are NOT gates - a TV, picture,
  window, poster on a wall - are thrown out when the depth shows nothing behind their "opening".
- Starting with options = a terminal in the project folder, e.g.:
  `.venv\Scripts\python.exe tello_master.py --ladder helix` (add `--gate-size 75 --gate-outer 95` for other gates)

## 2. Before the trial (5 minutes, it saves the run)
0. Laptop close to the course (within ~5 m of the drone) with as few other 2.4 GHz devices as you can: on 10-22 the
   Tello acted on the sticks 0.6-0.9 s late. The racer now allows for that, but less lag = tighter lines.
   Take off from the FLOOR, ~1.5-2 m in front of gate 1 and facing it (not from a table or box).
1. Battery >= 50 % (flips / speed need it), props straight, Tello not hot (take off soon after power-on).
2. Good, even light; no bright window straight behind a gate.
3. START SCREEN -> REAL DRONE. **PREFLIGHT** checklist on the FLIGHT HUB.
4. **Vision check**: TAKEOFF, MANUAL mode, hover ~3 m in front of gate 1, turn **EDGES** on (VIEW chip). The gate
   must be outlined in green with a distance close to your tape measure. Red boxes = shapes it turned down (fine).
   If the gate isn't found: more light / closer / check the gate size above.
5. LAND. (Take-off calibration: after every take-off it holds still ~1.5 s, "CALIBRATING" - don't touch the sticks.)

## 2b. Practice run on the course's gates (do this before any timed run)
HORUS SKYWORKS -> RACE (real gates) -> **PRACTICE (2 GATES)** on the right (or `tello_master.py --practice 2` -> RACE
GO). Before the countdown it checks the drone (NO GO with the reason if the battery is under 30 %, it's too hot, the
link or the camera picture is missing). It flies 2 gates, lands, and the result card shows the verdict: **lag** (stick delay measured this flight - about 0.5 s is normal for a Tello),
**through the gates** (speed it really reached), **line** (how far off-centre it committed) and **gates ~N cm**
(the gates' size as it measured them by flying). **Unknown gates (a professor's course)**: if a practice flight
measures them clearly different from 55 cm, the NEXT start flies with the measured size - so do the practice run,
then restart the app for the timed run. Detection is AUTO (any colour / thickness) - nothing to set.
Every flight also teaches it: the lag is saved (DATA/Learning/learned.json), mistakes go to DATA/Learning/lessons.jsonl,
gate pictures to DATA/Learning/Gate Pictures/, and the room's 3D map keeps building (GROUND CONTROL map: 3D MAP) - take off from
the same spot facing the same way and it carries on with the same map.

## 3. The run
- RACE GATES mode -> **RACE GO**: 3-2-1, take-off, calibration, it searches, commits through each gate, lands at the
  end, time saved (clock runs from GO). The result card shows contacts / CRASHED or "clean run".
- **Speed: maximum by default** - FAST mode, races start at level 5 (150 cm/s cruise). In the simulator level 5 was
  the MOST reliable (41/42 vs 38/42 at level 4): committing fast beats hovering in front of gates. For a careful
  practice lap: SPEED - before RACE GO (races start at the level you pick), or NORMAL on the start screen (caps at 3).
- **Continuous**: on real gates it keeps going lap after lap until YOU stop it (HOVER or LAND). Stopping after full
  laps saves the run as FINISHED with every lap time and the best lap. Fixed number of laps instead: `--laps 3`.
  It learns the gates on lap 1 and flies the next laps faster.
- **Obstacle avoidance** is automatically OFF in RACE GATES (gate frames are close on purpose - it never brakes at a
  gate); it still protects MANUAL / FOLLOW / LOCK-ON / SHOW. Nothing to change. The depth is still used in the race:
  to reject squares that aren't gates.

## 4. Safety - always
- **SPACE = KILL** (instant, motors off). On screen KILL needs a second tap. **L = land**, **H = hover**.
- Any stick input takes over from the autopilot (race saved as DNF).
- Clear 2 m around every gate and stack; nobody standing in the course.

## 5. If something goes wrong
- It circles / can't find a gate: the gate is out of view (too high / low / far) or not recognised - check with EDGES.
- It bumps a frame: lower the speed one level.
- It keeps retrying the same gate ("RECOVER ... retrying gate N"): check that gate with EDGES - the green outline must
  sit on the noodle frame's INSIDE edge and the distance must match the tape measure.
- "THE TELLO IS DOWN": it touched down without a LAND (bump / battery / heat) - check it, TAKEOFF again.
- **Everything is in the DATA folder** (Desktop: HORUS DATA, or OPEN DATA in GROUND CONTROL -> MORE): each session in
  `Flights/<date time> real|sim/` (report, race diagnosis, charts, telemetry), `Race Results/race_results.csv` (Excel),
  `3D Maps/`, `Room Scans/`, `Learning/`. To share a flight, zip its folder - bring it back for tuning.
- After every real flight a **race diagnosis** is written next to the log (`*_replay.txt` + a chart per race:
  stick lag, false stalls, gate-angle flips, height sensor, crashes). By hand: `.venv\Scripts\python.exe
  tools\replay_flight.py` (newest session) or with a log's .csv path.
