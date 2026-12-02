# Fullerton Drone Hub Builders — Roadmap

**Author:** Nicholas Stafford (built with Claude Code)
**Goal:** a game that teaches people to build FPV drones from parts to a finished quad. The end state: every build you make in the game becomes a drone in **Webots** that flies with a controller matching its **flight stack**. You can watch an autopilot fly it, or fly it yourself.

```
 WORD GAME  ──build.json──►  SIM CONVERTER  ──proto + params──►  WEBOTS WORLD
 (pick parts,                (mass, inertia,                    (whoop track, gates,
  solder, score)              thrust, battery)                   bando, LR field)
                                                                      │
                                       FLIGHT STACK CONTROLLER ◄──────┘
                                       (Betaflight-style / INAV-style / whoop AIO)
                                                │
                              ┌─────────────────┴─────────────────┐
                        WATCH IT FLY                        FLY IT YOURSELF
                     (demo autopilot)                (radio / gamepad / keyboard)
```

---

## Phase 0: Word game + desktop app ✅ DONE (v1.0, 2026-10-29)
- Text game: 8 Hub rooms, typed commands, a $250–$750 budget by drone size.
- Sizes: Tiny Whoop / 3" / 5" / 7". Styles: Race / Freestyle / Long Range.
- Parts: frame, props, motors (KV + cell rating), FC/ESC stack (cells + amps), receiver (ELRS 2.4 / 900 / Crossfire), video (analog vs HDZero / Walksnail / DJI), battery (1S–6S LiPo and Li-ion), extras (GPS, buzzer, TPU, capacitor, action cam).
- Hub Mentor inspection catches real build mistakes: over-voltage, prop and frame mismatch, analog camera with no VTX, ESC amps, low thrust-to-weight (TWR), battery sag.
- Solder bench quiz. Wrong answers become hidden risks that can strike on the maiden flight.
- Maiden flight story plus a scorecard out of 100 for each style.
- **Teaching (v1.1):** room lessons, a lesson for each part as you buy it, instant mismatch warnings with the why and the fix, a why for every bench answer, a glossary (`what is kv`), `next` hints, "how to score higher" tips, and fix-and-fly-again.
- **Sim hook already in place:** every finished build is saved to `Documents\Fullerton Drone Hub Builds\*.json` with a `sim` block (mass, KV, thrust per motor, prop size, cells, mAh, ESC amps, video latency, GPS…).
- Desktop app (`Hub Builders.pyw`) plus a Desktop shortcut.

**Done when:** you can play start to finish from the Desktop shortcut. ✅

---

## Phase 1: Teaching depth + real data
Make the game itself a better teacher before anything flies.
- Move the parts catalog to `parts.json` so new parts can be added without touching code. Use real specs: weights, KV, thrust tables from manufacturer data, and prop pitch.
- More bench steps: wiring order (ESC → FC → receiver → VTX), Betaflight setup (ports, receiver, modes, motor direction, failsafe, rates), and prop direction (props-in vs props-out).
- Garage and career save: Hub Rep, ranks, and a build history.
- Accuracy pass: compare the game's flight time and TWR math against real builds you have data for (the Air65 whoop, the 7" from AI Grand Prix Practice).

**Done when:** a new builder can play 3 builds and explain KV, cell count, TWR, and analog vs digital.

---

## Phase 2: Build → physics converter (`sim/build_to_sim.py`)
Turns a `builds/*.json` file into numbers Webots can use.
- Mass, center of mass, and inertia, using a frame + arms + battery box model sized from prop diameter.
- Motor model: max RPM = KV × cell voltage × load factor. Thrust coefficient `Ct` and torque coefficient `Cq` come from the prop size and thrust tables, with a motor time constant (~18 ms for 5").
- Battery model: voltage sag under load (internal resistance, by chemistry), capacity in Wh, and a cutoff voltage.
- ESC limit: amps per motor. Going over the limit triggers desync or failure, the same as in the game.
- Link and video model: receiver range → failsafe distance, video range → breakup distance, latency in ms.
- **Unit tests:** converted hover throttle and TWR must match the word game's numbers within 10%.
- Lessons from AI Grand Prix Practice to reuse: Webots caps propeller spin-up at the motor's `maxTorque`, the Propeller inflow `t2` sign, and that Webots is Z-up with X forward.

**Done when:** every build in `builds/` converts cleanly and the tests pass.

---

## Phase 3: Webots worlds + a parametric drone PROTO
- `protos/HubQuad.proto`: one PROTO whose fields are the converted numbers (arm length, prop size, mass, inertia, Ct/Cq, motor limits). The visuals change by class: ducted whoop, 3" / 5" / 7" frame, GPS mast, action cam.
- Worlds (reusing `RaceGate.proto` and the concrete floor from AI Grand Prix Practice):
  - `hub_lobby_whoop.wbt`: an indoor whoop track.
  - `gate_course.wbt`: race gates.
  - `bando.wbt`: freestyle (stairwell, pillars, gaps).
  - `long_range_field.wbt`: open terrain plus a home point.
- **"Fly in Simulator" button** at the Test Field. It saves the build, generates the drone, and opens Webots on the world that matches the flight style.

**Done when:** any saved build appears in Webots at the right size and weight and hovers.

---

## Phase 4: Flight stack controllers (`controllers/hub_flight_stack/`)
One controller package with a profile for each real flight-stack family, chosen automatically from the build:

| Build's stack | Controller profile | Modes |
|---|---|---|
| Whoop 1S/2S AIO | Betaflight-style, whoop tune | Angle (default), Acro |
| 3"/5" 20x20 or 30x30 stack, race/freestyle | Betaflight-style | Acro (rates, airmode), Angle, Horizon, Turtle |
| 7" or long range + GPS | INAV/ArduPilot-style | Angle, Alt Hold, Pos Hold, GPS Rescue / RTH, waypoints |

Shared modules:
- `mixer.py`: Betaflight motor order and props-in/out.
- `pid.py`: rate loop, D-term filter, feedforward.
- `rates.py`: Betaflight / Actual rates.
- `modes.py`
- `failsafe.py`: drop, or GPS Rescue on link loss.
- `battery.py`: sag and the low-voltage warning.
- `fpv_link.py`: the camera feed with latency injected (frame buffer = the build's latency in ms). Analog gets static and snow as range grows; digital gets blocky breakup and freezes.

Build mistakes carry over to the sim: under-volted motors feel sluggish, exceeding ESC amps causes a desync on punch-outs, and a Li-ion pack sags when you rip it.

**Done when:** the same 5" build feels different on 4S vs 6S, and different with analog vs digital video.

---

## Phase 5: Watch it fly (demo pilots)
An autopilot "demo pilot" for each style, so beginners can see what their build does:
- **Race:** a racing line through the gates. Reuse the guidance and speed planning from AI Grand Prix Practice.
- **Freestyle:** scripted tricks (power loop, split-S, flip, orbit) that only work when TWR and durability allow.
- **Long range:** a waypoint cruise out and back, with RTH at 50% battery.
- HUD: battery %, voltage, amps, timer, link quality. A sim scorecard compares the result with the word game's prediction.

**Done when:** every style has a demo flight and the sim results line up with the word game's score.

---

## Phase 6: Fly it yourself
- Input: keyboard (beginner), USB gamepad, or a **real radio** (Radiomaster TX12 in USB joystick mode) through the Webots `Joystick` device.
- Arm switch, mode switch (Acro/Angle) on AUX channels, selectable rates, and an FPV window with build-accurate latency.
- Crash detection, reset to the pad, lap timer, and best-lap and flight-time records saved to your garage.

**Done when:** you can fly your own build with your radio in Acro and log a lap.

---

## Phase 7: Classroom + sharing
- Lesson mode: guided builds ("build a 5" freestyle under $500 that scores a B"), with the sim showing why choices matter.
- Instructor export: a CSV of builds, scores, and mistakes.
- Packaging: a PyInstaller `.exe` for the word game and a shareable zip with the Webots worlds and a README.

## Phase 8 (stretch): Real-world bridge
- Export a starter Betaflight CLI dump for the build (motor protocol, rates preset, failsafe).
- A shopping list with real part names and a wiring diagram for the build.

---

### Current files
| File | What it is |
|---|---|
| `fullerton_drone_hub_builders.py` | The game. Also runs in a terminal. |
| `hub_parts.py`, `hub_lessons.py`, `hub_commands.py` | Parts data, teaching text, typed-command reader. |
| `Hub Builders.pyw` | Desktop app window. |
| `test_game.py` | Automated tests. |
| `assets/hub_builders.ico` | App icon. |
| `Documents\Fullerton Drone Hub Builds\` | One JSON per finished build (the Phase 2 input), kept outside this folder. |
| `ROADMAP.md` | This plan. |
