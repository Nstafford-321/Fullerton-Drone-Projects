# VIRTUAL RACE IN THE CLASSROOM (real Tello EDU)

Nicholas Stafford, developed with Claude Code.

The gates exist only on screen. The drone races them on its own, and the students watch it live: orange gates over
the video, plus a top-down map of the room's walls, the gates, the pads and the drone's path.

## Why it works now (11-04 fix)

- **The gates no longer jump.** Before, the racer "corrected" its position against gates from the previous layout,
  and every virtual gate moved 6 m. Now a virtual course is a fixed map that nothing can shift.
- **The gates are never inside a wall.** The course is fitted inside the room you set, and a room guard slows the
  drone before any wall and slides it along. It never stops dead.
- **No drift.** The 4 mission pads from the Tello EDU box lie on the floor under 4 gates. Each pass over a pad resets
  the drone's position.
  - Simulator, 3 laps: 77 cm drift at worst without a single wall crossing. Without pads it drifted 2.6 m and went
    through a wall.

## Small room (bedroom, office, a classroom corner)

Any room from **3 x 3 m** up gets a course. In a small room:

- the gates are smaller (60 cm openings);
- the wall margins shrink, down to 35 cm;
- the 4 gates sit in a diamond, as far apart as the room allows (1.7 m in a 4 x 4 m room, 1.0 m in 3 x 3 m);
- the racer is capped to a slow speed level (the log says which, for example "speed level 2 max");
- depth readings at the wall's distance are ignored (the room guard handles the walls), but a chair or a person in
  front of a wall is still flown round.

**The ROOM size must not be bigger than the real room.** The default is 4 x 4 m: press ROOM until it shows your
size or the next one down.

## Setup (once per room, about 5 minutes)

1. **Measure the room** with a tape: the length you will fly down, and the width.
2. In the app, open **VIRTUAL RACE**. Press **ROOM** until it shows the nearest size **at or below** your room.
   - Presets: 6x5, 7.5x6, 9x7, 11x8, 14x10 m.
3. **Take-off spot:** 1.2 m in front of the back wall, centred across the room, facing down the room. Mark it with
   tape. The race always starts here: it is the course's (0, 0).
4. **Mission pads:** the log line `[AR] mission pads on the floor` and the map (green squares m1-m4) say where to lay
   them, for example "m1: 5.2 m ahead, 1.3 m left". Measure from the take-off mark.
   - Use the pads' **m1-m4 sides** (the number is printed on the pad).
   - The rocket on each pad points down the room.
   - Lay the pads flat on a plain, well-lit floor.
5. Clear the room: chairs, bags and people stay outside the walls drawn on the map.

## Running a race

1. Put the Tello on the take-off mark, facing down the room. Battery at least 50%.
2. Pick **oval**, **big oval** or **random** with LAYOUT.
   - oval: 4 gates, each one over a pad.
   - big oval: the biggest loop the room allows, 4-8 gates.
   - random: the pads in a new random order, with extra gates between pads that are far apart.
3. Press **VIRTUAL RACE** or AUTO RACE. Countdown, take-off, then it races and lands at the end.
4. **Students watch:**
   - the FLIGHT HUB video (gates with numbers and distances; the next gate is outlined yellow);
   - the map (walls, pads, gates done/next, the path);
   - the lap timer.
5. **Always:** SPACE = motor kill, L = land, H = hover. Moving the sticks takes control at once.

## Physical test plan (please run this and send me the log folder)

1. **Pads check (hover, no race):** take off, fly manually over pad m1 at about 1 m height.
   - The log should show `[pads] mission pad m1 (known spot) - position fixed`.
2. **Oval, 1 lap, slow:** LAPS = 1, speed 3, oval. Watch that each gate is drawn right over its pad and stays there
   while the drone flies.
3. **Oval, 3 laps:** the gates should not walk away from the pads, lap after lap.
4. **Big oval, 2 laps**, then **random**.
5. If anything looks wrong, press H (hover), then land. The log folder (DATA\Flights\<date> real) has everything I
   need.

## Notes

- **Video latency:** the Tello's video arrives late, about 0.17 s in published measurements, more if the laptop's
  decoder falls behind. The app MEASURES the delay in flight, by matching how the picture pans against the yaw
  telemetry, and draws the gates for the pose at the moment the frame was taken. The log says
  `[AR] video latency measured: ... ms` once it has locked on; this needs a few turns.
- **Look:** the gates are 3D frames standing on two posts with a shadow, and the racing line is drawn on the floor.
  The next gate is outlined in yellow, with a glowing opening.
- **Pad detection:** the pad camera sees a pad from 0.3-1.2 m up. Pad gates are flown at 1.0 m on purpose.
- **ROOM: FREE** (`AR_ROOM_CM = None`): the old mode, which builds the course around wherever the drone is. Use it
  only in a big open space.
