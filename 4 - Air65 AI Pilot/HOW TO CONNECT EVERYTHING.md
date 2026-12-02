# How to connect everything

Author: Nicholas Stafford, built with Claude Code

```
 SEES:    Air65 camera ──5.8 GHz──► analog goggles ──AV-out──► USB capture dongle ──► LAPTOP
          (or without goggles:  USB 5.8 GHz receiver ────────────────────────────►  LAPTOP)

 STEERS:  LAPTOP ──USB──► Arduino UNO ──3.5 mm mono cable──► TX12 trainer jack ──ELRS──► Air65

 YOU:     hold the TX12.  ARM switch = kill.  AI switch (SD) = hand the sticks to the laptop / take them back.
```

## What you need

| Part | Status |
|---|---|
| BetaFPV Air65 (analog, ELRS) | have |
| Radiomaster TX12 MKII ELRS | have |
| Analog FPV goggles | have. Check for an **AV / AV OUT** jack |
| LAFVIN Super Learning Kit: Arduino UNO, USB cable, 1 kΩ resistors, jumper wires, breadboard, multimeter | have |
| **Mono** 3.5 mm plug/cable with bare ends (to wire into) | buy. RadioMaster says mono; a stereo one can short the wrong contact |
| **USB video capture dongle** ("USB 2.0 AV / composite / RCA capture", EasyCAP-style) + an AV cable that fits your goggles' AV jack | buy, if the goggles have AV-out (~$10–20) |
| *or* a **USB 5.8 GHz receiver** that works as a webcam (UVC) | buy, if the goggles have no AV-out (~$25–40) |

Tell Claude your goggles model so it can check which AV cable they take. Each brand wires its AV jack differently.

## Step 1: Arduino (double-click "2 - Set up the Arduino")

1. Install the Arduino IDE (arduino.cc → Software).
2. Plug in the UNO. In the IDE: Tools → Board → **Arduino Uno**; Tools → Port → the new COM port; click **Upload**.
3. Serial Monitor at 115200 should say `trainer_ppm ready`. Close the monitor.

## Step 2: Wire the Arduino to the 3.5 mm plug (radio unplugged)

```
 Arduino pin 9 ──[ 1 kΩ ]──┬────────── plug TIP     (PPM signal)
                           │
                     [ 1 kΩ ]+[ 1 kΩ ]   (two in a row = 2 kΩ)
                           │
 Arduino GND ──────────────┴────────── plug SLEEVE  (ground)
```
- **Nothing** connects to the Arduino's 5V pin.
- The resistors bring the 5 V signal down to about 3.3 V, which is safe for the radio.
- On a mono plug, the tip is the very end and the sleeve is the long part. Check with the multimeter (beep mode) which wire is which.
- Breadboard is fine for testing; solder it once it works.

## Step 3: TX12 settings (EdgeTX)

On your Air65 model:
1. **MDL** → Setup page → **Trainer** → Mode **Master/Jack**.
2. **SYS** → Trainer page: set **Ail, Ele, Thr, Rud** to mode **:=** with sources **CH1, CH2, CH3, CH4**.
3. **MDL** → Special Functions → **SF1**: **SD↓** → **Trainer** → **Sticks**. SD is now your **AI switch**.
   Your arm switch stays separate and stays yours.
4. Plug the 3.5 mm plug into the trainer jack on the back of the TX12.

## Step 4: Video

**With your goggles:** goggles AV-out → AV cable → capture dongle → laptop USB. Goggles on the Air65's channel.
**With a receiver:** plug it into the laptop, set it to the Air65's channel.
Then double-click **"3 - Check the video"**. The first time, pick which camera number is the FPV feed.

## Step 5: Calibrate the camera (once)

Double-click **"4 - Calibrate the camera"**. It opens a checkerboard. Print it at **100% / actual size** and tape it
to cardboard. Move it slowly in front of the drone's camera (near, far, tilted, every corner) until it says 20/20.

## Step 6: Stick test (PROPS OFF)

Drone on USB with a battery in, Betaflight → **Receiver** tab. Double-click **"5 - Test the sticks"**, pick the
Arduino's COM port the first time, flip SD on. Roll, pitch and yaw sweep and throttle stays at the bottom.
**Roll above 1500 must show as roll right.** If any axis is backwards, tell Claude.
Nothing moving? Check SYS → Trainer on the TX12; if those bars don't move either, change `PPM_HIGH` to `false`
in the sketch and upload again.

## Step 7: Betaflight setup (done together with Claude in the tuning session, after a `diff all` backup)

- **Angle mode** on a switch, angle limit 45°.
- Rates linear (no expo), yaw about 300°/s at full stick.
- **Failsafe: Drop.**
- Arm on a switch (yours).

## Step 8: Fly (double-click "6 - Fly the real Air65")

1. **First time: props off**, full dry run, watching Betaflight's Motors tab react.
2. Drone on the floor facing **gate 1, about 2.5 m away**. Soft floor, open space.
3. **Arm** on your radio (throttle low) → flip the **AI switch** on → press **SPACE** on the laptop.
4. **ESC** = land now. **Q** = cut throttle. AI switch off = you fly. Disarm = motors off.

## Gates to build

Matte **orange** or **blue** foam/poster board, square **50 cm opening**, frame **10 cm** wide all around
(70 cm outer). Opening bottom about 15 cm off the floor on two thin **black** legs. No other colors on the frame.

## Safety

- Props off for every bench step. Fly the AI over a soft floor with room around it.
- Before flipping the AI switch on: throttle low. Flipping it off is your instant take-back.
- The laptop can't arm. **Disarm always wins.**
