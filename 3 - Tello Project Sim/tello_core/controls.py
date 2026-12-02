"""CONTROLS menu (every way to fly: keyboard, number pad, PS4, hand gestures, body / two-hand gestures, touch) and
the hover TOOLTIPS shown when the mouse rests on a button.

  page(tab, context)  -> (canvas, buttons) for the CONTROLS window (tabs + CLOSE)
  show_modal()        -> the same page as its own little loop (main menu)
  tip_for(cmd, label) -> one-line description of what a button does
"""

import cv2
import numpy as np

from . import brand, config

TABS = ["QUICK START", "SAFETY", "KEYBOARD", "NUMBER PAD", "PS4 CONTROLLER", "HAND GESTURES", "BODY & TWO HANDS",
        "TOUCH & MOUSE", "THIS MODE"]

SECTIONS = {
    "QUICK START": [
        ("T  /  L", "take off  /  land"),
        ("SPACE", "EMERGENCY KILL (motors stop - the drone drops)"),
        ("W / S  ,  A / D", "climb / descend  ,  turn left / right   (left stick - Mode 2)"),
        ("arrows", "fly forward / back / left / right   (right stick)"),
        ("H", "hover - stops any autonomous flying"),
        ("I  or  ?", "this CONTROLS menu, any time"),
        ("PREFLIGHT", "press RUN PREFLIGHT CHECKLIST before every flight"),
        ("PS4", "Cross = take off / GO  |  Circle = land  |  L1 + R1 = KILL"),
        ("Hands", "OK sign (hold) = take off  |  THUMB DOWN = land  |  OPEN PALM = stop"),
        ("RACE GO", "one button: 3-2-1 countdown, take off, autonomous race, land, time saved (race tab / rail)"),
        ("Simulator", "F8 = SWAP BATTERY  |  BACKSPACE = RESET SIM  |  U = 3rd-person view  |  SIM COURSE = other track"),
        (";  '  ,", "full telemetry (details)  |  EDGES view (what the gate vision sees)  |  hub map"),
    ],
    "SAFETY": [
        ("KILL motors (drone drops!)", "touch KILL twice  |  SPACE  |  PS4 L1 + R1"),
        ("Land", "LAND  |  L  |  PS4 Circle  |  THUMB DOWN (hold)"),
        ("Hover / stop autonomy", "HOVER  |  H  |  PS4 Share  |  OPEN PALM"),
        ("Cancel everything, release lock", "CANCEL  |  numpad .  |  PS4 L3  |  OPEN PALM"),
        ("Return home + land", "RETURN HOME / RTH  |  R  |  PS4 Options"),
        ("Take off", "TAKEOFF  |  T  |  PS4 Cross  |  OK sign (hold ~1.2 s, landed)"),
        ("Quit (lands first)", "close the window  |  Q / ESC"),
        ("Stick override", "any stick / WASD input takes over from autonomy - release = hover"),
        ("Automatic", "lands at <= 12 % battery or >= 90 C, ceiling 3 m, geofence 15 m (30 m racing), hovers on "
                      "video stall / link loss"),
        ("First flight of the day", "start in SPEED SLOW (main menu)"),
        ("Before every flight", "RUN PREFLIGHT CHECKLIST (FLIGHT HUB / GROUND CONTROL) - TAKE OFF unlocks when all GO"),
    ],
    "KEYBOARD": [
        ("W / S  ,  A / D", "throttle up / down  ,  yaw left / right  (left stick, Mode 2)"),
        ("arrow keys", "pitch forward / back, roll left / right (right stick) - held key = full stick"),
        ("T  /  L  /  H", "takeoff  /  land  /  hover"),
        ("R  /  P", "return home  /  land on a mission pad"),
        ("SPACE", "KILL motors (instant)"),
        ("M  /  TAB  /  F1-F4", "next mode  /  next mode  /  pick a mode"),
        ("1 / 2 / 3  (MANUAL)  ,  V", "flight mode ANGLE / HORIZON / ACRO  ,  cycle"),
        ("F", "flip (MANUAL)       B = air-brake (ACRO)"),
        ("Z  /  X", "previous / next target  (= PS4 D-pad left / right)"),
        ("E  /  ENTER", "GO / FOLLOW the locked target  (= PS4 Cross)"),
        ("J", "lock-on action TOUCH -> RAM -> TAG"),
        ("[  /  ]", "follow distance - / + 50 cm"),
        ("F9 / F10", "SHOW 1 VICTORY / SHOW 2 GRAND FINALE   (SHOWS tab: keys 1 / 2)"),
        ("K  /  Y", "virtual race gates on-off  /  restart the race"),
        ("O", "obstacle avoidance AVOID -> BRAKE -> WARN -> OFF"),
        ("U", "simulator view: drone camera / 3rd person / both"),
        ("F8  /  BACKSPACE", "simulator: SWAP BATTERY (landed)  /  RESET SIM (back on the pad, battery 100 %)"),
        ("G", "laptop-camera gestures on / off"),
        (";", "FLIGHT HUB details: full classic telemetry (pitch ladder, speed / altitude boxes) on / off"),
        ("'", "EDGES view: edges + gates accepted (green) / shapes turned down (red, with the reason)"),
        (",", "hub map (pins: green cleared, orange next, grey seen, blue people) on / off"),
        (".", "3D MAP window (the room in 3D - drag to turn, wheel to zoom) open / closed"),
        ("N  or  /", "record training data on / off"),
        ("C", "reset the home point here"),
        ("I  or  ?", "this CONTROLS menu + on-screen help"),
        ("Q / ESC", "quit (lands first)"),
    ],
    "NUMBER PAD": [
        ("7  SEEK", "find people / re-find the locked one"),
        ("8  SEEK NEW", "skip the current person for 90 s"),
        ("9  FOLLOW", "follow the acquired / locked / nearest person"),
        ("4  SWITCH", "next person (lock-on: next object)"),
        ("5  TRACK", "stay put, keep the target centred (turn only)"),
        ("6  ORBIT", "orbit the person (again = reverse)"),
        ("1  TAG", "lock + stop in the tag zone (people, NO contact)"),
        ("2  TOUCH", "lock + gentle bump (people: torso only, <= 25 cm/s)"),
        ("3  RAM", "lock + strike - OBJECTS ONLY (refused on people)"),
        ("0  RACE", "start the gate run"),
        (".  CANCEL", "cancel everything, release the lock"),
        ("ENTER  GO", "follow / lock + go / start the race"),
        ("+  /  -", "speed mode up / down"),
        ("*  /  /", "next mode  /  record data"),
        ("(NumLock ON)", "the top-row digits do the same"),
    ],
    "PS4 CONTROLLER": [
        ("Left stick", "yaw / throttle (mode 2)"),
        ("Right stick", "roll / pitch - R2 held = full rates"),
        ("Cross (X)", "landed: TAKEOFF  -  flying: GO / FOLLOW the selected target, start race / ICONIP"),
        ("Circle", "land"),
        ("Square", "MANUAL: flip toward the right stick  -  other modes: TAG"),
        ("Triangle", "MANUAL: ANGLE -> HORIZON -> ACRO  -  other modes: TOUCH (gentle)"),
        ("R2 + Square", "RAM (objects only - refused on people)"),
        ("L2", "speed mode SLOW -> NORMAL -> FAST"),
        ("D-pad", "MANUAL: flips  -  FOLLOW: up/down distance, left/right person  -  LOCK-ON: targets  -  RACE: speed"),
        ("R3 (click right stick)", "GO"),
        ("L3 (click left stick)", "CANCEL"),
        ("Share  /  Options", "hover  /  return home"),
        ("PS button", "next mode"),
        ("L1 + R1", "KILL motors (rumbles)"),
        ("Pairing", "hold SHARE + PS until the light flashes -> Windows Bluetooth -> add device (or USB)"),
    ],
    "HAND GESTURES": [
        ("Hold steady", "~0.5 s  (THUMB UP / THUMB DOWN / OK ~1.2 s)"),
        ("OK sign", "landed: TAKEOFF  -  seek / follow: FOLLOW"),
        ("POINT", "FOLLOW  -  lock-on: next target"),
        ("PEACE (V)", "ORBIT (again = reverse)  -  lock-on: previous target  -  race: speed +"),
        ("THREE", "TRACK (turn only)  -  lock-on: action TOUCH / RAM / TAG"),
        ("FOUR", "SEEK NEW person"),
        ("ROCK", "orbit the other way  -  lock-on: closest target  -  race: speed -"),
        ("FIST", "HOVER (keep the lock)  -  race: pause / resume"),
        ("OPEN PALM", "STOP / ABORT (release)"),
        ("THUMB UP", "LOCK ON ME  -  already locked: ENGAGE  -  lock-on: LOCK + GO  -  race: START"),
        ("THUMB DOWN", "LAND"),
        ("No hands free?", "keys 4 5 6 7 = POINT PEACE THREE THUMB-UP,  8 9 0 - = FIST PALM THUMB-DOWN ROCK"),
        ("Master switch", "G  (laptop camera)  -  GESTURES button on the ground station"),
    ],
    "BODY & TWO HANDS": [
        ("Both arms up", "STOP (works from far away)"),
        ("BOTH HANDS open (10 fingers)", "FOLLOW ME - from any mode: locks the person showing it and follows"),
        ("One open hand (while followed)", "STOP following (release) - then walk away from the station"),
        ("Who is seen", "people are counted in view + unique people seen (no double counting)"),
        ("Distance", "PS4 D-pad up/down or [ / ] change the follow distance"),
    ],
    "TOUCH & MOUSE": [
        ("Tap / click", "every button works by touch - KILL needs a second tap"),
        ("Hover", "rest the mouse on a button ~1 s for a short description"),
        ("Mode tabs", "top of both windows - MANUAL, TRACK (follow me / lock on), RACE GATES, SHOWS "
                      "(the ICONIP arena is a simulator course)"),
        ("Action bar", "changes with the mode (follow / lock-on / race / show buttons) - v hides it, ACTIONS ^ "
                       "brings it back"),
        ("Right rail", "always: TAKEOFF / LAND / HOVER / RTH / CANCEL / KILL, + RACE GO, DETAILS, EDGES, PREFLIGHT"),
        ("Ground control", "tap a section header (RACE / SIM COURSE / VIRTUAL RACE / DETECTION) to open / close it"),
        ("Prompts", "the drone asks (e.g. FOLLOW / ORBIT / TAG) - tap the answer"),
        ("[ ]", "fullscreen this window (for a second monitor)"),
        ("Phone", "python tello_master.py --web  -> open the address on the phone"),
    ],
}

TIPS = {
    "takeoff": "Take off and hover at about 1 m.",
    "land": "Land where it is now.",
    "hover": "Stop whatever it is doing and hover in place (autonomy pauses).",
    "rth": "Fly back to the take-off point (round mapped obstacles) and land.",
    "padland": "Land precisely on the mission pad underneath.",
    "kill": "EMERGENCY: stop the motors - the drone DROPS. Tap twice.",
    "killall": "EMERGENCY: stop the motors on every drone - they DROP. Tap twice.",
    "do:cancel": "Cancel everything: release the lock, stop the current task, hover.",
    "go": "GO: follow the selected person / fly to the target / start the race.",
    "flip": "Flip (needs >= 50 % battery and >= 80 cm height).",
    "rec": "Record camera + detections as training data (on / off).",
    "ar": "Virtual race gates on / off - drawn into the camera view, real flight or simulator.",
    "ar:restart": "Restart the virtual race from the start line.",
    "ar:here": "Build the virtual course in front of the drone, here.",
    "ar:auto": "Let the autopilot race the virtual gates.",
    "ar:manual": "Fly the virtual gates yourself.",
    "ar:next": "Next virtual course layout.", "ar:prev": "Previous virtual course layout.",
    "ar:laps+": "More laps.", "ar:laps-": "Fewer laps.",
    "ar:style": "Virtual gate style: AIGP squares or hoops.",
    "ar:room": "Room size the virtual course is fitted inside (tape-measure the classroom; cycles the sizes).",
    "ui:data": "Open the DATA folder: Flights (logs, reports, race diagnosis charts), Race Results (Excel .csv), "
               "3D Maps, Learning. Also on the Desktop as HORUS DATA.",
    "ui:humans":"LOCK-ON: look for PEOPLE on / off (the other kind stays on).",
    "ui:objects": "LOCK-ON: look for OBJECTS (balls, bottles, boxes...) on / off.",
    "ui:advanced":"Show / hide the manual picks (object model, gate finder, gate size, boxes, HUD, 3D save / clear).",
    "ui:detauto": "Detection on AUTO: it finds gates (any colour or thickness) and objects by itself - nothing to pick.",
    "ui:cloud": "3D map of the room built as it flies: BIG (fills the map) / CORNER / OFF.",
    "ui:cloudwin": "The 3D map in its own big window: drag to turn it, mouse wheel to zoom, double-click = auto orbit.",
    "ui:cloudcol":"3D map colours: CAMERA (what it saw) or HEIGHT (floor blue -> high red).",
    "ui:cloudsave": "Save the 3D map now as a .ply file (DATA/3D Maps) - it also saves at every landing.",
    "ui:cloudclear": "Start this venue's 3D map from scratch.",
    "dist:+": "Follow distance +50 cm.", "dist:-": "Follow distance -50 cm.",
    "pad:right": "Select the next target.", "pad:left": "Select the previous target.",
    "pad:down": "Select the closest target.",
    "gesture:FIST": "Pause / resume the race.",
    "show:stop": "Stop the show and hover.",
    "ui:fullscreen": "Fullscreen this window (move it to another monitor first).",
    "ui:flightlog": "Open this flight's log / report.",
    "ui:showdet": "Show or hide the detection boxes on the video.",
    "ui:manualgates": "Detect gates while flying MANUAL too.",
    "ui:avoid": "Obstacle avoidance: AVOID (steer round) -> BRAKE (stop) -> WARN -> OFF.",
    "ui:view": "Simulator view: drone camera -> 3rd person chase camera -> both.",
    "ui:controls": "Every control: keyboard, PS4, hand gestures, touch (key I or ?).",
    "ui:gestures_all": "Hand gestures on / off (off: the cameras ignore hands).",
    "ui:gestures": "Laptop camera for hand gestures on / off (a small inset on the map while on). Key G.",
    "ar:random": "A new random virtual course layout.",
    "ui:sec:race": "RACE: RACE GO (3-2-1 countdown, race, land, time saved), the last result and the best times.",
    "ui:sec:virtual": "VIRTUAL GATES: race gates drawn into the camera view - layout, laps, restart, build here.",
    "ui:sec:simcourse": "SIM COURSE: switch the simulator track (< > then LOAD), a new random one, or all courses.",
    "ui:sec:mode": "This mode's key actions - all its controls are on the FLIGHT HUB action bar.",
    "ui:sec:more": "MORE / SETTINGS: flight log, REC, gestures, speed, object + gate detection, display options.",
    "ui:preflight": "Safety readings before take-off (battery, temperature, link, camera, sensors) + the pilot's "
                    "checklist. TAKE OFF unlocks when everything is GO.",
    "sim:battery": "Simulator: put in a fresh battery (100 %). Land first. Key F8.",
    "sim:reset": "Simulator: TRUE RESET - motors off, back on the start pad, battery 100 %. Key BACKSPACE.",
    "race:go": "RACE GO: 3-2-1 countdown, take off, the autopilot races the course, lands, saves the time to the "
               "leaderboard. Any stick / HOVER / LAND stops it (saved as DNF).",
    "race:virtual": "VIRTUAL RACE GO: same, on the virtual course built around the drone after take-off.",
    "race:practice": "PRACTICE (real gates): a short run - the first gates, land, and the card says how it went "
                     "(stick delay, speed reached, gate size measured).",
    "race:dismiss": "Close the result card.",
    "ui:map": "Hub map on / off: green = gates cleared this lap, orange = next, grey = seen, blue = people (key ,).",
    "ui:actions": "Hide / show the action bar (more camera view).",
    "ui:details": "Full telemetry on the camera view: pitch ladder, speed / altitude boxes, sticks (key ;).",
    "ui:edges": "EDGES view: what the gate vision sees - edges, gates accepted (green), shapes turned down (red + "
                "why: floor, door, solid board). Key '.",
    "ui:hudstyle": "FLIGHT HUB look: CLEAN (full-window camera, mode-aware HUD) or CLASSIC.",
    "simcourse:nextload": "Load the NEXT simulator course now (landed): stacked ladders, grand prix, the virtual "
                          "layouts... The drone goes back on the start pad.",
    "simcourse:next": "Next simulator course (then LOAD).", "simcourse:prev": "Previous simulator course (then LOAD).",
    "simcourse:random": "NEW RANDOM COURSE: gates the drone has never seen, a new layout every time.",
    "simcourse:random+go": "NEW RANDOM + GO: a never-seen course, then straight into the 3-2-1 countdown (lands "
                           "first when flying).",
    "ui:courses": "COURSES: every simulator course on one page - pick one, NEW RANDOM, or the hands-free SHOWCASE.",
    "ui:showcase": "SHOWCASE: race course after course, hands-free (land, save the time, next course). Again = stop.",
    "ui:clean": "CLEAN: hide every panel for a full camera view - SHOW ALL brings back exactly what was there.",
    "ui:info": "The telemetry line (altitude, speed, home distance + arrow) on / off.",
    "do:speed+": "Race faster (speed level +1) - next races start at this level too.",
    "do:speed-": "Race slower (speed level -1) - next races start at this level too.",
    "pf:rerun": "Run the checks again (Wi-Fi security, signal).",
    "pf:close": "Close the checklist.",
    "do:follow": "Follow the selected person.",
    "do:orbit": "Circle round the person (again = reverse).",
    "do:spotlight": "Stay put and keep the person centred (turn only).",
    "do:seek": "Look for people (or re-find the locked one).",
    "do:seeknew": "Skip this person and find someone else.",
    "do:switch": "Switch to the next person / object.",
    "do:hold": "Hover but keep the lock.",
    "do:engage:TAG": "TAG the person: fly up and stop in the tag zone - NO contact.",
    "do:engage:TOUCH": "TOUCH: a gentle bump, torso only, <= 25 cm/s.",
    "do:action:TOUCH": "Lock-on action: gentle touch.",
    "do:action:RAM": "Lock-on action: full-speed strike, fully committed - OBJECTS ONLY (refused on people).",
    "do:action:TAG": "Lock-on action: tag a person - contact at mid speed on the chest, then backs off.",
    "sel:all": "Select every drone.", "sel:none": "Deselect every drone.",
    "linktakeoff": "Link every drone and take off together.",
    "menu": "Open the main menu: pick a real flight, a simulator or a demo.",
    "quit": "Quit (lands first).",
    "noop": "",
}

# MAIN MENU options (hover tooltips on the opening screen), by the option's label
MENU_TIPS = {
    "FLY TELLO": "Real drone, every mode as a tab: MANUAL, TRACK (follow me / lock on), RACE GATES, SHOWS. Join the "
                 "Tello's Wi-Fi first.",
    "RACE": "Real drone races the gates by itself: RACE GO = 3-2-1, take off, it finds the gates with the camera, "
            "learns the course and laps it until you stop it. Lay out your gates first.",
    "RACE SIMULATOR": "Practise the autonomous race: pick a course (AI-GP chicane / procedural, your oval), RACE GO, "
                      "it races, lands, time saved. Change course any time in GROUND CONTROL -> SIM COURSE.",
    "SIMULATOR": "No drone needed: fly by hand or race the simulated gates.",
    "RACE DEMO": "Hands-free: takes off, races the simulated course and lands - or SHOWCASE: every course in a row.",
    "VIRTUAL RACE": "Real drone, gates drawn on the screen around it: VIRTUAL RACE GO after take-off.",
}
SPEED_TIPS = {
    "SLOW": "SLOW: autonomy limited to 35 % stick, manual rates 60 %, race levels 1-2. Use it for the first flight.",
    "NORMAL": "NORMAL: autonomy up to 85 % stick, full manual rates, race levels 1-3.",
    "FAST": "FAST: no limits - full stick (max SDK tilt / ~1.4 m/s), race levels 1-5. Open space only.",
    "SPORT": "SPORT: more aggressive pitch, YOUR sticks only (autonomy flies as FAST). Real Tello: sticks through the "
             "app protocol - ~1.5x the tilt of normal sticks on our drone (probe 2026-10-13); simulator: full Fast "
             "mode (~25 deg). Big open space only.",
}

PREFIX_TIPS = {
    "flip:": lambda a: f"Flip {dict(f='forward', b='back', l='left', r='right').get(a, a)} "
                       "(needs >= 50 % battery and >= 80 cm height).",
    "flightmode:": lambda a: {"ANGLE": "ANGLE: gentle rates, stops when you let go.",
                              "HORIZON": "HORIZON: faster rates, full tilt on a held key.",
                              "ACRO": "ACRO: full rates, keeps drifting - counter-steer or air-brake (B)."}.get(a, a),
    "speed:": lambda a: SPEED_TIPS.get(a, f"Speed mode {a}."),
    "objdet:": lambda a: {"fast": "Object detector FAST: the small YOLO model (LOCK-ON targets).",
                          "accurate": "Object detector ACCURATE: the bigger YOLO model - better, a bit slower.",
                          "any": "Object detector ANY (YOLOE): open-vocabulary - finds objects by name."}.get(
                              a, f"Object detector: {a}."),
    "gatedet:": lambda a: {"all": "Gate finder AUTO+ARUCO: AUTO plus ArUco markers on gates (only if the venue has NO "
                                  "markers on its walls - those would look like gates).",
                           "auto": "Gate finder AUTO (default): finds any gate by itself - any colour or thickness, "
                                   "white / black frames, bare corners. Nothing to pick.",
                           "color": "Gate finder ONE COLOUR: only gates of one fixed colour (tune with gate_tuner.py).",
                           "fused": "Gate finder AI FUSED: the AI gate model fused with the finder.",
                           "aruco": "Gate finder ARUCO: a marker on each gate's top bar - exact pose + gate number.",
                           "both": "Gate finder BOTH: ArUco markers + the colour-agnostic finder."}.get(
                               a, f"Gate detector: {a}."),
    "gateprof:": lambda a: {"small": "Gate size SMALL: 60 cm square opening (80 cm frame).",
                            "aigp": "Gate size AIGP: AI Grand Prix gates, 150 cm opening (270 cm frame).",
                            "iconip": "Gate size ICONIP: the ICONIP rings (round)."}.get(a, f"Gate profile (size / shape): {a}."),
    "face:": lambda a: f"Follow {a} (face recognition - enrolled people only).",
    "do:course:": lambda a: f"ICONIP circuit {a}.",
    "ctl:tab:": lambda a: f"Show the {TABS[int(a)]} controls." if a.isdigit() and int(a) < len(TABS) else "",
    "simcourse:": lambda a: f"LOAD simulator course '{a}' (landed): the gates change, the drone goes back on the pad.",
    "ui:sec:": lambda a: f"Open / close the {a.upper()} section.",
    "brain:": lambda a: f"Switch to {a}.",
}


def tip_for(cmd, label=""):
    """Short description of a button (hover tooltip)."""
    if cmd in TIPS:
        return TIPS[cmd]
    if cmd.startswith("show:"):
        from .choreo import ROUTINES
        n = cmd[5:]
        if n.isdigit() and int(n) in ROUTINES:
            name, steps = ROUTINES[int(n)]
            flips = sum(1 for s in steps if s[0] == "flip")
            kinds = []
            for s in steps:
                k = {"fig8": "figure 8", "zigzag": "slalom", "square": "square", "star": "star", "orbit": "orbit",
                     "helix": "helix", "spin": "360", "flip": "flip"}.get(s[0])
                if k and k not in kinds:
                    kinds.append(k)
            return f"SHOW {n} {name}: {', '.join(kinds)} - {flips} flip{'s' if flips != 1 else ''}" + \
                   (", lands at the end." if any(s[0] == "land" for s in steps) else ".")
    if cmd.startswith(("simcourse:", "course:")):           # course pickers: what the course is
        n = cmd.split(":", 1)[1]
        from .courselib import LIBRARY
        if n in LIBRARY:
            return f"{n.upper()}: {LIBRARY[n][1]}"
        if n == "playground":
            return "PLAYGROUND: people, objects, gates, pads - every mode"
    if cmd.startswith("brain:"):
        from .ui import MODE_LABEL
        return f"Switch to {MODE_LABEL.get(cmd[6:], cmd[6:])} mode."
    if cmd.startswith("pick:"):
        from .launcher import CHOICES
        i = int(cmd[5:]) if cmd[5:].isdigit() else -1
        if 0 <= i < len(CHOICES):
            return MENU_TIPS.get(CHOICES[i][0], f"{CHOICES[i][0]}: {CHOICES[i][1]}.")
    for p, f in PREFIX_TIPS.items():
        if cmd.startswith(p):
            return f(cmd[len(p):])
    return ""


# ---------------------------------------------------------------- the CONTROLS page
W, H = 1180, 820


def page(tab=0, context=None):
    """CONTROLS window: tab buttons on top, the chosen tab's rows, CLOSE. context: [(title, [(key, what)])] for
    the THIS MODE tab (the live station's current-mode help)."""
    from . import ui
    canvas = ui.blank(W, H, brand.NAVY)
    brand.draw_logo(canvas, (90, 40), 120)
    ui.text(canvas, "CONTROLS", (W // 2, 46), 1.1, brand.WHITE, 2, anchor="c")
    ui.text(canvas, "keyboard, PS4, hand gestures and touch all work at the same time - use whichever is handy",
            (W // 2, 76), 0.48, brand.STEEL, 1, anchor="c")
    buttons = []
    tw = (W - 40 - 6 * (len(TABS) - 1)) // len(TABS)
    for i, name in enumerate(TABS):
        x = 20 + i * (tw + 6)
        buttons.append(ui.Button((x, 92, x + tw, 136), name, f"ctl:tab:{i}", brand.NAVY_3, active=(i == tab),
                                 scale=0.42))
    from . import style
    style.divider(canvas, 20, W - 20, 146, brand.GOLD)
    style.card(canvas, 20, 156, W - 20, H - 74)
    name = TABS[tab]
    if name == "THIS MODE":
        rows = []
        for title, items in (context or [("(open from the flight station)", [])]):
            rows.append((f"-- {title} --", ""))
            rows += [(str(k), str(v)) for k, v in items]
    else:
        rows = SECTIONS[name]
    big = name == "QUICK START"                                # big type - for showing new people
    y = 196 if big else 184                                    # (first baseline clear of the card's top edge)
    ks, vs, vx, wrap_n = (0.85, 0.7, 330, 52) if big else (0.55, 0.5, 400, 78)
    extra = sum(max(0, len(_wrap(v, wrap_n)) - 1) for _, v in rows if v) * (28 if big else 20)   # wrapped lines
    lh = min(58 if big else 32, max(22, (H - 100 - y - extra) // max(len(rows), 1)))
    for k, v in rows:
        if y + (28 if big else 20) * (len(_wrap(v, wrap_n)) - 1) > H - 90 if v else y > H - 90:
            break                                              # (a row whose wrapped lines would spill: stop)
        head = k.startswith("-- ")
        ui.text(canvas, k, (36, y), ks if not head else 0.6, brand.GOLD if not head else brand.WHITE,
                2 if big else (1 if not head else 2))
        if v:
            for j, line in enumerate(_wrap(v, wrap_n)):
                ui.text(canvas, line, (vx, y + j * (28 if big else 20)), vs, brand.WHITE, 2 if big else 1)
                if j:
                    y += 28 if big else 20
        y += lh
    buttons.append(ui.Button((W - 200, H - 64, W - 30, H - 18), "CLOSE", "ctl:close", ui.RED, scale=0.6))
    ui.text(canvas, "rest the mouse on any button for a short description", (30, H - 34), 0.45, brand.STEEL, 1)
    return canvas, buttons


def _wrap(s, n):
    words, out, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return out + ([cur] if cur else [])


def show_modal(context=None):
    """CONTROLS as its own window until CLOSE / ESC (main menu)."""
    from . import ui
    win = ui.TouchWindow(f"{brand.COMPANY} - CONTROLS", (W, H))
    tab = 0
    while True:
        canvas, buttons = page(tab, context)
        win.show(canvas, buttons)
        key = cv2.waitKey(30) & 0xFF
        for c in win.pop_commands():
            if c == "ctl:close":
                key = 27
            elif c.startswith("ctl:tab:"):
                tab = int(c.split(":")[2])
        if key == 27 or not win.visible():
            try:
                cv2.destroyWindow(win.name)
            except cv2.error:
                pass
            return
