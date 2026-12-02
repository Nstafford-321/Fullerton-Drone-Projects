"""HORUS SKYWORKS CONTROL STATION - every mode in one app, one window.

Author: Nicholas Stafford (developed with Claude Code). (c) 2026 Nicholas Stafford, all rights reserved -
no copying or changing without his permission; see LICENSE.txt.

  FLIGHT HUB      drone video + flight OSD + mode tabs + safety column + action bar; map cards enlarge on tap
  (config.ONE_WINDOW = False brings back the second GROUND STATION window)

MODES (tabs, F1-F4, M/TAB, PS button)
  MANUAL         fly with keyboard / PS4 / Xbox / phone; flips; detection + REC data collection
  SEEK / FOLLOW  finds people (auto-seek), asks what to do (FOLLOW / ORBIT / TRACK / TAG / TOUCH /t
                 SEEK NEW / RELEASE), counts people in view + unique people seen
  LOCK-ON        pick a target, then TOUCH (gentle) / RAM (objects only, full speed) / TAG (people, contact at mid speed)
  RACE GATES     autonomous gate racing on an UNKNOWN course, gates of any colour (AI-GP style):
                 learns the course on lap 1, flies it faster on later laps

NUMPAD 7 SEEK  8 SEEK NEW  9 FOLLOW  4 SWITCH  5 TRACK  6 ORBIT  1 TAG  2 TOUCH  3 RAM  0 RACE  . CANCEL
      ENTER = GO   + / - speed mode SLOW/NORMAL/FAST   * next mode   / or N = REC data   (I = full list)
KEYS  SPACE = KILL  L = land  H = hover/abort  T = takeoff  R = return home  Q = land & quit  J = lock-on action
PS4   L1+R1 KILL  Cross takeoff  Circle land  Triangle flight mode  Square flip  R3 GO  L3 CANCEL  L2 speed mode
      Share hover  Options RTH  PS next mode  D-pad: flips (manual) / context (other modes)
HANDS OK sign (hold, landed) = TAKEOFF   THUMB DOWN (hold) = LAND   OPEN PALM = stop / abort
      plus each mode's gestures (press I)

  python tello_master.py                 # START SCREEN: real drone / simulator
  python tello_master.py --start GATE-RUN  # real Tello straight into racing (any option skips the start screen)
  python tello_master.py --sim           # rehearse in the simulator
"""

from tello_core import config
from tello_core.controllers import GateBrain, ManualBrain
from tello_core.runtime import LiveSession, base_parser


BACK_TO_MENU = 10                                # exit code: session over, the desktop app shows the MAIN MENU again


def main():
    import os
    import sys
    if sys.platform == "win32":
        # Windows sleeps in 15.6 ms steps by default: the control loop and the 20 Hz stick sender jittered by up to a
        # whole step (an AI Grand Prix team found that timer was costing them gates). 1 ms for this app only.
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
        except (AttributeError, OSError):
            pass
    from_menu = len(sys.argv) == 1
    if from_menu:                                # no options -> touch start screen
        from tello_core.launcher import choose
        picked = choose(splash=not os.environ.get("HORUS_NO_SPLASH"))    # the desktop app skips it on a return
        if picked is None:
            return None
        sys.argv += picked
    run_session(sys)
    return BACK_TO_MENU if from_menu else None


def run_session(sys):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--start", choices=["MANUAL", "GATE-RUN", "SHOW"], default="GATE-RUN")
    p.add_argument("--no-station", action="store_true", help="no ground-station window")
    p.add_argument("--gate-detector", choices=["auto", "color", "aruco", "both", "yolo", "fused"], default=None,
                   help="auto = any-colour finder (default) · fused = + trained model · color = one tuned colour")
    p.add_argument("--gate-size", default=None, help="gate opening in cm: 60 (square) or 100x80 (width x height)")
    p.add_argument("--gate-outer", default=None, help="gate outer frame in cm: 80 or 120x100 (0 = unknown)")
    p.add_argument("--gate-profile", choices=["small", "aigp"], default=None,
                   help="small: your 60 cm practice gates  aigp: 150/270 cm AI Grand Prix")
    p.add_argument("--speed-mode", choices=["SLOW", "NORMAL", "FAST", "SPORT"], default=None)
    p.add_argument("--sim-scene", choices=["playground", "race"], default=None,
                   help="simulator world: playground (gates, objects) / race (hanging gate loop)")
    from tello_core.courselib import NAMES as _COURSES
    p.add_argument("--sim-course", choices=_COURSES, default=None, metavar="NAME",
                   help="simulator course library: " + ", ".join(_COURSES))
    p.add_argument("--showcase", action="store_true",
                   help="hands-free SHOWCASE: races every showcase course in a row (race, land, time, next course)")
    p.add_argument("--demo", action="store_true",
                   help="hands-free demo: takes off, starts the race / course by itself, lands at the end")
    p.add_argument("--ladder", choices=["zigzag", "helix"], default=None,
                   help="unknown course: how a stacked ladder's lower gate is flown - zigzag (U-turn back through it) "
                        "or helix (round the outside, through it the same way)")
    p.add_argument("--laps", type=int, default=None,
                   help="real gates: land after this many laps (0 = keep racing until you stop it - the default)")
    p.add_argument("--practice", type=int, default=None, metavar="N",
                   help="real gates: practice run - fly N gates, land, and the result card gives the verdict "
                        "(stick lag, speed through the gates, line error)")
    args = p.parse_args()
    from tello_core import config
    if args.ladder:
        config.LADDER_STYLE_UNKNOWN = args.ladder
    if args.laps is not None:
        config.REAL_RACE_LAPS = max(0, args.laps)
    if args.practice:
        config.PRACTICE_GATES = max(1, args.practice)
    if args.sim_scene:
        config.SIM_SCENE = args.sim_scene
    if args.sim_course:
        config.SIM_COURSE = args.sim_course
    if args.showcase:
        from tello_core.launcher import SHOWCASE_COURSES
        config.SHOWCASE = SHOWCASE_COURSES
        config.SIM_COURSE = config.SIM_COURSE or SHOWCASE_COURSES[0]
        args.sim, args.demo = True, True
        args.start = "GATE-RUN"
    if args.demo:
        config.DEMO_AUTO_LAND = True
        config.GATE_LAPS = 2                     # demo: learn the loop on lap 1, fly it faster on lap 2, land
        if not args.script:
            args.script = "1:race:go"            # race director: 3-2-1, take off, race, land, time on the board
    if args.gate_detector:
        config.GATE_DETECTOR = args.gate_detector
    if args.gate_profile:
        from tello_core.detection import apply_gate_profile
        apply_gate_profile(args.gate_profile)

    def wh(s):                                   # "100x80" -> (100, 80); "60" -> (60, None)
        a, _, b = str(s).lower().replace("*", "x").partition("x")
        return float(a), (float(b) if b else None)
    if args.gate_size:
        config.GATE_OPENING_CM, config.GATE_OPENING_H_CM = wh(args.gate_size)
        config.OBJECT_SIZES_CM["gate"] = (config.GATE_OPENING_CM, config.GATE_OPENING_H_CM or config.GATE_OPENING_CM)
    if args.gate_outer is not None:
        config.GATE_OUTER_CM, config.GATE_OUTER_H_CM = wh(args.gate_outer)
    if args.speed_mode:
        config.SPEED_MODE = args.speed_mode
    station = not args.no_station and not config.ONE_WINDOW      # one window by default (10-27): the FLIGHT HUB
    LiveSession(APP, make_brains(), args.start, args, station=station, **SESSION_KW).run()


APP = "HORUS SKYWORKS"
SESSION_KW = dict(   # the station's detectors / gesture sources per mode (tools/ui_monkey.py builds the same station)
    # objects tracked + logged (seenlog.py) in MANUAL only: in RACE GATES a 3rd network on the CPU dropped the station
    # loop to 5-8 Hz (11-16 real: 0 gates in 11 real-gate races) - racing gets the whole laptop
    detectors={"MANUAL": "det", "GATE-RUN": "none", "SHOW": "none"},
    gestures={"MANUAL": "none", "GATE-RUN": "none", "SHOW": "none"},
    gate_brains=["GATE-RUN"], master_keys=True)


def make_brains():
    """Every mode of the control station, in tab order: fly by hand, race, and the victory SHOWS."""
    from tello_core.choreo import ShowBrain
    return {"MANUAL": ManualBrain(), "GATE-RUN": GateBrain(), "SHOW": ShowBrain()}


if __name__ == "__main__":
    import sys as _sys
    _code = main()
    # only the desktop app (HORUS SKYWORKS.pyw) asks to come back to the menu; from a terminal it just ends
    import os as _os
    _sys.stdout.flush()
    _sys.stderr.flush()
    # os._exit, not sys.exit: a background thread still waiting on a silent drone must not keep the app alive unseen
    _os._exit(_code if (_code and _os.environ.get("HORUS_APP")) else 0)
