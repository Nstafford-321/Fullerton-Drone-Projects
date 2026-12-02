"""PREFLIGHT checklist shown in the UI (not just the terminal): a GO / NO-GO page before every take-off.

Automatic checks come from live telemetry and the current settings: drone link, battery, temperature, level (IMU)
and height sensor while landed, velocity telemetry, video, detectors, gamepad / keyboard / KILL paths, speed mode,
obstacle avoidance, the automatic limits and, on the real drone, the Wi-Fi security + signal. Five OPERATOR checks
are ticked by hand (props, area, battery clicked in, people told, KILL). TAKE OFF is offered only when nothing is
NO-GO and every operator check is ticked. Nothing here sends a command to the drone - the station does that.

  OPERATOR_ITEMS                         [(key, text)] the hand-ticked checks (tap = 'pf:tick:<key>')
  evaluate(state, is_sim=..., ...)    -> [{'group', 'name', 'status', 'detail'}], status GO | WARN | NO-GO | INFO
  verdict(rows, ticked)               -> ('NO-GO' | 'CHECK' | 'GO', text)
  SlowChecks().start(is_sim, snr_fn)     netsh Wi-Fi security (+ optional SNR query) in a daemon thread;
                                         .result() -> dict or None while it is still running
  page(rows, ticked, verdict, ...)    -> (1180 x 820 canvas, buttons): pf:tick:<key>, pf:rerun, takeoff,
                                         sim:battery, sim:reset (simulator only), pf:close

The ground-only terminal version (model files, Python packages, frame colour order) is still
python preflight_check.py.
"""

import math
import os
import threading
from dataclasses import fields

import cv2
import numpy as np

from . import brand, config, units
from .types import DroneState

GO, WARN, NOGO, INFO = "GO", "WARN", "NO-GO", "INFO"
CHECK = "CHECK"                               # verdict only: nothing NO-GO, operator checks still to tick
GROUPS = ("DRONE", "CAMERA & VISION", "CONTROL", "SAFETY SETTINGS", "NETWORK")

OPERATOR_ITEMS = [
    ("props", "Props + guards fitted, undamaged"),
    ("area", "Area clear: 3 m around, 2.5 m up"),
    ("battery", "Battery clicked fully in"),
    ("people", "People nearby told it's taking off"),
    ("kill", "I know KILL: SPACE / L1+R1 / KILL x2"),
]

# thresholds that are not in config.py (a config.PREFLIGHT_* constant of the same name overrides each one)
LEVEL_WARN_DEG = getattr(config, "PREFLIGHT_LEVEL_WARN_DEG", 6)       # landed + tilted more -> not a flat spot
LEVEL_NOGO_DEG = getattr(config, "PREFLIGHT_LEVEL_NOGO_DEG", 20)      # ...this much -> on a slope / on its side
TOF_LANDED_MAX_CM = getattr(config, "PREFLIGHT_TOF_LANDED_MAX_CM", 30)  # the same 30 cm drone.py uses for 'landed'
TOF_OUT_OF_RANGE_CM = 6000                                             # Tello reports 6553 when the ToF sees nothing
VIDEO_GO_FPS = getattr(config, "PREFLIGHT_VIDEO_GO_FPS", 15)          # preflight_check.py: > 15 GO, > 5 WARN
VIDEO_MIN_FPS = getattr(config, "PREFLIGHT_VIDEO_MIN_FPS", 5)
SNR_GOOD = getattr(config, "PREFLIGHT_SNR_GOOD", 40)                  # Tello 'wifi?' SNR (preflight_check.py: 40)
LINK_PATCHY_S = getattr(config, "PREFLIGHT_LINK_PATCHY_S", 0.5)       # state packets come ~10 per second

GATE_DET_DESC = {"auto": "colour-agnostic finder", "color": "fixed colour (tune: gate_tuner.py)",
                 "fused": "AI + finder", "aruco": "ArUco markers", "both": "ArUco + finder", "yolo": "learned (AI)"}
OBJ_DET_DESC = {"fast": "YOLO26n (fast)", "accurate": "YOLO26s (sharper, slower)",
                "any": "YOLOE open vocabulary (slowest)"}

# BGR: the same green / red as ui.GREEN / ui.RED, amber for warnings, brand steel for information
STATUS_COL = {GO: (40, 150, 40), WARN: (0, 160, 230), NOGO: (40, 40, 200), INFO: brand.STEEL}
ROW_TINT = {WARN: (25, 70, 100), NOGO: (45, 35, 115)}
VERDICT_COL = {GO: (40, 150, 40), CHECK: (0, 140, 210), NOGO: (40, 40, 200)}
TICKED_COL = (30, 100, 30)            # ticked operator check (the button's 'active' highlight brightens it)


def _row(group, name, status, detail=""):
    return {"group": group, "name": name, "status": status, "detail": detail}


def _num(v, default=0.0):
    """Telemetry value -> float; None / '' / junk / NaN -> default (a bad packet must never crash the window)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _as_state(state):
    """Any state-like object -> DroneState. Missing / None fields stay on the safe side: battery 0, link lost."""
    st = DroneState(battery=0, link_age=99.0)
    for f in fields(DroneState):
        v = getattr(state, f.name, None) if state is not None else None
        if v is not None:
            setattr(st, f.name, v)
    return st


# ---------------------------------------------------------------- automatic checks
def evaluate(state, *, is_sim, flying, fps_vid, video_age, pad_connected, pad_name, speed_mode, obstacle_mode,
             gate_detector, object_detector, vel_live, wifi=None):
    """Every automatic check as a list of {'group', 'name', 'status', 'detail'} rows (GROUPS order).
    wifi: SlowChecks.result() - {'ssid', 'auth', 'snr'} (+ 'error'), None = still checking."""
    st = _as_state(state)
    flying = bool(flying or st.is_flying)
    rows = _drone_rows(st, is_sim, flying, vel_live)
    rows += _vision_rows(is_sim, fps_vid, video_age, gate_detector, object_detector)
    rows += _control_rows(pad_connected, pad_name)
    rows += _settings_rows(speed_mode, obstacle_mode)
    if not is_sim:                                    # the simulator has no radio link to check
        rows += _network_rows(st, wifi)
    return rows


def _drone_rows(st, is_sim, flying, vel_live):
    g, out = "DRONE", []
    if flying:
        out.append(_row(g, "status", INFO, "already flying - checklist is for before take-off"))
    elif st.busy:
        out.append(_row(g, "status", INFO, f"busy: {st.busy} in progress"))

    age = _num(st.link_age, 99.0)
    if age > config.LINK_LOST_S:
        fix = "RESET SIM" if is_sim else "drone on? laptop on its TELLO-XXXXXX Wi-Fi?"
        out.append(_row(g, "link", NOGO, f"no telemetry for {min(age, 99):.0f} s -> {fix}"))
        out.append(_row(g, "telemetry", INFO, "battery / temperature / level unknown until the link is back"))
        return out
    if age > LINK_PATCHY_S:
        out.append(_row(g, "link", WARN, f"patchy - last packet {age:.1f} s ago (move closer, less 2.4 GHz noise)"))
    else:
        out.append(_row(g, "link", GO, "simulator" if is_sim else f"telemetry live ({age * 1000:.0f} ms)"))

    b = _num(st.battery)
    if b < config.MIN_TAKEOFF_BATTERY:
        fix = "press SWAP BATTERY" if is_sim else "charge it or fit a fresh battery"
        out.append(_row(g, "battery", NOGO, f"{b:.0f}% - take-off needs {config.MIN_TAKEOFF_BATTERY}%+ -> {fix}"))
    elif b < config.FLIP_MIN_BATTERY:
        out.append(_row(g, "battery", WARN, f"{b:.0f}% - OK to fly, but no flips / shows "
                                            f"(flips need {config.FLIP_MIN_BATTERY}%+)"))
    else:
        out.append(_row(g, "battery", GO, f"{b:.0f}% (lands itself at {config.CRITICAL_BATTERY_LAND}%)"))

    t = _num(st.temph)
    if t <= 0:
        out.append(_row(g, "temperature", INFO, "no reading yet"))
    elif t >= config.TEMP_LAND_C:
        out.append(_row(g, "temperature", NOGO, f"{units.temp(t)} - too hot (take-off refused at "
                                                f"{units.temp(config.TEMP_LAND_C)}) -> power off to cool"))
    elif t >= config.TEMP_WARN_C:
        out.append(_row(g, "temperature", WARN, f"{units.temp(t)} - hot: keep it short, it lands itself at "
                                                f"{units.temp(config.TEMP_LAND_C)}"))
    else:
        out.append(_row(g, "temperature", GO, f"{units.temp(t)} - normal for a Tello (lands itself at "
                                              f"{units.temp(config.TEMP_LAND_C)})"))

    if not flying:                                    # level / IMU only means something on the ground
        pitch, roll = _num(st.pitch), _num(st.roll)
        tilt = max(abs(pitch), abs(roll))
        pr = f"pitch {pitch:+.0f}, roll {roll:+.0f} deg"
        if tilt > LEVEL_NOGO_DEG:
            out.append(_row(g, "level (IMU)", NOGO, f"{pr} - on a slope / on its side? Flat floor and still this: "
                                                    "calibrate the IMU (Tello app)"))
        elif tilt > LEVEL_WARN_DEG:
            out.append(_row(g, "level (IMU)", WARN, f"{pr} - not level: take off from a flat spot"))
        else:
            out.append(_row(g, "level (IMU)", GO, f"{pr} - level"))

    tof = _num(st.tof)
    if flying:
        out.append(_row(g, "height sensor", INFO, f"ToF {tof:.0f} cm, height {_num(st.height):.0f} cm"))
    elif tof >= TOF_OUT_OF_RANGE_CM:
        out.append(_row(g, "height sensor", WARN, "ToF out of range - downward sensor covered / dirty?"))
    elif tof <= 0:
        out.append(_row(g, "height sensor", WARN, "no ToF reading - downward sensor covered / dirty?"))
    elif tof > TOF_LANDED_MAX_CM:
        out.append(_row(g, "height sensor", WARN, f"ToF reads {tof:.0f} cm while landed - sensor covered, or not on "
                                                  "the floor?"))
    else:
        out.append(_row(g, "height sensor", GO, f"ToF {tof:.0f} cm - on the ground"))

    if vel_live is True:
        out.append(_row(g, "velocity data", GO, "vgx / vgy live - odometry, return home and geofence use it"))
    elif vel_live is False:
        out.append(_row(g, "velocity data", WARN, "vgx / vgy read 0 - odometry uses commanded speed (return home "
                                                  "/ geofence less exact)"))
    else:
        out.append(_row(g, "velocity data", INFO, "checked once it moves (odometry for return home / geofence)"))
    return out


def _vision_rows(is_sim, fps_vid, video_age, gate_detector, object_detector):
    g, out = "CAMERA & VISION", []
    fps = _num(fps_vid)
    age = _num(video_age, 99.0)
    if age > config.VIDEO_STALL_S or fps < 1.0:
        what = "no video" if age >= 90 or fps < 1.0 else f"video stalled {age:.1f} s"
        fix = "RESET SIM" if is_sim else "streamon failed? restart the station"
        out.append(_row(g, "video", NOGO, f"{what} -> {fix}"))
    elif fps <= VIDEO_MIN_FPS:
        out.append(_row(g, "video", NOGO, f"{fps:.0f} fps - too choppy to fly by (needs {VIDEO_GO_FPS}+)"))
    elif fps < VIDEO_GO_FPS:
        why = "laptop busy?" if is_sim else "move closer / less 2.4 GHz noise"
        out.append(_row(g, "video", WARN, f"{fps:.0f} fps - low ({why})"))
    else:
        out.append(_row(g, "video", GO, f"{fps:.0f} fps, latest frame {age * 1000:.0f} ms old"))
    out.append(_detector_row(g, "gate detector", gate_detector, GATE_DET_DESC, "only RACE GATES needs it"))
    out.append(_detector_row(g, "object detector", object_detector, OBJ_DET_DESC,
                             "SEEK / FOLLOW and LOCK-ON can't see - MANUAL still flies"))
    return out


def _detector_row(g, name, det, desc, missing):
    """A detector given as its setting name ('auto', 'fast' ...) or as the loaded detector object."""
    if det is None or (isinstance(det, str) and det.strip().lower() in ("", "off", "none")):
        return _row(g, name, WARN if name == "object detector" else INFO, f"not loaded - {missing}")
    if isinstance(det, str):
        k = det.strip().lower()
        return _row(g, name, INFO, f"{k} - {desc[k]}" if k in desc else k)
    cls = type(det).__name__
    if cls.startswith("Null"):
        return _row(g, name, WARN, f"none loaded (model missing? python setup_models.py) - {missing}")
    fps = getattr(det, "fps", None)
    if isinstance(fps, (int, float)) and fps > 0:
        if fps < 3:
            return _row(g, name, WARN, f"{cls} only {fps:.1f} fps - tracking will lag")
        return _row(g, name, GO, f"{cls} {fps:.0f} fps")
    return _row(g, name, GO, f"{cls} loaded")


def _control_rows(pad_connected, pad_name):
    g = "CONTROL"
    if pad_connected:
        pad = _row(g, "gamepad", GO, f"{pad_name or 'gamepad'} connected - L1 + R1 = KILL")
    else:
        pad = _row(g, "gamepad", WARN, "none - keyboard / touch still fly it (PS4 pairing: hold SHARE + PS)")
    kills = "SPACE (instant)  |  KILL button twice" + ("  |  PS4 L1 + R1" if pad_connected else "")
    return [pad,
            _row(g, "keyboard", GO, "always on: T take off, L land, H hover, SPACE KILL"),
            _row(g, "KILL", GO, kills)]


def _settings_rows(speed_mode, obstacle_mode):
    g, out = "SAFETY SETTINGS", []
    sm = str(speed_mode or "").upper()
    cap = config.SPEED_MODES.get(sm, {}).get("cap")
    if sm == "SLOW":
        out.append(_row(g, "speed mode", GO, f"SLOW - autonomy capped at {cap}% stick, best for a first flight"))
    elif sm == "FAST":
        out.append(_row(g, "speed mode", WARN, "FAST - no limits (full stick): open space only, use SLOW for a "
                                               "first flight"))
    elif sm in config.SPEED_MODES:
        out.append(_row(g, "speed mode", GO, f"{sm} - autonomy up to {cap}% stick"))
    else:
        out.append(_row(g, "speed mode", WARN, f"'{speed_mode}' - unknown, pick SLOW / NORMAL / FAST"))

    om = str(obstacle_mode or "").lower()
    if om == "off":
        out.append(_row(g, "obstacles", WARN, "avoidance OFF - nothing stops it flying into walls (O key / "
                                              "OBSTACLES button)"))
    elif om == "warn":
        out.append(_row(g, "obstacles", INFO, "WARN only - shows obstacles, does not brake"))
    elif om == "brake":
        out.append(_row(g, "obstacles", GO, "BRAKE - stops before obstacles (not in race / ICONIP)"))
    elif om == "avoid":
        out.append(_row(g, "obstacles", GO, "AVOID - brakes and steers round obstacles (not in race / ICONIP)"))
    else:
        out.append(_row(g, "obstacles", INFO, f"avoidance '{obstacle_mode}'"))

    out.append(_row(g, "ceiling", INFO, f"{config.MAX_ALTITUDE_CM / 100:.1f} m - climbing stops there"))
    out.append(_row(g, "geofence", INFO, f"{config.GEOFENCE_RADIUS_CM / 100:.0f} m from take-off "
                                         f"({config.GATE_GEOFENCE_CM / 100:.0f} m racing) - autonomy hovers outside"))
    out.append(_row(g, "auto-land", INFO, f"battery {config.CRITICAL_BATTERY_LAND}%, {config.TEMP_LAND_C} C or "
                                          f"{config.MAX_FLIGHT_TIME_S // 60:.0f} min; hovers on video / link loss"))
    return out


def _network_rows(st, wifi):
    g, out = "NETWORK", []
    err = str(wifi.get("error") or "")[:80] if wifi else ""
    ssid = wifi.get("ssid") if wifi else None
    auth = (wifi.get("auth") or "?") if wifi else None
    is_open = bool(auth) and str(auth).lower().startswith("open")
    if wifi is None:
        out.append(_row(g, "drone Wi-Fi", INFO, "checking..."))
    elif not ssid:
        out.append(_row(g, "drone Wi-Fi", WARN if err else INFO,
                        f"could not check ({err})" if err else
                        "name unreadable - not on Wi-Fi, or Windows Location off (netsh needs it)"))
    elif str(ssid).upper().startswith("TELLO"):
        if is_open:
            out.append(_row(g, "drone Wi-Fi", WARN, f"{ssid} is OPEN - anyone in range can fly it -> "
                                                    "python wifi_secure.py --lock"))
        else:
            out.append(_row(g, "drone Wi-Fi", GO, f"{ssid}: {auth}"))
    elif is_open:
        out.append(_row(g, "drone Wi-Fi", WARN, f"{ssid} is OPEN - use a private, password-protected network"))
    else:
        out.append(_row(g, "drone Wi-Fi", INFO, f"{ssid}: {auth} (router / swarm: its password protects the drones)"))

    snr = _parse_snr(wifi.get("snr")) if wifi else None
    if snr is None:
        snr = _parse_snr(getattr(st, "wifi_snr", None))   # the drone polls 'wifi?' every few seconds itself
    if snr is None:
        out.append(_row(g, "Wi-Fi signal", INFO, "checking..." if wifi is None else "SNR not measured"))
    elif snr > SNR_GOOD:
        out.append(_row(g, "Wi-Fi signal", GO, f"SNR {snr} (good)"))
    else:
        out.append(_row(g, "Wi-Fi signal", WARN, f"SNR {snr} - weak: move closer / away from 2.4 GHz noise"))
    return out


def _parse_snr(v):
    """'90\\r\\n' / 90 / None -> int or None (negative = not measured)."""
    if v is None:
        return None
    try:
        n = int(float(str(v).strip().split()[0]))
    except (ValueError, IndexError):
        return None
    return n if n >= 0 else None


# ---------------------------------------------------------------- the verdict
def verdict(rows, ticked):
    """('NO-GO', ...) if any check is NO-GO, else ('CHECK', ...) until every OPERATOR_ITEMS key is ticked,
    else ('GO', 'CLEARED FOR TAKE-OFF ...')."""
    nogo = list(dict.fromkeys(r["name"] for r in rows if r["status"] == NOGO))
    if nogo:
        return NOGO, "fix first: " + ", ".join(nogo)
    ticked = ticked or ()
    left = [k for k, _ in OPERATOR_ITEMS if k not in ticked]
    if left:
        return CHECK, f"{len(left)} operator check{'s' if len(left) != 1 else ''} left - tap each one when done"
    warns = sum(1 for r in rows if r["status"] == WARN)
    return GO, "CLEARED FOR TAKE-OFF" + (f" - {warns} warning{'s' if warns != 1 else ''}, read them first"
                                         if warns else "")


# ---------------------------------------------------------------- slow network checks (background)
def _current_wifi_fn():
    """wifi_secure.current_wifi (project root): read-only 'netsh wlan show interfaces', never the password file."""
    try:
        from wifi_secure import current_wifi
        return current_wifi
    except ImportError:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wifi_secure.py")
        spec = importlib.util.spec_from_file_location("wifi_secure", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.current_wifi


class SlowChecks:
    """The slow network checks (netsh takes ~0.5-2 s, an SNR query waits on the drone) in a daemon thread, so the
    window never freezes. start() again = re-run (an older run's answer is dropped). result() is None while it is
    running. Never raises: failures come back as {'error': ...}."""

    def __init__(self, wifi_fn=None):
        self._wifi_fn = wifi_fn           # () -> (ssid, auth); default wifi_secure.current_wifi (tests pass a fake)
        self._lock = threading.Lock()
        self._gen = 0
        self._result = None

    def start(self, is_sim, snr_fn=None):
        try:
            with self._lock:
                self._gen += 1
                gen, self._result = self._gen, None
            if is_sim:
                self._set(gen, {"ssid": "SIMULATOR", "auth": "simulator", "snr": None})
                return
            threading.Thread(target=self._run, args=(gen, snr_fn), daemon=True, name="preflight-net").start()
        except Exception as e:                       # e.g. no threads left: report it, don't crash the window
            self._set(self._gen, {"error": f"{type(e).__name__}: {e}"[:120]})

    def result(self):
        with self._lock:
            return dict(self._result) if self._result is not None else None

    def _set(self, gen, res):
        with self._lock:
            if gen == self._gen:
                self._result = res

    def _run(self, gen, snr_fn):
        res, errs = {"ssid": None, "auth": None, "snr": None}, []
        try:
            ssid, auth = (self._wifi_fn or _current_wifi_fn())()
            res["ssid"], res["auth"] = ssid, auth
        except Exception as e:
            errs.append(f"Wi-Fi: {type(e).__name__}: {e}")
        if snr_fn is not None:
            try:
                res["snr"] = _parse_snr(snr_fn())
            except Exception as e:
                errs.append(f"SNR: {type(e).__name__}: {e}")
        if errs:
            res["error"] = "; ".join(errs)[:120]
        self._set(gen, res)


# ---------------------------------------------------------------- the PREFLIGHT page
W, H = 1180, 820
LX1, LX2 = 16, 772                    # left: the automatic checks
RX1, RX2 = 788, W - 16                # right: operator checks, verdict, buttons


def page(rows, ticked, verdict_tuple, *, is_sim, flying, ran_at_text=""):
    """PREFLIGHT window: grouped automatic checks (left), operator tick boxes + verdict + buttons (right)."""
    from . import ui
    ticked = ticked or ()
    code, vtext = verdict_tuple or verdict(rows, ticked)
    from . import style
    canvas = ui.blank(W, H, brand.NAVY)
    brand.draw_logo(canvas, (90, 40), 120)
    ui.text(canvas, "PREFLIGHT CHECKLIST", (W // 2, 46), 1.1, brand.WHITE, 2, anchor="c")
    sub = ("SIMULATOR" if is_sim else "REAL TELLO") + "  -  ground checks, the motors stay off"
    ran = str(ran_at_text or "")
    ran = f"checked {ran}" if ran[:1].isdigit() else ran          # a bare '12:34:56' -> 'checked 12:34:56'
    ui.text(canvas, sub + (f"  -  {ran}" if ran else ""), (W // 2, 76), 0.48, brand.STEEL, 1, anchor="c")
    style.divider(canvas, 20, W - 20, 92, brand.GOLD)
    _draw_rows(canvas, rows, (LX1, 104, LX2, H - 58), ui.text)

    # ---- operator checks: big tap targets
    buttons = []
    ui.text(canvas, "OPERATOR CHECKS", (RX1, 124), 0.6, brand.GOLD, 2)
    ui.text(canvas, "tap when done", (RX2, 124), 0.45, brand.STEEL, 1, anchor="r")
    bh, gap, y = 56, 8, 136
    for i, (key, label) in enumerate(OPERATOR_ITEMS):
        on = key in ticked
        yy = y + i * (bh + gap)
        buttons.append(ui.Button((RX1, yy, RX2, yy + bh), ("[X]  " if on else "[  ]  ") + label, f"pf:tick:{key}",
                                 TICKED_COL if on else brand.NAVY_3, active=on, scale=0.5))

    # ---- verdict banner
    by1, by2 = 460, 556
    if config.UI_STYLE == "refined":
        style.card(canvas, RX1, by1, RX2, by2, VERDICT_COL.get(code, brand.NAVY_3), r=16)
    else:
        cv2.rectangle(canvas, (RX1, by1), (RX2, by2), VERDICT_COL.get(code, brand.NAVY_3), -1)
        cv2.rectangle(canvas, (RX1, by1), (RX2, by2), brand.WHITE, 2)
    cx = (RX1 + RX2) // 2
    ui.text(canvas, code, (cx, by1 + 44), 1.3, brand.WHITE, 3, anchor="c")
    for j, line in enumerate(_wrap_px(vtext, RX2 - RX1 - 20, 0.5, 1)[:2]):
        ui.text(canvas, line, (cx, by1 + 70 + j * 20), 0.5, brand.WHITE, 1, anchor="c")

    # ---- actions
    half = (RX2 - RX1 - 8) // 2
    can_go = code == GO and not flying
    buttons.append(ui.Button((RX1, 568, RX1 + half, 626), "RE-RUN CHECKS", "pf:rerun", ui.BLUE, scale=0.55))
    buttons.append(ui.Button((RX2 - half, 568, RX2, 626), "TAKE OFF", "takeoff", ui.GREEN, enabled=can_go, scale=0.7))
    hint = ("already flying - TAKE OFF is off" if flying else
            "TAKE OFF unlocks at GO" if not can_go else "TAKE OFF: hovers at about 1 m")
    ui.text(canvas, hint, (cx, 648), 0.45, brand.STEEL, 1, anchor="c")
    if is_sim:
        buttons.append(ui.Button((RX1, 664, RX1 + half, 716), "SWAP BATTERY", "sim:battery", (110, 80, 30),
                                 scale=0.55))
        buttons.append(ui.Button((RX2 - half, 664, RX2, 716), "RESET SIM", "sim:reset", (90, 90, 90), scale=0.55))
    buttons.append(ui.Button((W - 200, H - 64, W - 30, H - 18), "CLOSE", "pf:close", ui.RED, scale=0.6))
    ui.text(canvas, "open it with the PREFLIGHT button  |  KILL is always SPACE  (or KILL twice / PS4 L1 + R1)",
            (30, H - 34), 0.45, brand.STEEL, 1)
    return canvas, buttons


def _draw_rows(img, rows, rect, text):
    """Group headers + one line per check (status chip, name, wrapped detail); the text shrinks to fit."""
    x1, y1, x2, y2 = rect
    if config.UI_STYLE == "refined":
        from .style import card
        card(img, x1, y1, x2, y2, brand.NAVY_2)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), brand.NAVY_2, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 90, 120), 1)
    seen = list(dict.fromkeys(r["group"] for r in rows))
    groups = [g for g in GROUPS if g in seen] + [g for g in seen if g not in GROUPS]
    chip_x, name_x, det_x = x1 + 10, x1 + 84, x1 + 236
    plan, scale, lh, hh, gap = [], 0.46, 20, 26, 4
    for scale, lh, hh, gap in ((0.46, 20, 26, 4), (0.43, 18, 24, 3), (0.40, 16, 22, 2), (0.36, 15, 20, 1)):
        plan, total = [], 6
        for g in groups:
            plan.append((g, None, None))
            total += hh
            for r in rows:
                if r["group"] == g:
                    lines = _wrap_px(str(r.get("detail", "")), x2 - 10 - det_x, scale, 1) or [""]
                    plan.append((g, r, lines))
                    total += lh * len(lines) + gap
        if total <= y2 - y1:
            break
    y = y1 + 6
    for g, r, lines in plan:
        if r is None:                                   # group header + thin rule
            if y + hh + lh > y2:
                break
            w = text(img, g, (x1 + 10, y + hh - 7), 0.52, brand.GOLD, 2)
            cv2.line(img, (x1 + 20 + w, y + hh - 12), (x2 - 10, y + hh - 12), (60, 90, 120), 1)
            y += hh
            continue
        rh = lh * len(lines) + gap
        if y + rh > y2 - 2:                             # still too many: say so instead of drawing off the panel
            text(img, "... more rows than fit", (name_x, y2 - 6), scale, brand.STEEL, 1)
            break
        st = r["status"]
        from .ui import rounded_rect
        rr = 6 if config.UI_STYLE == "refined" else 0      # rounded row tint + pill chip (refined)
        if st in ROW_TINT:
            rounded_rect(img, x1 + 4, y, x2 - 4, y + rh - 1, ROW_TINT[st], -1, r=rr)
        rounded_rect(img, chip_x, y + 2, chip_x + 66, y + lh - 1, STATUS_COL.get(st, brand.STEEL), -1,
                     r=(lh - 3) // 2 if rr else 0)
        text(img, st, (chip_x + 33, y + lh - 5), min(0.42, scale), brand.WHITE, 1, anchor="c")
        text(img, str(r["name"]), (name_x, y + lh - 5), scale, brand.WHITE, 2 if st == NOGO else 1)
        for j, line in enumerate(lines):
            text(img, line, (det_x, y + lh * (j + 1) - 5), scale, brand.WHITE, 1)
        y += rh


def _wrap_px(s, max_w, scale, thick=1):
    """Word-wrap `s` to lines no wider than max_w pixels (the font ui.text uses)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    out, cur = [], ""
    for w in str(s).split():
        cand = (cur + " " + w).strip()
        if cur and cv2.getTextSize(cand, font, scale, thick)[0][0] > max_w:
            out.append(cur)
            cur = w
        else:
            cur = cand
    return out + ([cur] if cur else [])
