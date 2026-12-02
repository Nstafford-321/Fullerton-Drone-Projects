"""FPV-style on-screen display drawn onto the 960x720 camera frame."""

import math
import time

import cv2
import numpy as np

from . import config
from .detection import FY
from .types import GESTURE_ICON, Gesture

FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD = (80, 255, 120)        # BGR green
HUD2 = (255, 230, 120)      # light cyan
WARN = (40, 40, 255)
AMBER = (0, 190, 255)
WHITE = (255, 255, 255)
PX_PER_DEG = FY / 57.2958


_OUTLINE = ((-1, -1), (1, -1), (-1, 1), (1, 1), (2, 0), (-2, 0), (0, 2), (0, -2))


def outlined(img, s, org, scale, color, thick=1, font=FONT):
    """Text with a black outline. Outline uses the SAME thickness (offset copies) because
    Hershey glyph advance grows with thickness - a thick outline would drift off the text."""
    x, y = int(org[0]), int(org[1])
    if config.UI_STYLE == "refined":                       # a soft drop shadow - readable on video, not crude
        big = scale >= 0.7
        cv2.putText(img, s, (x + 1, y + (2 if big else 1)), font, scale, (0, 0, 0), thick + (1 if big else 0),
                    cv2.LINE_AA)
        cv2.putText(img, s, (x, y), font, scale, color, thick, cv2.LINE_AA)
        return
    for dx, dy in _OUTLINE:
        cv2.putText(img, s, (x + dx, y + dy), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), font, scale, color, thick, cv2.LINE_AA)


def text(img, s, org, scale=0.55, color=HUD, thick=1, anchor="l"):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    if anchor == "c":
        x -= w // 2
    elif anchor == "r":
        x -= w
    outlined(img, s, (x, y), scale, color, thick)
    return w


def panel(img, x1, y1, x2, y2, alpha=0.45):
    if config.UI_STYLE == "refined":                       # frosted glass instead of a dark box
        from .style import glass
        glass(img, x1, y1, x2, y2, alpha=min(0.85, alpha + 0.15), r=14)
        return
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha)).astype(np.uint8)


# refined HUD palette (user 10-27: the green horizon / crosshair "looks a little toy" next to the rest of the UI):
# thin soft-white strokes with a faint shadow, gold accent - like an aircraft head-up display, not a game
LINE = (236, 240, 242)
DIM = (180, 186, 190)
ACCENT = (76, 162, 212)                                  # brand gold


def _refined():
    return config.UI_STYLE == "refined"


def _hud_line(img, a, b, color=LINE, thick=1):
    """A crisp anti-aliased stroke with a 1 px dark shadow under it (readable on bright and dark video)."""
    a, b = (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1])))
    cv2.line(img, (a[0] + 1, a[1] + 1), (b[0] + 1, b[1] + 1), (20, 20, 20), thick + 1, cv2.LINE_AA)
    cv2.line(img, a, b, color, thick, cv2.LINE_AA)


def _small(img, s, org, scale=0.38, color=DIM, anchor="l"):
    (w, _), _ = cv2.getTextSize(s, FONT, scale, 1)
    x = int(org[0]) - (w // 2 if anchor == "c" else (w if anchor == "r" else 0))
    cv2.putText(img, s, (x + 1, int(org[1]) + 1), FONT, scale, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, int(org[1])), FONT, scale, color, 1, cv2.LINE_AA)


def crosshair(img, color=HUD, size=1.0):
    cx, cy = img.shape[1] // 2, img.shape[0] // 2
    if _refined():                                       # boresight: small open ring + four short ticks
        r, g, L = int(7 * size), int(13 * size), int(24 * size)
        cv2.circle(img, (cx + 1, cy + 1), r, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, LINE, 1, cv2.LINE_AA)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            _hud_line(img, (cx + dx * g, cy + dy * g), (cx + dx * L, cy + dy * L))
        cv2.circle(img, (cx, cy), 1, ACCENT, -1, cv2.LINE_AA)
        return
    for (a, b) in (((-28, 0), (-10, 0)), ((10, 0), (28, 0)), ((0, -28), (0, -10)), ((0, 10), (0, 18))):
        cv2.line(img, (cx + a[0], cy + a[1]), (cx + b[0], cy + b[1]), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(img, (cx + a[0], cy + a[1]), (cx + b[0], cy + b[1]), color, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, color, -1, cv2.LINE_AA)


def horizon(img, pitch, roll):
    cx, cy = img.shape[1] / 2, img.shape[0] / 2
    r = math.radians(roll)
    c, s = math.cos(r), math.sin(r)
    if _refined():
        _horizon_refined(img, pitch, roll, cx, cy, c, s)
        return

    def seg(offset_deg, half, gap, color, thick, label=None):
        oy = cy + (pitch - offset_deg) * PX_PER_DEG
        # rotate points around screen centre
        for sign in (-1, 1):
            p1 = (sign * gap, oy - cy)
            p2 = (sign * half, oy - cy)
            q = [(cx + x * c + y * s, cy - x * s + y * c) for x, y in (p1, p2)]
            a, b = tuple(int(v) for v in q[0]), tuple(int(v) for v in q[1])
            cv2.line(img, a, b, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.line(img, a, b, color, thick, cv2.LINE_AA)
            if label and sign == 1:
                text(img, label, (b[0] + 6, b[1] + 5), 0.42, color)

    seg(0, 230, 45, HUD, 2)
    for deg in (-20, -10, 10, 20):
        seg(deg, 70, 40, HUD2, 1, f"{deg:+d}")


def _horizon_refined(img, pitch, roll, cx, cy, c, s):
    """Head-up-display style: a thin horizon with a centre gap, pitch rungs every 10 deg whose end hooks point to
    the horizon (dashed below it), and a roll scale arc at the top with a gold pointer."""
    def rot(x, y):                                       # screen offset (x right, y down) rotated with the roll
        return cx + x * c + y * s, cy - x * s + y * c

    def rung(deg, half, gap, color, thick=1, dashed=False, label=True):
        oy = (pitch - deg) * PX_PER_DEG
        if abs(oy) > cy - 40:
            return
        hook = 0 if deg == 0 else (8 if deg > 0 else -8)          # toward the horizon
        for sgn in (-1, 1):
            x0, x1 = sgn * gap, sgn * half
            if dashed:
                n = 4
                for k in range(n):
                    a = x0 + (x1 - x0) * k / n
                    b = x0 + (x1 - x0) * (k + 0.55) / n
                    _hud_line(img, rot(a, oy), rot(b, oy), color, thick)
            else:
                _hud_line(img, rot(x0, oy), rot(x1, oy), color, thick)
            if hook:
                _hud_line(img, rot(x1, oy), rot(x1, oy + hook), color, thick)
            if label and deg and sgn == 1:
                px, py = rot(x1 + 10, oy + 4)
                _small(img, f"{abs(deg)}", (px, py), 0.36, color)

    rung(0, 250, 34, LINE, 1)                                         # the horizon itself
    for d in (-20, -10, 10, 20):
        rung(d, 64, 30, DIM, 1, dashed=d < 0)
    # roll scale: arc + ticks at 0 / 10 / 20 / 30 / 45 deg, gold pointer = the current roll (above the ladder)
    R = int(min(cy - 110, 22 * PX_PER_DEG + 40))                     # (clear of the heading readout above)
    cv2.ellipse(img, (int(cx) + 1, int(cy) + 1), (R, R), 0, -135, -45, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy)), (R, R), 0, -135, -45, DIM, 1, cv2.LINE_AA)
    for t in (-45, -30, -20, -10, 0, 10, 20, 30, 45):
        a = math.radians(t - 90)
        ln = 10 if t in (0, -30, 30) else 6
        _hud_line(img, (cx + R * math.cos(a), cy + R * math.sin(a)),
                  (cx + (R - ln) * math.cos(a), cy + (R - ln) * math.sin(a)), DIM)
    a = math.radians(-roll - 90)
    tip = (cx + (R + 2) * math.cos(a), cy + (R + 2) * math.sin(a))
    n = (math.cos(a), math.sin(a))
    t_ = (-n[1], n[0])
    tri = np.array([tip, (tip[0] + 11 * n[0] + 6 * t_[0], tip[1] + 11 * n[1] + 6 * t_[1]),
                    (tip[0] + 11 * n[0] - 6 * t_[0], tip[1] + 11 * n[1] - 6 * t_[1])], np.int32)
    cv2.fillConvexPoly(img, tri, ACCENT, cv2.LINE_AA)


def heading_tape(img, heading):
    W = img.shape[1]
    cx, y = W // 2, 30
    span = 60                     # degrees visible
    width = 420
    if _refined():                # thin ticks on glass, gold caret + readout
        panel(img, cx - width // 2 - 10, 8, cx + width // 2 + 10, 50, 0.3)
        for d in range(int(heading - span / 2) - 1, int(heading + span / 2) + 2):
            if d % 5:
                continue
            x = cx + (d - heading) / span * width
            dd = d % 360
            if dd % 30 == 0:
                _hud_line(img, (x, y + 6), (x, y + 18), LINE)
                _small(img, {0: "H", 90: "R90", 180: "B", 270: "L90"}.get(dd, str(dd)), (x, y), 0.4, LINE, "c")
            else:
                _hud_line(img, (x, y + 12), (x, y + 18), DIM)
        cv2.fillConvexPoly(img, np.array([(cx, y + 20), (cx - 6, y + 28), (cx + 6, y + 28)], np.int32), ACCENT,
                           cv2.LINE_AA)
        _small(img, f"{heading % 360:03.0f}", (cx, 66), 0.5, ACCENT, "c")
        return
    panel(img, cx - width // 2 - 10, 6, cx + width // 2 + 10, 52, 0.35)
    for d in range(int(heading - span / 2) - 1, int(heading + span / 2) + 2):
        if d % 5:
            continue
        x = int(cx + (d - heading) / span * width)
        dd = d % 360
        if dd % 30 == 0:
            cv2.line(img, (x, y + 4), (x, y + 18), HUD, 2)
            lab = {0: "H", 90: "R90", 180: "B", 270: "L90"}.get(dd, str(dd))
            text(img, lab, (x, y - 2), 0.45, HUD, anchor="c")
        else:
            cv2.line(img, (x, y + 10), (x, y + 18), HUD, 1)
    cv2.drawMarker(img, (cx, y + 22), AMBER, cv2.MARKER_TRIANGLE_UP, 12, 2)
    text(img, f"{heading % 360:03.0f}", (cx, 68), 0.5, AMBER, anchor="c")


def value_box(img, x, y, label, value, unit, color=HUD, w=110):
    if _refined():                                       # glass card, small grey label, big white value
        panel(img, x, y, x + w, y + 46, 0.45)
        _small(img, label, (x + 10, y + 16), 0.38, DIM)
        _small(img, unit, (x + w - 8, y + 16), 0.34, DIM, "r")
        text(img, f"{value}", (x + 10, y + 39), 0.7, LINE, 2)
        return
    panel(img, x, y, x + w, y + 46, 0.5)
    cv2.rectangle(img, (x, y), (x + w, y + 46), color, 1)
    text(img, label, (x + 6, y + 15), 0.4, color)
    text(img, f"{value}", (x + 6, y + 39), 0.75, WHITE, 2)
    text(img, unit, (x + w - 6, y + 39), 0.4, color, anchor="r")


def home_arrow(img, cx, cy, bearing_rel, dist_cm):
    r = 34
    panel(img, cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 30, 0.45)
    cv2.circle(img, (cx, cy), r, DIM if _refined() else HUD, 1, cv2.LINE_AA)
    a = math.radians(bearing_rel)
    tip = (int(cx + r * 0.8 * math.sin(a)), int(cy - r * 0.8 * math.cos(a)))
    tail = (int(cx - r * 0.5 * math.sin(a)), int(cy + r * 0.5 * math.cos(a)))
    cv2.arrowedLine(img, tail, tip, AMBER, 3, cv2.LINE_AA, tipLength=0.45)
    text(img, "HOME", (cx, cy - r - 10), 0.4, HUD, anchor="c")
    text(img, f"{dist_cm / 100:.1f}m", (cx, cy + r + 20), 0.5, WHITE, anchor="c")


def minimap(img, x, y, size, odom):
    panel(img, x, y, x + size, y + size, 0.5)
    if not _refined():                                   # (refined: the glass card is the frame)
        cv2.rectangle(img, (x, y), (x + size, y + size), HUD, 1)
    c = (x + size // 2, y + size // 2)
    span = max(300.0, odom.max_dist * 1.25)
    k = (size / 2 - 8) / span
    pts = [(int(c[0] + py * k), int(c[1] - px * k)) for px, py in odom.trail]
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, HUD2, 1, cv2.LINE_AA)
    cv2.drawMarker(img, c, AMBER, cv2.MARKER_SQUARE, 8, 2)
    dp = (int(c[0] + odom.y * k), int(c[1] - odom.x * k))
    h = math.radians(odom.heading)
    nose = (int(dp[0] + 12 * math.sin(h)), int(dp[1] - 12 * math.cos(h)))
    cv2.arrowedLine(img, dp, nose, WHITE, 2, cv2.LINE_AA, tipLength=0.5)
    text(img, f"{span / 100:.0f}m", (x + size - 4, y + size - 6), 0.35, HUD, anchor="r")


def sticks(img, x, y, rc, label):
    lr, fb, ud, yaw = rc
    s = 70
    for i, (ax, ay) in enumerate(((yaw, ud), (lr, fb))):
        bx = x + i * (s + 12)
        panel(img, bx, y, bx + s, y + s, 0.45)
        if not _refined():
            cv2.rectangle(img, (bx, y), (bx + s, y + s), HUD, 1)
        cv2.line(img, (bx + s // 2, y), (bx + s // 2, y + s), (90, 90, 90), 1)
        cv2.line(img, (bx, y + s // 2), (bx + s, y + s // 2), (90, 90, 90), 1)
        px = int(bx + s / 2 + ax / 100 * (s / 2 - 4))
        py = int(y + s / 2 - ay / 100 * (s / 2 - 4))
        cv2.circle(img, (px, py), 5, AMBER, -1, cv2.LINE_AA)
    text(img, f"LR{lr:+4d} FB{fb:+4d} UD{ud:+4d} YW{yaw:+4d}", (x, y + s + 16), 0.4, HUD)
    text(img, label, (x, y - 6), 0.42, HUD)


def reticle(img, det, color, label):
    x1, y1, x2, y2 = (int(v) for v in det.box)
    L = max(10, int(min(x2 - x1, y2 - y1) * 0.25))
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), color, 3, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, 3, cv2.LINE_AA)
    cv2.circle(img, (int(det.cx), int(det.cy)), 4, color, -1, cv2.LINE_AA)
    cx, cy = img.shape[1] // 2, img.shape[0] // 2
    cv2.line(img, (cx, cy), (int(det.cx), int(det.cy)), color, 1, cv2.LINE_AA)
    text(img, label, (x1, max(16, y1 - 8)), 0.55, color, 2)


def warnings(img, warns):
    if not warns:
        return
    blink = int(time.time() * 3) % 2 == 0
    y = 120
    for w in warns[:4]:
        (tw, th), _ = cv2.getTextSize(w, FONT, 0.75, 2)
        x = img.shape[1] // 2 - tw // 2
        if blink or "LOST" not in w:
            cv2.rectangle(img, (x - 10, y - th - 8), (x + tw + 10, y + 8), (0, 0, 120), -1)
            cv2.rectangle(img, (x - 10, y - th - 8), (x + tw + 10, y + 8), WARN, 2)
            cv2.putText(img, w, (x, y), FONT, 0.75, WHITE, 2, cv2.LINE_AA)
        y += th + 22


def help_overlay(img, sections):
    panel(img, 40, 80, img.shape[1] - 40, img.shape[0] - 60, 0.75)
    x, y = 60, 115
    col_w = (img.shape[1] - 120) // 2
    col = 0
    for title, rows in sections:
        need = 26 + 21 * len(rows)
        if y + need > img.shape[0] - 70 and col == 0:
            col, x, y = 1, 60 + col_w, 115
        text(img, title, (x, y), 0.6, AMBER, 2)
        y += 26
        for k, v in rows:
            text(img, k, (x + 8, y), 0.47, WHITE)
            text(img, v, (x + 210, y), 0.47, HUD)
            y += 21
        y += 10
    text(img, "press I to close", (img.shape[1] // 2, img.shape[0] - 72), 0.5, AMBER, anchor="c")


BUTTONS = {                      # clickable with the mouse (image coordinates)
    "takeoff": (20, 425, 130, 461),
    "land": (20, 467, 130, 503),
    "hover": (20, 509, 130, 545),
}
_BTN_STYLE = {"takeoff": ("TAKEOFF", (0, 140, 0)), "land": ("LAND", (0, 110, 200)), "hover": ("HOVER", (0, 150, 170))}


def buttons(img, flying):
    for cmd, (x1, y1, x2, y2) in BUTTONS.items():
        label, col = _BTN_STYLE[cmd]
        dim = (cmd == "takeoff" and flying) or (cmd != "takeoff" and not flying)
        c = tuple(int(v * 0.4) for v in col) if dim else col
        cv2.rectangle(img, (x1, y1), (x2, y2), c, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), WHITE, 1)
        text(img, label, ((x1 + x2) // 2, y2 - 11), 0.55, WHITE if not dim else (150, 150, 150), 2, anchor="c")


def station_panel(cam, g_raw, prog, key_help, res, active, W=None, H=None, gestures_on=True):
    """Right half of the ground-station window: laptop camera + command keys + drone status."""
    W = W or config.FRAME_W
    H = H or config.FRAME_H
    if cam is None:
        img = np.full((H, W, 3), 25, np.uint8)
        text(img, "LAPTOP CAMERA UNAVAILABLE", (W // 2, H // 2 - 20), 0.9, AMBER, 2, anchor="c")
        text(img, "open the privacy shutter / allow camera access", (W // 2, H // 2 + 15), 0.55, WHITE, anchor="c")
        text(img, "number keys + WASD still work", (W // 2, H // 2 + 42), 0.55, HUD, anchor="c")
    else:
        img = cv2.resize(cam, (W, H))
    panel(img, 0, 0, W, 64, 0.6)
    text(img, "GROUND STATION  (laptop camera)", (12, 26), 0.65, AMBER, 2)
    text(img, f"HAND: {g_raw.value}" if gestures_on else "laptop gestures OFF (G)", (12, 54), 0.55,
         WHITE if gestures_on else WARN)
    cand, p = prog
    if cand != Gesture.NONE:
        cv2.rectangle(img, (230, 40), (480, 58), HUD, 1)
        cv2.rectangle(img, (230, 40), (230 + int(250 * p), 58), HUD if p >= 1 else AMBER, -1)
        text(img, f"hold {cand.value}", (490, 56), 0.5, AMBER)
    st = res.state
    text(img, f"BAT {st.battery:.0f}%", (W - 12, 26), 0.65, HUD if st.battery > config.LOW_BATTERY_WARN else WARN, 2,
         anchor="r")
    # drone status strip
    panel(img, 0, H - 64, W, H, 0.6)
    text(img, f"[{active}] {res.status}"[:60], (12, H - 36), 0.6, res.color, 2)
    tgt = res.out.target
    d = res.out.target_dist
    text(img, (f"TARGET {tgt.cls} #{tgt.track_id}" + (f"  {d / 100:.1f} m" if d else "")) if tgt else "TARGET none",
         (12, H - 12), 0.5, WHITE)
    text(img, f"follow dist {config.FOLLOW_DISTANCE_CM / 100:.1f} m", (W - 12, H - 12), 0.5, HUD2, anchor="r")
    if key_help:
        x0, y0 = W - 470, 80
        panel(img, x0, y0, W - 8, y0 + 30 + 22 * len(key_help), 0.65)
        text(img, "COMMAND KEYS", (x0 + 10, y0 + 20), 0.55, AMBER, 2)
        for i, (k, v) in enumerate(key_help):
            text(img, k, (x0 + 10, y0 + 46 + 22 * i), 0.45, WHITE, 1)
            text(img, v[:44], (x0 + 125, y0 + 46 + 22 * i), 0.43, HUD)
    return img


def gate_tags(img, gate_dets, brain, res):
    """AI-GP style labels on every gate in view: 'Gate N  5.9 m' (target highlighted)."""
    from .detection import gate_pose
    tgt = res.out.target
    nxt = getattr(brain, "passes", 0) + 1
    for g in gate_dets:
        p = gate_pose(g, res.state.pitch)
        if g.keypoints is not None and len(g.keypoints) == 4:
            q = np.asarray(g.keypoints, np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [q], True, (0, 140, 255), 2, cv2.LINE_AA)
        is_tgt = tgt is not None and tgt.track_id == g.track_id
        lab = (f"Gate {nxt}" if is_tgt else "Gate") + (f"  {p.dist / 100:.1f} m" if p else "")
        x1, y1 = int(g.box[0]), int(g.box[1])
        (tw, th), _ = cv2.getTextSize(lab, FONT, 0.6, 2)
        col = (0, 120, 255) if is_tgt else (90, 90, 90)
        cv2.rectangle(img, (x1, max(0, y1 - th - 14)), (x1 + tw + 12, max(th + 14, y1)), col, -1)
        cv2.putText(img, lab, (x1 + 6, max(th + 6, y1 - 7)), FONT, 0.6, WHITE, 2, cv2.LINE_AA)


def draw(img, info, touch_ui=False):
    """info: dict produced by runtime.LiveSession._osd_info(). touch_ui: buttons live in ui.py."""
    st = info["state"]
    odom = info["odom"]
    W, H = img.shape[1], img.shape[0]
    G, G2 = ((130, 215, 140), DIM) if _refined() else (HUD, HUD2)     # "ok" green / secondary text
    if not touch_ui:
        buttons(img, st.is_flying)
    if not st.is_flying and not st.busy:
        text(img, "LANDED - TAKEOFF button / T / OK-sign", (W // 2, H // 2 + 90), 0.8, AMBER, 2, anchor="c")
    if info.get("rec") and int(time.time() * 2) % 2 == 0:
        cv2.circle(img, (W - 270, 140), 9, (0, 0, 255), -1, cv2.LINE_AA)
        text(img, "REC", (W - 255, 146), 0.55, (0, 0, 255), 2)

    horizon(img, st.pitch, st.roll)
    crosshair(img)
    heading_tape(img, odom.heading)

    tgt = info.get("target")
    if tgt is not None:
        d = info.get("target_dist")
        lab = f"LOCK {tgt.cls} #{tgt.track_id}" + (f"  {d / 100:.2f}m" if d else "")
        reticle(img, tgt, info.get("status_color", AMBER), lab)

    # ---- top-left: status
    panel(img, 0, 0, 330, 112, 0.5)
    text(img, info["status"][:34], (10, 26), 0.62, info.get("status_color", HUD), 2)
    text(img, f"{info['app']}{'  [SIM]' if info.get('sim') else ''}", (10, 50), 0.5, G2)
    fl = "FLYING" if st.is_flying else "LANDED"
    if st.busy:
        fl = st.busy.upper() + "..."
    text(img, f"{fl}  FM:{info.get('flight_mode', '-')}  SPD:{info.get('speed_mode', '-')}  IN:{info.get('input', '-')}", (10, 74), 0.48,
         AMBER if st.busy else (G if st.is_flying else WHITE))
    text(img, f"AUTO {'PAUSED' if info.get('paused') else 'OK'}   {info.get('extra', '')}", (10, 98), 0.45,
         WARN if info.get("paused") else G)

    # ---- top-right: battery etc
    panel(img, W - 250, 0, W, 112, 0.5)
    bat = st.battery
    bc = G if bat > config.LOW_BATTERY_WARN else (AMBER if bat > config.CRITICAL_BATTERY_LAND else WARN)
    cv2.rectangle(img, (W - 240, 10), (W - 120, 32), bc, 2)
    cv2.rectangle(img, (W - 238, 12), (W - 238 + int(116 * max(0, min(bat, 100)) / 100), 30), bc, -1)
    cv2.rectangle(img, (W - 120, 16), (W - 115, 26), bc, -1)
    text(img, f"{bat:.0f}%", (W - 108, 29), 0.65, bc, 2)
    ft = int(st.flight_time)
    from .units import temp
    text(img, f"T {ft // 60:02d}:{ft % 60:02d}   {temp(st.temph)}", (W - 240, 56), 0.5, WHITE)
    link = "LINK OK" if st.link_age < config.LINK_LOST_S else "LINK LOST"
    snr = f" SNR {st.wifi_snr}" if st.wifi_snr >= 0 else ""
    text(img, f"{link}{snr}", (W - 240, 80), 0.5, G if "OK" in link else WARN)
    fps = info.get("fps", {})
    text(img, " ".join(f"{k}{v:.0f}" for k, v in fps.items()), (W - 240, 102), 0.42, G2)

    # ---- side boxes: speed (left) / altitude (right)
    value_box(img, 20, H // 2 - 50, "SPD", f"{odom.speed:.0f}", "cm/s")
    value_box(img, 20, H // 2 + 4, "V/S", f"{-st.vgz * config.VEL_SCALE_TO_CMS:+.0f}", "cm/s")
    value_box(img, W - 130, H // 2 - 50, "ALT", f"{st.height:.0f}", "cm")
    value_box(img, W - 130, H // 2 + 4, "TOF", f"{st.tof:.0f}", "cm")
    text(img, f"P{st.pitch:+.0f} R{st.roll:+.0f} Y{st.yaw:+.0f}", (W - 130, H // 2 + 70), 0.42, G2)
    if getattr(st, "pad_id", -1) >= 1:                  # Tello EDU mission pad below (P = precision land)
        text(img, f"PAD m{st.pad_id}  {st.pad_x:+.0f},{st.pad_y:+.0f}", (W - 130, H // 2 + 92), 0.5, AMBER, 2)

    # ---- bottom-left: home arrow + minimap
    home_arrow(img, 60, H - 110, odom.home_bearing_rel, odom.distance)
    minimap(img, 112, H - 170, 140, odom)
    text(img, f"X{odom.x:+.0f} Y{odom.y:+.0f} Z{odom.z:.0f}", (112, H - 178), 0.42, G2)

    # ---- bottom-centre: sticks
    sticks(img, W // 2 - 76, H - 120, info.get("rc", (0, 0, 0, 0)), "THR/YAW     PIT/ROL")

    # ---- bottom-right: gestures
    gx = W - 270
    prev = info.get("gesture_preview")
    if prev is not None:
        ph, pw = prev.shape[:2]
        img[H - 150 - ph:H - 150, W - pw - 10:W - 10] = prev
        cv2.rectangle(img, (W - pw - 10, H - 150 - ph), (W - 10, H - 150), HUD, 1)
    panel(img, gx, H - 142, W, H - 30, 0.55)
    g_raw = info.get("gesture_raw", Gesture.NONE)
    cand, prog = info.get("gesture_prog", (Gesture.NONE, 0))
    text(img, f"HAND [{info.get('gesture_src', '-')}]: {GESTURE_ICON.get(g_raw, g_raw)}", (gx + 8, H - 120), 0.5, WHITE)
    if cand != Gesture.NONE:
        cv2.rectangle(img, (gx + 8, H - 108), (W - 12, H - 92), HUD, 1)
        cv2.rectangle(img, (gx + 8, H - 108), (gx + 8 + int((W - 20 - gx) * prog), H - 92),
                      HUD if prog >= 1 else AMBER, -1)
        text(img, f"hold {cand.value}", (gx + 12, H - 95), 0.42, WHITE)
    text(img, f"CMD: {info.get('last_cmd', '-')}", (gx + 8, H - 70), 0.5, AMBER)
    if info.get("web_url"):
        text(img, info["web_url"], (gx + 8, H - 44), 0.38, HUD2)
    if info.get("next_hint"):                       # what to show the drone next (gesture / key / PS4)
        msg = f"NEXT >  {info['next_hint']}"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        panel(img, W // 2 - tw // 2 - 10, H - 52, W // 2 + tw // 2 + 10, H - 26, 0.6)
        text(img, msg, (W // 2, H - 33), 0.55, HUD, 2, anchor="c")

    warnings(img, info.get("warnings", []))
    if not touch_ui:
        text(img, "SPACE=KILL  L=LAND  H=HOVER  T=TAKEOFF  R=RTH  Q=QUIT  I=HELP", (W // 2, H - 10), 0.45, WHITE, anchor="c")
    if info.get("show_help"):
        help_overlay(img, info.get("help_sections", []))
    return img
