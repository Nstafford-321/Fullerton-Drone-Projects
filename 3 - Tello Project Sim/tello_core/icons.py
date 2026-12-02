"""Small vector icons for the buttons, drawn with OpenCV (anti-aliased, no icon font or download). draw() paints one
centred at (cx, cy) in a box of size s; for_button() picks the icon from the button's command (or menu label), so
no screen needs changing - the refined button sprite draws it left of the label.
"""
import math

import cv2
import numpy as np

AA = cv2.LINE_AA

BY_CMD = {
    "takeoff": "takeoff", "land": "land", "hover": "hover", "rth": "home", "kill": "power", "do:cancel": "cancel",
    "cancel": "cancel", "race:go": "flag", "race:virtual": "flag", "race:practice": "flag", "padland": "target", "rec": "record",
    "ui:preflight": "check", "pf:rerun": "reload", "sim:reset": "reload", "sim:battery": "battery",
    "ui:fullscreen": "expand", "ui:cloudwin": "cube", "ui:data": "folder", "quit": "power",
    "ui:controls": "keys", "gesture:FIST": "pause", "ui:rail": "sidebar", "ui:bigmap:off": "back",
    "ui:bigmap:3d": "cube", "ui:bigmap:flat": "expand", "ctl:close": "cancel", "pf:close": "cancel", "back": "back",
}
BY_LABEL = {"FLY TELLO": "drone", "RACE": "flag", "SWARM": "swarm", "SIMULATOR": "monitor",
            "RACE SIMULATOR": "flag", "RACE DEMO": "play"}


def for_button(cmd, label):
    """The icon for a button: by command, then by (menu) label; '' = none."""
    if cmd in BY_CMD:
        return BY_CMD[cmd]
    if cmd.startswith("flip:"):
        return "flip"
    if cmd.startswith("speed:") or cmd in ("do:speed+", "do:speed-"):
        return "speed"
    return BY_LABEL.get(label.strip().upper(), "") if cmd.startswith("pick:") else ""   # (main-menu cards only)


def _pt(cx, cy, s, x, y):
    return (int(round(cx + x * s)), int(round(cy + y * s)))


def draw(img, name, cx, cy, s, color, th=2):
    """Icon `name` centred at (cx, cy), about s px across (coordinates below are in -0.5..0.5 units)."""
    P = lambda x, y: _pt(cx, cy, s, x, y)                          # noqa: E731
    line = lambda a, b, t=th: cv2.line(img, P(*a), P(*b), color, t, AA)   # noqa: E731
    if name in ("takeoff", "land"):
        up = name == "takeoff"
        y0, y1 = (0.18, -0.42) if up else (-0.42, 0.18)
        line((0, y0), (0, y1))
        line((0, y1), (-0.2, y1 + (0.2 if up else -0.2)))
        line((0, y1), (0.2, y1 + (0.2 if up else -0.2)))
        line((-0.4, 0.42), (0.4, 0.42))
    elif name in ("hover", "drone"):                               # a quadcopter seen from above
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            line((0, 0), (0.24 * dx, 0.24 * dy))
            cv2.circle(img, P(0.32 * dx, 0.32 * dy), max(2, int(s * 0.14)), color, th, AA)
        cv2.circle(img, P(0, 0), max(2, int(s * 0.07)), color, -1, AA)
    elif name == "home":
        pts = np.array([P(-0.38, 0.0), P(0, -0.36), P(0.38, 0.0)], np.int32)
        cv2.polylines(img, [pts], False, color, th, AA)
        cv2.polylines(img, [np.array([P(-0.28, -0.06), P(-0.28, 0.4), P(0.28, 0.4), P(0.28, -0.06)], np.int32)],
                      False, color, th, AA)
        cv2.rectangle(img, P(-0.07, 0.16), P(0.07, 0.4), color, -1, AA)
    elif name == "power":
        r = int(s * 0.36)
        cv2.ellipse(img, P(0, 0.04), (r, r), -90, 40, 320, color, th, AA)
        line((0, -0.44), (0, 0.0))
    elif name in ("cancel", "stop"):
        if name == "stop":
            cv2.rectangle(img, P(-0.3, -0.3), P(0.3, 0.3), color, -1, AA)
        else:
            line((-0.3, -0.3), (0.3, 0.3))
            line((0.3, -0.3), (-0.3, 0.3))
    elif name == "flag":
        line((-0.3, -0.44), (-0.3, 0.44))
        cv2.fillPoly(img, [np.array([P(-0.3, -0.42), P(0.36, -0.22), P(-0.3, -0.02)], np.int32)], color, AA)
    elif name == "target":
        cv2.circle(img, P(0, 0), int(s * 0.4), color, th, AA)
        cv2.circle(img, P(0, 0), int(s * 0.2), color, th, AA)
        cv2.circle(img, P(0, 0), max(2, int(s * 0.06)), color, -1, AA)
    elif name == "record":
        cv2.circle(img, P(0, 0), int(s * 0.3), color, -1, AA)
    elif name == "check":
        cv2.rectangle(img, P(-0.4, -0.4), P(0.4, 0.4), color, th, AA)
        cv2.polylines(img, [np.array([P(-0.22, 0.0), P(-0.05, 0.18), P(0.24, -0.18)], np.int32)], False, color,
                      th + 1, AA)
    elif name in ("reload", "flip"):
        r = int(s * 0.34)
        cv2.ellipse(img, P(0, 0), (r, r), 0, 30, 320, color, th, AA)
        a = math.radians(30)
        tip = P(0.34 * math.cos(a), 0.34 * math.sin(a))
        cv2.fillPoly(img, [np.array([tip, (tip[0] + int(s * 0.18), tip[1] - int(s * 0.02)),
                                     (tip[0] + int(s * 0.04), tip[1] - int(s * 0.2))], np.int32)], color, AA)
    elif name == "battery":
        cv2.rectangle(img, P(-0.42, -0.22), P(0.32, 0.22), color, th, AA)
        cv2.rectangle(img, P(0.34, -0.08), P(0.44, 0.08), color, -1, AA)
        cv2.rectangle(img, P(-0.32, -0.12), P(0.1, 0.12), color, -1, AA)
    elif name == "expand":
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            line((0.4 * sx, 0.4 * sy), (0.4 * sx, 0.15 * sy))
            line((0.4 * sx, 0.4 * sy), (0.15 * sx, 0.4 * sy))
    elif name == "cube":
        f = [P(-0.3, -0.12), P(0.1, -0.12), P(0.1, 0.4), P(-0.3, 0.4)]
        b = [P(-0.1, -0.36), P(0.3, -0.36), P(0.3, 0.16), P(-0.1, 0.16)]
        cv2.polylines(img, [np.array(f, np.int32)], True, color, th, AA)
        for a_, b_ in zip(f[:3], b[:3]):
            cv2.line(img, a_, b_, color, th, AA)
        cv2.polylines(img, [np.array(b[:3], np.int32)], False, color, th, AA)
    elif name == "folder":
        cv2.polylines(img, [np.array([P(-0.42, 0.34), P(-0.42, -0.3), P(-0.12, -0.3), P(0.0, -0.18),
                                      P(0.42, -0.18), P(0.42, 0.34)], np.int32)], True, color, th, AA)
    elif name == "scan":
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            line((0.42 * sx, 0.42 * sy), (0.42 * sx, 0.2 * sy))
            line((0.42 * sx, 0.42 * sy), (0.2 * sx, 0.42 * sy))
        cv2.circle(img, P(0, 0), int(s * 0.14), color, -1, AA)
    elif name == "keys":
        for i in range(3):
            for j in range(2):
                cv2.rectangle(img, P(-0.42 + i * 0.3, -0.26 + j * 0.3), P(-0.2 + i * 0.3, -0.06 + j * 0.3), color, 1,
                              AA)
        line((-0.3, 0.38), (0.3, 0.38))
    elif name == "pause":
        cv2.rectangle(img, P(-0.24, -0.34), P(-0.06, 0.34), color, -1, AA)
        cv2.rectangle(img, P(0.06, -0.34), P(0.24, 0.34), color, -1, AA)
    elif name in ("play", "speed"):
        if name == "play":
            cv2.fillPoly(img, [np.array([P(-0.24, -0.36), P(0.34, 0.0), P(-0.24, 0.36)], np.int32)], color, AA)
        else:
            for k in (-0.2, 0.08):
                cv2.polylines(img, [np.array([P(k, -0.3), P(k + 0.2, 0.0), P(k, 0.3)], np.int32)], False, color,
                              th, AA)
    elif name == "back":
        line((0.3, 0), (-0.3, 0))
        line((-0.3, 0), (-0.1, -0.2))
        line((-0.3, 0), (-0.1, 0.2))
    elif name == "swarm":
        for x, y in ((0, -0.26), (-0.28, 0.22), (0.28, 0.22)):
            cv2.circle(img, P(x, y), max(3, int(s * 0.14)), color, th, AA)
    elif name == "sidebar":                                        # a window with a side panel
        cv2.rectangle(img, P(-0.42, -0.34), P(0.42, 0.34), color, th, AA)
        line((0.14, -0.34), (0.14, 0.34))
    elif name == "monitor":
        cv2.rectangle(img, P(-0.42, -0.32), P(0.42, 0.2), color, th, AA)
        line((0, 0.22), (0, 0.38))
        line((-0.2, 0.4), (0.2, 0.4))
