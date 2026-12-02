"""HORUS | SKYWORKS start: welcome splash (logo) -> MAIN MENU -> pick what to fly by touch / click / keys 1-6.

Real drone (free flight, real gates, virtual gates) or the simulator, plus the speed mode. Returns the command-line
options the choice stands for, so every option still works from the command line too.
"""

import cv2
import numpy as np

from . import brand, config, ui

REAL = (150, 92, 22)        # deep brand blue (white text stays readable)
SIMC = (38, 104, 150)       # dark brand gold
DEMO = (95, 80, 30)         # teal-navy

CHOICES = [   # two rows of three (keys 1-6): REAL DRONE, then SIMULATOR
    ("FLY TELLO", "manual flying (KILL / LAND always on)", ["--start", "MANUAL"], REAL),
    ("RACE", "real gates: RACE GO, it finds + flies them", ["--start", "GATE-RUN"], REAL),
    ("VIRTUAL RACE", "real drone, on-screen gates: VIRTUAL RACE GO", ["--start", "GATE-RUN"], REAL),
    ("SIMULATOR", "manual flying + racing - no drone needed", ["--sim", "--start", "MANUAL"], SIMC),
    ("RACE SIMULATOR", "pick a course, RACE GO", ["--sim", "--sim-course", "aigp chicane", "--start", "GATE-RUN"],
     SIMC),
    ("RACE DEMO", "hands-free: races by itself (SHOWCASE)", ["--sim", "--sim-course", "aigp chicane", "--start",
                                                              "GATE-RUN", "--demo"], DEMO),
]


def _close(win):
    """Close the menu window - it may already be gone (closed with its X: destroyWindow then raised 'NULL window' and
    the app quit with a traceback, real logs 2026-10-14)."""
    try:
        cv2.destroyWindow(win.name)
    except cv2.error:
        pass


def choose(splash=True):
    if splash and not brand.splash():
        return None
    W, H = 1180, 820
    win = ui.TouchWindow(f"{brand.COMPANY} - MAIN MENU", (W, H))
    speed = config.SPEED_MODE
    while True:
        canvas, buttons = menu_page(W, H, speed)
        win.show(canvas, buttons)
        key = cv2.waitKey(30) & 0xFF
        cmds = win.pop_commands()
        if key in (27, ord("q")) or "quit" in cmds or (not win.visible()):
            _close(win)
            return None
        for c in cmds:
            if c == "ui:controls":
                from .controls import show_modal
                show_modal()
            elif c.startswith("speed:"):
                speed = c.split(":")[1]
            elif c.startswith("pick:"):
                out = _with_course(win, CHOICES[int(c.split(":")[1])][2])
                if out is None:
                    continue                                   # BACK from the course page
                _close(win)
                return out + ["--speed-mode", speed]
        if key in (ord("i"), ord("I"), ord("?")):
            from .controls import show_modal
            show_modal()
            continue
        if ord("1") <= key < ord("1") + len(CHOICES):
            out = _with_course(win, CHOICES[key - ord("1")][2])
            if out is None:
                continue
            _close(win)
            return out + ["--speed-mode", speed]


def menu_page(W, H, speed):
    """The main menu picture + buttons (drawn here so it can be shown headless too)."""
    refined = config.UI_STYLE == "refined"
    if True:
        canvas = ui.blank(W, H, brand.NAVY)
        brand.draw_logo(canvas, (150, 64), 200)
        ui.text(canvas, "MAIN MENU", (W // 2 + 120, 66), 1.2, brand.WHITE, 2, anchor="c")
        ui.text(canvas, "rest the mouse on an option for what it does", (W // 2 + 120, 104), 0.5, brand.STEEL, 1,
                anchor="c")
        from . import style
        style.divider(canvas, 30, W - 30, 128, brand.GOLD)
        buttons = []
        for r, (head, colr) in enumerate((("REAL DRONE", REAL), ("SIMULATOR", SIMC))):
            hy = 172 + r * 260                               # row header, then its three tiles
            ui.text(canvas, head, (34, hy), 0.7, brand.GOLD, 2)
            if refined:
                style.divider(canvas, 34 + 14 * len(head) + 30, W - 30, hy - 8, colr)
            else:
                cv2.line(canvas, (34 + 14 * len(head) + 30, hy - 8), (W - 30, hy - 8), colr, 2, cv2.LINE_AA)
        for i, (lab, desc, _, col) in enumerate(CHOICES):
            cx, cy = 30 + (i % 3) * 380, 192 + (i // 3) * 260
            if config.UI_STYLE == "refined":                 # cards: key badge, title, what it does inside
                buttons.append(ui.Button((cx, cy, cx + 360, cy + 170), lab, f"pick:{i}", col, scale=0.85,
                                         sub=desc, badge=str(i + 1)))
            else:
                buttons.append(ui.Button((cx, cy, cx + 360, cy + 130), f"{i + 1}  {lab}", f"pick:{i}", col, scale=0.8))
                ui.text(canvas, desc, (cx + 180, cy + 158), 0.5, brand.STEEL, 1, anchor="c")
        sx = 40
        for m in config.SPEED_MODES:
            buttons.append(ui.Button((sx, H - 72, sx + 170, H - 24), f"SPEED {m}", f"speed:{m}",
                                     ui.SPEED_COL.get(m, ui.BTN) if m == speed else brand.NAVY_3, active=(m == speed),
                                     scale=0.55))
            sx += 185
        buttons.append(ui.Button((W - 380, H - 72, W - 215, H - 24), "CONTROLS", "ui:controls", brand.NAVY_3,
                                 scale=0.6))
        buttons.append(ui.Button((W - 200, H - 72, W - 40, H - 24), "QUIT", "quit", ui.RED, scale=0.6))
    return canvas, buttons


def _with_course(win, args):
    """Simulator race options: ask WHICH course first (the library: loops, the virtual layouts, stacked ladders...).
    The hands-free demo also offers the SHOWCASE (every course in a row, fully autonomous)."""
    if "--sim-course" not in args:
        return list(args)
    pick = pick_course(win, demo="--demo" in args)
    if pick is None:
        return None
    args = list(args)
    i = args.index("--sim-course")
    if pick == "SHOWCASE":
        args[i + 1] = SHOWCASE_COURSES[0]
        return args + ["--showcase"]
    args[i + 1] = pick
    return args


SHOWCASE_COURSES = ["aigp chicane", "oval", "aigp procedural"]   # the three courses the station shows (courselib.NAMES)


def pick_course(win, demo=False):
    """Course page: one big button per simulator course (+ SHOWCASE for the demo). Returns a name, 'SHOWCASE' or
    None (BACK)."""
    from . import courselib
    W, H = win.w, win.h
    names = (["SHOWCASE"] if demo else []) + courselib.NAMES
    while True:
        canvas = ui.blank(W, H, brand.NAVY)
        brand.draw_logo(canvas, (150, 64), 200)
        ui.text(canvas, "PICK THE COURSE", (W // 2 + 120, 58), 1.2, brand.WHITE, 2, anchor="c")
        ui.text(canvas, "the gates the simulator builds - change it any time later in GROUND CONTROL -> SIM COURSE",
                (W // 2 + 120, 92), 0.48, brand.STEEL, 1, anchor="c")
        from . import style
        style.divider(canvas, 30, W - 30, 128, brand.GOLD)
        buttons, descs = [], {}
        cols = 4
        rows = (len(names) + cols - 1) // cols
        bw = (W - 60 - 3 * 12) // 4
        bh = max(44, min(66, (H - 150 - 110) // rows - 14))     # everything fits above the description bar
        for k, n in enumerate(names):
            r, c = divmod(k, cols)
            x, y = 30 + c * (bw + 12), 146 + r * (bh + 14)
            if n == "SHOWCASE":
                lab, col = "SHOWCASE (all)", DEMO
                desc = "every showcase course in a row, hands-free: race, land, time, next course..."
            else:
                lab, desc = n.upper(), courselib.LIBRARY[n][1]
                col = (60, 110, 40) if n.startswith("ladder ") else SIMC
            buttons.append(ui.Button((x, y, x + bw, y + bh), lab, f"course:{n}", col, scale=0.6))
            descs[f"course:{n}"] = (lab, desc)
        buttons.append(ui.Button((W - 200, H - 80, W - 40, H - 28), "BACK", "back", brand.NAVY_3, scale=0.6))
        # description bar: the course under the pointer, readable (instead of tiny captions under every button)
        cv2.line(canvas, (30, H - 96), (W - 30, H - 96), brand.GOLD, 1, cv2.LINE_AA)
        m = getattr(win, "mouse", None)
        hov = next((b for b in buttons if m is not None and b.hit(*m) and b.cmd in descs), None)
        if hov is not None:
            lab, desc = descs[hov.cmd]
            ui.text(canvas, lab, (40, H - 62), 0.62, brand.GOLD, 2)
            ui.text(canvas, desc, (40, H - 32), 0.55, brand.WHITE, 1)
        else:
            ui.text(canvas, "point at a course to see what it is", (40, H - 62), 0.55, brand.STEEL, 1)
            ui.text(canvas, "green = stacked LADDERS (in at the top, out at the bottom)", (40, H - 32), 0.5,
                    brand.GOLD, 1)
        win.show(canvas, buttons)
        key = cv2.waitKey(30) & 0xFF
        cmds = win.pop_commands()
        if key == 27 or "back" in cmds or not win.visible():
            return None
        for c in cmds:
            if c.startswith("course:"):
                return c.split(":", 1)[1]
