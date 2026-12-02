"""Control-station UI: two touch-friendly windows that can each go fullscreen on their own monitor.

  TELLO CAMERA   - drone video + flight OSD, mode tabs, safety column, per-mode action bar, prompts
  GROUND STATION - laptop camera (gestures), status, people panel, race panel, live course map,
                   big mission buttons

On a Windows touch screen a tap arrives as a mouse click, so every button is a plain OpenCV mouse
target (image coordinates, so it works at any window size / fullscreen). KILL needs a double tap.
"""

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .controllers import GateBrain, ManualBrain
from .osd import AMBER, HUD, HUD2, WARN, WHITE, panel, text

from . import brand                     # HORUS | SKYWORKS theme (safety colours below stay red / green / blue)

BG = brand.NAVY
if config.UI_STYLE == "refined":        # calmer, matched tones (BGR) - safety meanings unchanged
    BTN = (74, 54, 34)                  # slate-navy
    GREEN = (84, 158, 46)               # emerald
    BLUE = (196, 122, 38)               # azure
    RED = (58, 52, 214)                 # crimson
    ORANGE_B = (36, 132, 232)           # amber
    PURPLE = (170, 78, 138)             # violet
    TEAL = (150, 136, 28)               # teal
    GREY = (84, 74, 64)                 # neutral slate for tools / toggle-off
else:
    BTN = brand.NAVY_3
    GREEN = (40, 150, 40)
    BLUE = (170, 110, 30)
    RED = (40, 40, 200)
    ORANGE_B = (0, 120, 220)
    PURPLE = (150, 60, 140)
    TEAL = (130, 130, 20)
    GREY = (74, 64, 54)                 # neutral slate (brand-tinted) for tool / toggle-off buttons


@dataclass
class Button:
    rect: tuple            # x1, y1, x2, y2 in canvas pixels
    label: str
    cmd: str
    color: tuple = BTN
    active: bool = False   # highlighted (current mode / selection)
    enabled: bool = True
    confirm: bool = False  # needs a second tap within KILL_CONFIRM_S
    scale: float = 0.6
    icon: str = ""         # "open" / "closed": section header triangle drawn left of the label
    align: str = "c"       # label "c"entred or "l"eft
    note: str = ""         # small right-aligned text inside the button (section header info)
    note_color: tuple = None
    sub: str = ""          # second, smaller line under the label (menu cards)
    badge: str = ""        # small gold number badge top-left (menu cards: the key that picks it)

    def inside(self, x, y):
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def hit(self, x, y):
        return self.enabled and self.cmd != "noop" and self.inside(x, y)


_CANVAS = {}


def blank(w, h, color=None):
    """A fresh h x w canvas in `color` (default navy). Copied from a cached one: np.full with a colour tuple took ~12 ms
    per window per frame here - a quarter of the station's drawing time."""
    color = tuple(int(c) for c in (BG if color is None else color))
    t = _CANVAS.get((w, h, color))
    if t is None:
        if config.UI_STYLE == "refined" and color == tuple(int(c) for c in BG):
            from .style import backdrop                    # gradient + glow + vignette instead of a flat fill
            t = _CANVAS[(w, h, color)] = backdrop(w, h, color)
        else:
            t = _CANVAS[(w, h, color)] = np.full((h, w, 3), color, np.uint8)
    return t.copy()


def rounded_rect(img, x1, y1, x2, y2, color, thick=-1, r=6):
    """Rectangle with rounded corners (filled when thick < 0)."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if r < 2:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        return
    corners = (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270), ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90))
    if thick < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for c, _ in corners:
            cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
        return
    for (a, b) in (((x1 + r, y1), (x2 - r, y1)), ((x2, y1 + r), (x2, y2 - r)), ((x1 + r, y2), (x2 - r, y2)),
                   ((x1, y1 + r), (x1, y2 - r))):
        cv2.line(img, a, b, color, thick, cv2.LINE_AA)
    for c, a0 in corners:
        cv2.ellipse(img, c, (r, r), 0, a0, a0 + 90, color, thick, cv2.LINE_AA)


def _luma(c):
    return 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]


def _draw_button_refined(img, b, armed=False):
    """The refined look (tello_core/style.py): drop shadow, top-lit gradient, gold rim when active, cached sprite."""
    from . import style
    x1, y1, x2, y2 = (int(v) for v in b.rect)
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 6:
        return
    col = b.color
    if not b.enabled:                                   # dimmed: sinks into the background, no shadow
        col = tuple(int(0.35 * c + 0.65 * n) for c, n in zip(b.color, BG))
    if b.active:
        col = style.lighten(col, 0.18)
    if armed:
        col = (40, 40, 230) if style.pulse(0.25) else (30, 120, 235)
    label = "TAP AGAIN" if armed else b.label
    pad = 22 if b.icon else 8
    from .icons import for_button
    glyph = "" if (b.icon or b.align == "l" or not config.UI_ICONS) else for_button(b.cmd, b.label)
    if glyph and label.replace(" ", "") == "[]":              # the fullscreen button: the icon says it all
        label = ""
    gw = 0
    if glyph and not b.sub:
        gw = int(min(28, h * 0.48)) + 9                         # room the icon takes beside the label
        (tw0, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, b.scale, 2 if b.scale >= 0.42 else 1)
        if h < 30 or tw0 + gw > w - 14:                         # small button: the label alone reads better
            glyph, gw = "", 0
    thick = 2 if b.scale >= 0.42 else 1
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, b.scale, thick)
    while tw > w - pad - 6 - gw and b.scale > 0.3:
        b.scale -= 0.04
        thick = 2 if b.scale >= 0.42 else 1
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, b.scale, thick)
    if not b.enabled:
        fg = (128, 120, 112)
    else:
        fg = brand.NAVY if _luma(col) > 165 else WHITE
    sp = style.button_sprite(w, h, tuple(int(c) for c in col), label, b.scale, fg, active=b.active,
                             enabled=b.enabled, armed=armed, icon=b.icon, align=b.align, note=b.note,
                             note_color=b.note_color, accent=brand.GOLD, pad=pad, sub=b.sub, badge=b.badge,
                             glyph=glyph)
    style.blit(img, sp, x1 - style.SHADOW, y1 - style.SHADOW)


def draw_button(img, b, armed=False):
    if config.UI_STYLE == "refined":
        return _draw_button_refined(img, b, armed)
    x1, y1, x2, y2 = b.rect
    live = b.enabled and b.cmd != "noop"
    col = b.color
    if not b.enabled:                                   # dimmed: darker and pulled toward the navy background
        col = tuple(int(0.32 * c + 0.45 * n) for c, n in zip(b.color, BG))
    if b.active:
        col = tuple(min(255, int(c * 1.35) + 28) for c in col)
    if armed:
        col = (0, 0, 255) if int(time.time() * 6) % 2 else (0, 200, 255)
    rounded_rect(img, x1, y1, x2, y2, col, -1)
    edge = WHITE if (b.active or armed) else tuple(min(255, int(c * 1.25) + 34) for c in col)
    rounded_rect(img, x1, y1, x2, y2, edge, 2 if (b.active or armed) else 1)
    label = "TAP AGAIN" if armed else b.label
    pad = 22 if b.icon else 8
    thick = 2 if b.scale >= 0.42 else 1
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, b.scale, thick)
    while tw > (x2 - x1) - pad - 6 and b.scale > 0.3:
        b.scale -= 0.04
        thick = 2 if b.scale >= 0.42 else 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, b.scale, thick)
    if not b.enabled:
        fg = (120, 120, 120)
    else:
        fg = brand.NAVY if _luma(col) > 165 else WHITE    # dark text on bright fills (the yellow active chips)
    cy = (y1 + y2) // 2
    if b.icon:                                          # section header: > closed, v open
        s = max(4, min(7, (y2 - y1) // 5))
        cx = x1 + 12
        pts = ([(cx - s, cy - s), (cx + s, cy - s), (cx, cy + s)] if b.icon == "open"
               else [(cx - s // 2 - 1, cy - s), (cx + s - 1, cy), (cx - s // 2 - 1, cy + s)])
        cv2.fillPoly(img, [np.array(pts, np.int32)], brand.GOLD if live else fg, cv2.LINE_AA)
    x = x1 + pad if b.align == "l" else (x1 + x2) // 2 - tw // 2 + (pad - 8) // 2
    cv2.putText(img, label, (int(x), cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, b.scale, fg, thick, cv2.LINE_AA)
    if b.note:                       # (drawn here: text drawn on the canvas under a button is covered by it)
        (nw, nh), _ = cv2.getTextSize(b.note, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        if x + tw + 16 < x2 - 10 - nw:
            cv2.putText(img, b.note, (x2 - 10 - nw, cy + nh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        b.note_color or WHITE, 1, cv2.LINE_AA)


def draw_tooltip(img, tip, x, y, max_chars=46):
    """Navy box with a gold edge next to the pointer, wrapped to a few lines, kept inside the image."""
    words, lines, cur = tip.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    sc = 0.5
    tw = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0] for s in lines)
    bw, bh = tw + 20, 22 * len(lines) + 14
    H, W = img.shape[:2]
    bx = min(max(4, x + 16), W - bw - 4)
    by = y + 22 if y + 22 + bh < H - 4 else max(4, y - bh - 10)
    from . import style
    if config.UI_STYLE == "refined":
        style.glass(img, bx, by, bx + bw, by + bh, tint=brand.NAVY_2, alpha=0.88, r=10, rim=brand.GOLD, rim_alpha=0.5)
    else:
        sub = img[by:by + bh, bx:bx + bw]
        img[by:by + bh, bx:bx + bw] = (sub * 0.15 + np.array(brand.NAVY_2) * 0.85).astype(np.uint8)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), brand.GOLD, 1, cv2.LINE_AA)
    for i, s in enumerate(lines):
        text(img, s, (bx + 10, by + 24 + 22 * i), sc, WHITE, 1)


class TouchWindow:
    def __init__(self, name, size, headless=False):
        """headless: no OpenCV window - show() keeps the canvas, click() taps a button (UI tests / ui_monkey)."""
        self.name = name
        self.w, self.h = size
        self.headless = headless
        if not headless:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, self.w, self.h)
            cv2.setMouseCallback(name, self._mouse)
        self.buttons = []
        self.clicks = []
        self.armed = {}
        self.fullscreen = False
        self.canvas = None                # last canvas shown (headless: what a screenshot would see)
        self.mouse = None                 # last pointer position (image px) - hover tooltips
        self.mouse_t = 0.0
        self.hover_cmd, self.hover_t0 = None, 0.0

    def click(self, x, y):
        """A tap at image pixel (x, y), exactly as the mouse callback queues it."""
        self._mouse(cv2.EVENT_LBUTTONDOWN, int(x), int(y), 0, None)

    def _mouse(self, ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((x, y))
            self.hover_t0 = time.time() + 30.0            # a click hides the tooltip until the pointer moves on
        elif ev == cv2.EVENT_MOUSEMOVE:
            if self.mouse is None or abs(x - self.mouse[0]) + abs(y - self.mouse[1]) > 2:
                self.mouse_t = time.time()
            self.mouse = (x, y)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if not self.headless:
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)

    def pop_commands(self):
        out, now = [], time.time()
        clicks, self.clicks = self.clicks, []
        for x, y in clicks:
            for b in reversed(self.buttons):              # topmost (drawn last) first
                if not b.inside(x, y):
                    continue
                if not b.hit(x, y):
                    break                                 # a dimmed button takes the tap - never the one under it
                if b.cmd == "ui:fullscreen":
                    self.toggle_fullscreen()
                elif b.confirm and self.armed.get(b.cmd, 0) < now:
                    self.armed[b.cmd] = now + config.KILL_CONFIRM_S
                else:
                    self.armed.pop(b.cmd, None)
                    out.append(b.cmd)
                break
        return out

    def show(self, canvas, buttons):
        self.buttons = buttons
        now = time.time()
        for b in buttons:
            draw_button(canvas, b, armed=self.armed.get(b.cmd, 0) > now)
        self._tooltip(canvas, buttons, now)
        self.canvas = canvas
        if not self.headless:
            cv2.imshow(self.name, canvas)

    def _tooltip(self, canvas, buttons, now):
        """Mouse resting on a button for TOOLTIP_DELAY_S -> a short description box by the pointer."""
        if self.mouse is None or now - self.mouse_t > 8.0:      # no hover events once the pointer leaves
            self.hover_cmd = None
            return
        x, y = self.mouse
        b = next((b for b in reversed(buttons) if b.hit(x, y)), None)
        if b is None:
            self.hover_cmd = None
            return
        if b.cmd != self.hover_cmd:
            self.hover_cmd, self.hover_t0 = b.cmd, now
            return
        if now - self.hover_t0 < config.TOOLTIP_DELAY_S:
            return
        from .controls import tip_for
        tip = tip_for(b.cmd, b.label)
        if tip:
            draw_tooltip(canvas, tip, x, y)

    def close(self):
        if not self.headless:
            try:
                cv2.destroyWindow(self.name)
            except cv2.error:
                pass

    def visible(self):
        if self.headless:
            return True
        try:
            return cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False


# ---------------------------------------------------------------- shared pieces
MODE_STYLE = {"MANUAL": BTN, "GATE-RUN": ORANGE_B, "SHOW": (150, 60, 170)}
MODE_LABEL = {"MANUAL": "MANUAL", "GATE-RUN": "RACE GATES", "SHOW": "SHOWS"}


class CloudWindow(TouchWindow):
    """The 3D MAP window: the room's point cloud large - drag to turn it, mouse wheel to zoom, double-click for the
    slow automatic orbit again. Its buttons work like any other window's."""

    def __init__(self, name, size, headless=False):
        super().__init__(name, size, headless)
        self.view = {"az": None, "el": 30.0, "zoom": 1.0}
        self._drag = None

    def _mouse(self, ev, x, y, flags, param):
        super()._mouse(ev, x, y, flags, param)
        v = self.view
        if ev == cv2.EVENT_LBUTTONDOWN:
            self._drag = (x, y, v.get("az_now", 0.0) if v["az"] is None else v["az"], v["el"])
        elif ev == cv2.EVENT_MOUSEMOVE and self._drag is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            x0, y0, az0, el0 = self._drag
            if abs(x - x0) + abs(y - y0) > 3:                  # a drag, not a tap
                v["az"] = (az0 - (x - x0) * 0.4) % 360.0
                v["el"] = max(5.0, min(85.0, el0 + (y - y0) * 0.3))
        elif ev == cv2.EVENT_LBUTTONUP:
            self._drag = None
        elif ev == cv2.EVENT_MOUSEWHEEL:
            d = (flags >> 16) & 0xFFFF                         # the wheel delta (signed 16 bit in the high word)
            d = d - 0x10000 if d >= 0x8000 else d
            v["zoom"] = max(0.25, min(4.0, v["zoom"] * (0.88 if d > 0 else 1.14)))
        elif ev == cv2.EVENT_LBUTTONDBLCLK:
            v.update(az=None, el=30.0, zoom=1.0)


CLOUD_WIN = (1100, 760)


def cloud_page(core, view, max_pts=60000):
    """The 3D MAP window's picture + buttons."""
    from .hud import _cloud_draw
    W, H = CLOUD_WIN
    canvas = blank(W, H)
    _cloud_draw(canvas, (0, 44, W, H), core, time.time(), max_pts=max_pts, view=view)
    text(canvas, "3D MAP - drag to turn, mouse wheel to zoom, double-click = auto orbit", (12, 28), 0.55, brand.GOLD, 1)
    bw = 150
    buttons = [Button((W - 3 * (bw + 8), 6, W - 2 * (bw + 8) - 8, 38), "COLOURS " + config.STATION_CLOUD_COLOUR,
                      "ui:cloudcol", BTN, scale=0.45),
               Button((W - 2 * (bw + 8), 6, W - (bw + 8) - 8, 38), "SAVE 3D", "ui:cloudsave", BTN, scale=0.45),
               Button((W - (bw + 8), 6, W - 8, 38), "CLOSE", "ui:cloudwin", GREY, scale=0.45)]
    return canvas, buttons


def visible_modes(core):
    """The mode tabs: [(brain name, tab label, active)] - MANUAL, RACE GATES and (real drone) SHOWS."""
    out = []
    sim = bool(getattr(core.drone, "is_sim", False))
    for n in core.brains:
        if n == "SHOW" and sim and n != core.active:
            continue                                     # shows are flips: real drone only (the simulator can't flip)
        out.append((n, MODE_LABEL.get(n, n), n == core.active))
    return out


def mode_tabs(core, x, y, w, h, gap=6):
    modes = visible_modes(core)
    bw = (w - gap * (len(modes) - 1)) // max(len(modes), 1)
    return [Button((x + i * (bw + gap), y, x + i * (bw + gap) + bw, y + h), lab, f"brain:{n}",
                   MODE_STYLE.get(n, BTN), active=act) for i, (n, lab, act) in enumerate(modes)]


SPEED_COL = {"SLOW": (40, 140, 40), "NORMAL": (0, 150, 200), "FAST": (40, 40, 200), "SPORT": (170, 30, 160)}


def speed_buttons(core, x, y, w, h, gap=4):
    names = list(config.SPEED_MODES)
    bw = (w - gap * (len(names) - 1)) // len(names)
    return [Button((x + i * (bw + gap), y, x + i * (bw + gap) + bw, y + h), n if n != "NORMAL" else "NORM",
                   f"speed:{n}", SPEED_COL.get(n, BTN) if n == core.speed_mode else (55, 55, 60),
                   active=(n == core.speed_mode), scale=0.5) for i, n in enumerate(names)]


def safety_buttons(st, x, y, w, h=56, gap=8):
    flying = st.is_flying
    items = [("TAKEOFF", "takeoff", GREEN, not flying), ("LAND", "land", BLUE, True),     # LAND never dimmed
             ("HOVER / ABORT", "hover", TEAL, flying), ("RETURN HOME", "rth", (120, 90, 30), flying),
             ("CANCEL ALL", "do:cancel", (90, 90, 90), True), ("KILL MOTORS", "kill", RED, True)]
    out = []
    for i, (lab, cmd, col, en) in enumerate(items):
        yy = y + i * (h + gap)
        out.append(Button((x, yy, x + w, yy + h), lab, cmd, col, enabled=en, confirm=(cmd == "kill")))
    return out


def context_buttons(core, res, rec_on, x, y, w, h, gap=6):
    """Per-mode action bar."""
    b = core.brain
    ov = res.out.overlay
    items = []
    if isinstance(b, ManualBrain):
        fm = b.sp.mode
        modes = [("ANGLE", "flightmode:ANGLE", GREEN if fm == "ANGLE" else BTN),
                 ("HORIZON", "flightmode:HORIZON", (0, 150, 170) if fm == "HORIZON" else BTN),
                 ("ACRO*", "flightmode:ACRO", RED if fm == "ACRO" else BTN)]
        ar = getattr(core, "ar", None)
        if ar is not None and ar.active:                       # flying the VIRTUAL course yourself
            items = modes + [("RESTART (Y)", "ar:restart", GREEN), ("BUILD HERE", "ar:here", BLUE),
                             (ar.layout.upper(), "ar:next", TEAL), ("AUTO RACE", "ar:auto", ORANGE_B),
                             ("GATES OFF (K)", "ar", RED)]
        else:
            items = [("FLIP FWD", "flip:f", PURPLE), ("FLIP BACK", "flip:b", PURPLE), ("FLIP LEFT", "flip:l", PURPLE),
                     ("FLIP RIGHT", "flip:r", PURPLE)] + modes + [("VIRTUAL GATES (K)", "ar", BTN)]
    elif isinstance(b, GateBrain):
        ar = getattr(core, "ar", None)
        on = ar is not None and ar.active
        d = getattr(core, "director", None)
        racing = d is not None and d.active
        items = [("RACE GO (3-2-1)" if not on else "VIRTUAL RACE GO", "race:go" if not on else "race:virtual", GREEN)
                 if not racing else ("STOP RACE", "hover", RED),
                 ("PAUSE", "gesture:FIST", BTN), ("SPEED -", "do:speed-", BTN),
                 (f"SPEED {b.speed} +", "do:speed+", BTN),          # (a separate STOP = HOVER: it's in the column)
                 ("VIRTUAL: ON" if on else "VIRTUAL GATES (K)", "ar", PURPLE if on else BTN)]
        if on:
            items += [("FLY MANUAL", "ar:manual", BLUE), ("RESTART (Y)", "ar:restart", GREEN),
                      ("BUILD HERE", "ar:here", BLUE), (ar.layout.upper(), "ar:next", TEAL)]
    elif getattr(b, "name", "") == "SHOW":                    # choreography
        from .choreo import ROUTINES
        items = [(f"SHOW {n}: {ROUTINES[n][0]}", f"show:{n}", (150, 60, 170) if b.show == n else (90, 50, 110))
                 for n in sorted(ROUTINES)]
        items += [("STOP SHOW", "show:stop", RED), ("LAND", "land", BLUE)]
    items.append(("REC DATA" if not rec_on else "REC  ON", "rec", RED if rec_on else (60, 60, 60)))
    n = len(items)
    bw = (w - gap * (n - 1)) // max(n, 1)
    out = []
    for i, (lab, cmd, col) in enumerate(items):
        out.append(Button((x + i * (bw + gap), y, x + i * (bw + gap) + bw, y + h), lab, cmd, col,
                          enabled=cmd != "noop", active=(cmd == "rec" and rec_on)))
    return out


def prompt_buttons(prompt, x, y, w, h=64, gap=10):
    n = len(prompt)
    bw = (w - gap * (n - 1)) // n
    cols = [GREEN, TEAL, PURPLE, ORANGE_B, (90, 90, 90)]
    return [Button((x + i * (bw + gap), y, x + i * (bw + gap) + bw, y + h), lab, cmd, cols[i % len(cols)], scale=0.75)
            for i, (lab, cmd) in enumerate(prompt)]


# ---------------------------------------------------------------- drone camera window
def drone_view(disp, core, res, rec_on=False):
    """disp: camera frame with the flight OSD already drawn (FRAME_W x FRAME_H)."""
    W, H = config.DRONE_WIN_SIZE
    fw, fh = config.FRAME_W, config.FRAME_H
    canvas = blank(W, H)
    top, side_x = 50, fw + 10
    canvas[top:top + fh, 0:fw] = disp
    st = res.state
    buttons = mode_tabs(core, 8, 6, fw - 16 - 128, 38)
    buttons.append(Button((fw - 136, 6, fw - 8, 44), "CONTROLS (I)", "ui:controls", brand.NAVY_3, scale=0.5))
    buttons.append(Button((W - 60, 6, W - 8, 44), "[ ]", "ui:fullscreen", (60, 60, 60)))
    buttons += speed_buttons(core, side_x, 6, W - 68 - side_x, 38)
    buttons += safety_buttons(st, side_x, top + 6, W - side_x - 8)
    # under the safety column: PREFLIGHT, simulator SWAP BATTERY / RESET, then the side info
    y0 = top + 6 + 6 * 64 + 8
    buttons.append(Button((side_x, y0, W - 8, y0 + 40), "RUN PREFLIGHT CHECKLIST", "ui:preflight", (40, 110, 40),
                          scale=0.5, enabled=not st.is_flying))
    y1 = y0 + 46
    if getattr(core.drone, "is_sim", False):
        half = (W - 8 - side_x - 6) // 2
        buttons.append(Button((side_x, y1, side_x + half, y1 + 40), "SWAP BATTERY", "sim:battery", (40, 120, 150),
                              scale=0.45, enabled=not st.is_flying))
        buttons.append(Button((side_x + half + 6, y1, W - 8, y1 + 40), "RESET SIM", "sim:reset", (110, 60, 120),
                              scale=0.45))
        y1 += 46
    # the way back: the classic look has no course picker / VIEW chips - one tap returns to the clean FLIGHT HUB
    buttons.append(Button((side_x, y1, W - 8, y1 + 40), "CLEAN HUB  (courses, view)", "ui:hudstyle", (110, 80, 30),
                          scale=0.45))
    y1 += 46
    panel(canvas, side_x, y1, W - 8, top + fh, 0.0)
    logo_w = min(170, W - side_x - 20)
    _side_info(canvas, core, res, side_x + 6, y1 + 20, W - side_x - 14,
               max_lines=max(1, (top + fh - 112 - (y1 + 20)) // 24))
    text(canvas, "I = CONTROLS   SPACE = KILL", (side_x + 6, top + fh - 106), 0.45, brand.GOLD, 1)
    brand.draw_logo(canvas, ((side_x + W - 8) // 2, top + fh - 52), logo_w)
    # per-mode action bar
    buttons += context_buttons(core, res, rec_on, 8, top + fh + 8, W - 16, H - (top + fh + 8) - 6)
    # follow-me prompt over the bottom of the video
    prompt = res.out.overlay.get("prompt")
    if prompt:
        panel(canvas, 0, top + fh - 108, fw, top + fh, 0.55)
        text(canvas, res.status, (fw // 2, top + fh - 84), 0.7, AMBER, 2, anchor="c")
        buttons += prompt_buttons(prompt, 30, top + fh - 72, fw - 60)
    return canvas, buttons


def _side_info(img, core, res, x, y, w, max_lines=8):
    ov = res.out.overlay
    lines = []
    if "race" in ov:
        r = ov["race"]
        lines.append((f"RACE  lap {r['lap']}/{r['laps'] or '-'}  gates {r['passes']}", AMBER))
        if r.get("lap_time") is not None:
            lines.append((f"lap {r['lap_time']:.1f}s  best {r['best']:.1f}s" if r.get("best") else f"lap {r['lap_time']:.1f}s", HUD))
    if "score" in ov:
        s = ov["score"]
        lines.append((f"{ov.get('lock_action', '')}  touch {s['TOUCH']} ram {s['RAM']} tag {s['TAG']}", HUD2))
    tgt = res.out.target
    if tgt is not None:
        d = res.out.target_dist
        lines.append((f"TARGET {tgt.cls} #{tgt.track_id}" + (f" {d / 100:.1f}m" if d else ""), HUD))
    vel = core.odom.vel_live
    lines.append((f"VEL {'live' if vel else ('cmd (no telem)' if vel is False else '?')}", HUD2))
    for i, (s, c) in enumerate(lines[:max_lines]):
        text(img, s[:34], (x, y + i * 24), 0.48, c)


# ---------------------------------------------------------------- ground station window (laptop = GCS)
def _box(img, x1, y1, x2, y2, title, col=brand.GOLD):
    if config.UI_STYLE == "refined":
        from .style import card
        card(img, x1, y1, x2, y2, brand.NAVY_2)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), brand.NAVY_2, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 90, 120), 1)
    text(img, title, (x1 + 10, y1 + 22), 0.55, col, 2)


def _grid_buttons(items, x, y, w, h, cols, gap=6, scale=0.55):
    """items: (label, cmd, colour, active) laid out left->right, top->bottom."""
    out = []
    bw = (w - gap * (cols - 1)) // cols
    for k, (lab, cmd, col, act) in enumerate(items):
        r, c = divmod(k, cols)
        x1, y1 = x + c * (bw + gap), y + r * (h + gap)
        out.append(Button((x1, y1, x1 + bw, y1 + h), lab, cmd, col, active=act, enabled=cmd != "noop", scale=scale))
    return out


DETECTORS = [("AUTO", "auto"), ("ONE COLOUR", "color"), ("AI FUSED", "fused")]
PROFILES = [("SMALL 60", "small"), ("AIGP 150", "aigp")]
OBJECTS = [("OBJECTS: FAST", "fast"), ("OBJECTS: ACCURATE", "accurate"), ("OBJECTS: ANY (YOLOE)", "any")]


def station_view(cam, core, res, g_raw, g_prog, gestures_on, pad_name, rec_on, fps, sections=None):
    """Laptop GROUND CONTROL STATION: live map (real + virtual gates), race, courses, status, safety. The other window
    (FLIGHT HUB) is the flying view. config.STATION_STYLE: "clean" (streamlined) or "classic" (every option)."""
    view = _station_view_classic if config.STATION_STYLE == "classic" else _station_view_clean
    return view(cam, core, res, g_raw, g_prog, gestures_on, pad_name, rec_on, fps, sections)


def _station_view_classic(cam, core, res, g_raw, g_prog, gestures_on, pad_name, rec_on, fps, sections=None):
    """The classic GROUND CONTROL: every option on screen (RACE, SIM COURSE, VIRTUAL RACE, DETECTION sections)."""
    W, H = config.STATION_WIN_SIZE
    canvas = blank(W, H)
    st = res.state
    # ---- top bar: mode tabs (left), tools laid out from the right edge - nothing overlaps (CONTROLS and PREFLIGHT
    # used to sit UNDER the gesture buttons and could not be tapped)
    gon = config.GESTURES_ON
    tools = [("[ ]", "ui:fullscreen", GREY, 48, False, True),
             ("HELP (I)", "ui:controls", BTN, 92, False, True),
             ("PREFLIGHT", "ui:preflight", (40, 110, 40), 104, False, not st.is_flying),
             ("LAPTOP CAM " + ("ON" if gestures_on and gon else "OFF"), "ui:gestures" if gon else "noop",
              GREEN if gestures_on and gon else GREY, 120, gestures_on and gon, gon),
             ("GESTURES " + ("ON" if gon else "OFF"), "ui:gestures_all", GREEN if gon else GREY, 118, gon, True),
             ("FLIGHT LOG", "ui:flightlog", (110, 80, 30), 98, False, True),
             ("REC ON" if rec_on else "REC DATA", "rec", RED if rec_on else GREY, 92, rec_on, True)]
    top, x = [], W - 8
    for lab, cmd, col, bw, act, en in tools:
        top.append(Button((x - bw, 6, x, 44), lab, cmd, col, active=act, enabled=en, scale=0.45))
        x -= bw + 6
    buttons = mode_tabs(core, 8, 6, x - 14, 38) + top

    # ---- big live map (left)
    mx1, my1, mx2, my2 = 8, 52, 700, 640
    course_map(canvas, (mx1, my1, mx2, my2), core, res)
    d_img = getattr(core, "depth_img", None)                  # obstacle sensing: depth view + corridor clearances
    if d_img is not None and config.OBSTACLE_AVOID != "off":
        from .depth import depth_colour
        iw, ih = 224, 168
        x0, y0 = mx2 - iw - 6, my1 + 26
        canvas[y0:y0 + ih, x0:x0 + iw] = depth_colour(d_img, (iw, ih))
        from .style import frame
        frame(canvas, x0, y0, x0 + iw, y0 + ih, brand.GOLD, r=4, alpha=0.6)
        cl = core.obstacle or {}
        txt = "  ".join(f"{k[0].upper()} {v / 100:.1f}m" if v < 9000 else f"{k[0].upper()} clear"
                        for k, v in cl.items())
        text(canvas, f"DEPTH ({core.obstacle_src or '-'})  {config.OBSTACLE_AVOID.upper()}", (x0 + 4, y0 + 16), 0.42,
             brand.WHITE)
        text(canvas, txt, (x0 + 4, y0 + ih - 6), 0.42, brand.WHITE)
    if gestures_on and cam is not None:                       # small laptop-camera inset only when it's used
        iw, ih = 224, 168
        canvas[my2 - ih - 6:my2 - 6, mx1 + 6:mx1 + 6 + iw] = cv2.resize(cam, (iw, ih))
        text(canvas, f"HAND {g_raw.value}", (mx1 + 12, my2 - ih), 0.45, WHITE)

    rx1, rx2 = 708, W - 8
    rw = rx2 - rx1
    # ---- status
    _box(canvas, rx1, 52, rx2, 166, f"[{MODE_LABEL.get(core.active, core.active)}]")
    text(canvas, res.status[:46], (rx1 + 10, 74 + 22), 0.55, res.color, 2)
    fl = "FLYING" if st.is_flying else ("LANDED" if not st.busy else st.busy.upper())
    text(canvas, f"{fl}  BAT {st.battery:.0f}%  ALT {st.height:.0f}cm  {int(st.flight_time)}s  {'SIM' if core.drone.is_sim else 'TELLO'}",
         (rx1 + 10, 122), 0.48, WHITE)
    od = core.odom
    sig = getattr(od, "sigma", 0.0)
    text(canvas, f"POS +-{sig:.0f}cm  fixes {getattr(od, 'fixes', 0)}   CMD {core.last_cmd}"[:62], (rx1 + 10, 144), 0.42,
         (80, 220, 80) if sig < 30 else ((0, 200, 255) if sig < 80 else WARN))
    if res.warnings:
        text(canvas, res.warnings[0][:44], (rx1 + 10, 162), 0.45, WARN, 2)
    buttons += speed_buttons(core, rx2 - 230, 58, 222, 28)
    brand.draw_logo(canvas, (rx2 - 66, 128), 116)

    # ---- collapsible sections (tap a header to open / close): RACE, SIM COURSE, VIRTUAL RACE, DETECTION
    secs = sections if sections is not None else {"race": True, "virtual": True, "simcourse": True, "detection": False}
    _LAYOUT.update(keys=[k for k in SEC_ORDER if core.drone.is_sim or k != "simcourse"], heights=SEC_HEIGHT,
                   avail=SEC_BOTTOM - SEC_TOP, closed=32)
    y = 174
    y = _sec_race(canvas, buttons, core, secs, rx1, rx2, y)
    if core.drone.is_sim:
        y = _sec_simcourse(canvas, buttons, core, secs, rx1, rx2, y)
    y = _sec_virtual(canvas, buttons, core, secs, rx1, rx2, y)
    _sec_detection(canvas, buttons, core, res, secs, rx1, rx2, y)

    # ---- safety row (big) - same enabled rules as the FLIGHT HUB rail (LAND, CANCEL and KILL always live: if the
    # telemetry ever says "landed" while it is not, LAND must still go through)
    flying, busy = st.is_flying, bool(st.busy)
    srow = [("TAKEOFF", "takeoff", GREEN, not flying and not busy), ("LAND", "land", BLUE, True),
            ("HOVER", "hover", TEAL, flying), ("RTH", "rth", (120, 90, 30), flying),
            ("PAD LAND", "padland", (100, 80, 40), flying), ("CANCEL", "do:cancel", (90, 90, 90), True),
            ("KILL", "kill", RED, True)]
    bw = (W - 16 - 6 * 6) // 7
    for i, (lab, cmd, col, en) in enumerate(srow):
        x1 = 8 + i * (bw + 6)
        buttons.append(Button((x1, 652, x1 + bw, H - 30), lab, cmd, col, enabled=en, confirm=(cmd == "kill"),
                              scale=0.75))
    prompt = res.out.overlay.get("prompt")
    if prompt:
        panel(canvas, mx1, my2 - 96, mx2, my2, 0.6)
        buttons += prompt_buttons(prompt, mx1 + 10, my2 - 80, mx2 - mx1 - 20, h=70)
    text(canvas, "GROUND CONTROL - map / race / courses / detection.  Fly from the FLIGHT HUB window.  "
                 + " ".join(f"{k}{v:.0f}" for k, v in fps.items()), (8, H - 10), 0.42, HUD2)
    return canvas, buttons


SEC_BOTTOM = 640
SEC_TOP = 174
SEC_ORDER = ["race", "simcourse", "virtual", "detection"]
SEC_HEIGHT = {"race": 32 + 100, "simcourse": 32 + 120, "virtual": 32 + 138, "detection": 32 + 152}   # open, incl. header
_LAYOUT = {"keys": [], "heights": SEC_HEIGHT, "avail": SEC_BOTTOM - SEC_TOP, "closed": 32}   # what the last frame showed


def fit_sections(secs, opened, is_sim=True):
    """GROUND CONTROL accordion: opening a section closes the others (furthest first) until everything open fits -
    a section that did not fit used to open to NOTHING (the DETECTION header looked dead). Works on the sections the
    last frame showed (they depend on the look, the mode and simulator / real drone)."""
    keys = list(_LAYOUT["keys"]) or [k for k in SEC_ORDER if is_sim or k != "simcourse"]
    height, closed = _LAYOUT["heights"], _LAYOUT["closed"]
    _LAYOUT["opened"] = opened

    def used():
        return sum(height.get(k, closed) if secs.get(k) else closed for k in keys)
    i = keys.index(opened) if opened in keys else 0
    for k in sorted(keys, key=lambda k: -abs(keys.index(k) - i)):
        if used() <= _LAYOUT["avail"]:
            break
        if k != opened and secs.get(k):
            secs[k] = False
    return secs


def _sec_header(canvas, buttons, key, title, secs, rx1, rx2, y, info="", col=None):
    open_ = secs.get(key, False)
    buttons.append(Button((rx1, y, rx2, y + 28), title, f"ui:sec:{key}", brand.NAVY_3 if open_ else brand.NAVY_2,
                          scale=0.5, icon="open" if open_ else "closed", align="l", note=info[:48],
                          note_color=col or WHITE))
    return open_, y + 32


_BOARD = {}


def _leaderboard(course, sim, path):
    """Leaderboard for the RACE section, re-read only when the results file changes (it was read every frame)."""
    import os
    from .racedirector import leaderboard
    try:
        m = os.path.getmtime(path)
    except OSError:
        m = None
    k = (course, sim, path, m)
    if k not in _BOARD:
        _BOARD.clear()
        _BOARD[k] = leaderboard(course, 3, path=path, sim=sim)
    return _BOARD[k]


def _sec_race(canvas, buttons, core, secs, rx1, rx2, y):
    d = getattr(core, "director", None)
    course = d.course_name() if d is not None else "-"
    open_, y = _sec_header(canvas, buttons, "race", "RACE", secs, rx1, rx2, y,
                           (d.phase if d is not None and d.phase != "IDLE" else course), AMBER)
    if not open_ or y + 100 > SEC_BOTTOM + 4:
        return y
    active = d is not None and d.active
    sim = bool(getattr(core.drone, "is_sim", False))
    items = [("RACE GO (3-2-1)", "race:go" if not active else "noop", GREEN, False),
             ("VIRTUAL RACE GO", "race:virtual" if not active else "noop", ORANGE_B, False),
             ("STOP RACE", "hover" if active else "noop", RED, False)]
    if sim:                                              # hands-free: every showcase course in a row
        items.append(("SHOWCASE: " + ("ON" if config.SHOWCASE else "OFF"), "ui:showcase", TEAL, bool(config.SHOWCASE)))
    buttons += _grid_buttons(items, rx1 + 4, y, rx2 - rx1 - 8, 40, len(items), scale=0.48)
    y += 46
    board = _leaderboard(course, sim, d.path) if d is not None else []
    if d is not None and d.result:
        r = d.result
        laps = r.get("laps") or []
        sp = getattr(core, "race_splits", None) or ()
        tail = (f"laps {', '.join(f'{x:.1f}' for x in laps[:4])}" if len(laps) > 1 else
                ("splits " + " ".join(f"{s:.1f}" for _, s in list(sp)[-7:])) if sp else f"gates {r.get('gates', 0)}")
        tail += (f"   contacts {r['contacts']}" if r.get("contacts") else "") + ("   CRASHED" if r.get("crashed") else "")
        text(canvas, f"last: {r['status']}  {r['total'] if r['total'] is not None else '-'} s   {tail}",
             (rx1 + 10, y + 16), 0.45, WHITE, 1)
    else:
        text(canvas, "RACE GO: countdown -> take off -> race -> land -> time saved", (rx1 + 10, y + 16), 0.45, HUD2, 1)
    text(canvas, "best: " + ("   ".join(f"{i + 1}. {b['total']:.1f}s" for i, b in enumerate(board)) or "no finished runs yet"),
         (rx1 + 10, y + 40), 0.45, brand.GOLD, 1)
    return y + 54


def _sec_simcourse(canvas, buttons, core, secs, rx1, rx2, y):
    from . import courselib
    w = getattr(core.drone, "world", None)
    cur = getattr(w, "course_name", None) or config.SIM_COURSE or f"({config.SIM_SCENE})"
    pick = getattr(core, "sim_course_pick", None) or (cur if cur in courselib.LIBRARY else courselib.NAMES[0])
    pending = getattr(core, "sim_course_pending", None)
    open_, y = _sec_header(canvas, buttons, "simcourse", "SIM COURSE", secs, rx1, rx2, y,
                           f"loading {pending} after landing" if pending else f"now: {cur}", AMBER if pending else HUD2)
    if not open_ or y + 120 > SEC_BOTTOM + 4:
        return y
    landed = not core.state.is_flying if core.state is not None else True
    items = [("<", "simcourse:prev", TEAL, False), (pick.upper(), "noop", GREY, pick == cur),
             (">", "simcourse:next", TEAL, False),
             ("LOAD" if landed else "LAND + LOAD", f"simcourse:{pick}", GREEN, False)]
    bw = rx2 - rx1 - 8
    widths = [0.12, 0.46, 0.12, 0.30]
    x = rx1 + 4
    for (lab, cmd, col, act), f in zip(items, widths):
        ww = int(bw * f) - 4
        buttons.append(Button((x, y, x + ww, y + 38), lab, cmd, col, active=act, scale=0.48))
        x += ww + 4
    y += 44
    row = [("NEW RANDOM", "simcourse:random", (40, 120, 60), False),
           ("NEW RANDOM + GO", "simcourse:random+go", GREEN, False),
           ("ALL COURSES...", "ui:courses", BTN, False),
           ("PLAYGROUND", "simcourse:playground", (110, 80, 40), cur == "playground")]
    buttons += _grid_buttons(row, rx1 + 4, y, bw, 34, 4, scale=0.45)
    desc = "people, objects, gates, pads - every mode" if pick == "playground" else courselib.LIBRARY[pick][1]
    text(canvas, desc[:70], (rx1 + 10, y + 56), 0.42, WHITE, 1)
    return y + 66


def _sec_virtual(canvas, buttons, core, secs, rx1, rx2, y):
    ar = getattr(core, "ar", None)
    on = ar is not None and ar.active
    flying = core.state is not None and core.state.is_flying
    stats = "off - take off, then GATES ON (K)" if not flying else "off - GATES ON (K) builds them in front"
    if ar is not None and on:
        stats = (f"FINISHED {sum(ar.laps):.1f}s" if ar.finished else
                 f"{len(ar.gates)} gates  next {ar.next + 1}  pass {ar.passes}  miss {ar.misses}")
    open_, y = _sec_header(canvas, buttons, "virtual", "VIRTUAL RACE", secs, rx1, rx2, y, stats,
                           (0, 255, 255) if on else HUD2)
    if not open_ or ar is None or y + 138 > SEC_BOTTOM + 4:
        return y
    items = [("GATES OFF" if on else "GATES ON", "ar", PURPLE if on else GREEN, on),
             ("< LAYOUT", "ar:prev", TEAL, False), (ar.layout.upper(), "noop", GREY, False),
             ("LAYOUT >", "ar:next", TEAL, False), ("NEW RANDOM", "ar:random", (40, 120, 60), False),
             ("LAPS -", "ar:laps-", BTN, False), (f"{ar.target_laps or 'ENDLESS'} LAPS", "noop", GREY, False),
             ("LAPS +", "ar:laps+", BTN, False), ("BUILD HERE", "ar:here" if on else "noop", BLUE, False),
             ("RESTART (Y)", "ar:restart" if on else "noop", GREEN, False),
             ("STYLE: " + ("SQUARE" if config.AR_GATE_STYLE == "square" else "HOOPS"), "ar:style",
              (0, 100, 200), False),
             ("FLY MANUAL", "ar:manual", BLUE, on and isinstance(core.brain, ManualBrain)),
             ("AUTO RACE", "ar:auto", ORANGE_B, on and isinstance(core.brain, GateBrain)),
             (_room_label(), "ar:room", (90, 110, 60), False)]
    buttons += _grid_buttons(items, rx1 + 4, y, rx2 - rx1 - 8, 40, 5, scale=0.42)
    return y + 3 * 46


def _sec_detection(canvas, buttons, core, res, secs, rx1, rx2, y):
    shape = "rings" if config.GATE_SHAPE == "circle" else "gates"
    open_, y = _sec_header(canvas, buttons, "detection", "DETECTION", secs, rx1, rx2, y,
                           f"{config.GATE_DETECTOR}, {config.GATE_PROFILE} {shape} {config.GATE_OPENING_CM:.0f}cm", HUD2)
    if not open_ or y + 150 > SEC_BOTTOM + 4:
        return y
    rw = rx2 - rx1
    obj_items = [(lab, f"objdet:{k}", (110, 60, 110), config.OBJECT_DETECTOR == k) for lab, k in OBJECTS]
    buttons += _grid_buttons(obj_items, rx1 + 4, y, rw - 8, 34, 3, scale=0.42)
    det_items = [(lab, f"gatedet:{k}", (90, 70, 40), config.GATE_DETECTOR == k) for lab, k in DETECTORS]
    buttons += _grid_buttons(det_items, rx1 + 4, y + 38, rw - 8, 34, len(det_items), scale=0.4)
    prof_items = [(lab, f"gateprof:{k}", (70, 90, 40), config.GATE_PROFILE == k) for lab, k in PROFILES]
    buttons += _grid_buttons(prof_items, rx1 + 4, y + 76, rw - 8, 34, 3, scale=0.42)
    tog = [("BOXES " + ("ON" if config.SHOW_DETECTIONS else "OFF"), "ui:showdet", BTN, config.SHOW_DETECTIONS),
           ("GATES IN MANUAL " + ("ON" if config.MANUAL_DETECT_GATES else "OFF"), "ui:manualgates", BTN,
            config.MANUAL_DETECT_GATES),
           ("OBSTACLES: " + config.OBSTACLE_AVOID.upper(), "ui:avoid",
            {"avoid": (40, 130, 40), "brake": (30, 120, 170), "warn": (40, 100, 140)}.get(config.OBSTACLE_AVOID, RED),
            config.OBSTACLE_AVOID != "off"),
           ("HUD: " + config.HUD_STYLE.upper(), "ui:hudstyle", BTN, config.HUD_STYLE == "clean")]
    if core.drone.is_sim:
        tog.append(("VIEW: " + {"FPV": "DRONE CAM", "CHASE": "3RD PERSON", "SPLIT": "BOTH"}[config.SIM_VIEW],
                    "ui:view", (110, 80, 40), config.SIM_VIEW != "FPV"))
    buttons += _grid_buttons(tog, rx1 + 4, y + 114, rw - 8, 34, len(tog), scale=0.36)
    return y + 152


# ---------------------------------------------------------------- GROUND CONTROL, clean look (config.STATION_STYLE)
# Same language as the clean FLIGHT HUB: dark mode chips (the active one in its mode colour), gold section titles,
# text >= 0.46, descriptions in hover tooltips (controls.tip_for) instead of captions. Per mode only that mode's few
# key actions; everything used rarely sits in ONE collapsed MORE section. The safety row is always there.
CHIP_OFF = (50, 40, 30)                    # FLIGHT HUB mode chip, not selected
SEC_TOP_CLEAN, SEC_STEP, MORE_ROW = 168, 34, 42    # first header; a closed section (30 px header + gap); MORE row
SEC_HEIGHT_CLEAN = {"race": SEC_STEP + 102, "virtual": SEC_STEP + 100, "simcourse": SEC_STEP + 122,
                    "mode": SEC_STEP + 100, "more": SEC_STEP + 7 * MORE_ROW}     # open, incl. the header
SEC_DEFAULT = {"race": True, "virtual": True, "simcourse": True, "mode": True, "more": False,
               "detection": False}                        # (detection: the classic look's section)
KEY_SKIP = {"rec", "land", "padland", "noop", "do:seeknew", "do:switch", "do:engage:TOUCH"}   # (safety row / hub)
GATE_FINDERS = [("AUTO", "auto"), ("ONE COLOUR", "color"), ("AI FUSED", "fused")]   # (ArUco gates dropped: user)
GATE_SIZES = [("SMALL 60", "small"), ("AIGP 150", "aigp")]
OBJ_MODELS = [("FAST", "fast"), ("ACCURATE", "accurate"), ("ANY (YOLOE)", "any")]


def _fit(s, maxw, scale=0.6, thick=2, min_scale=0.48):
    """(text, scale) that fits maxw px: a smaller font first (down to min_scale), then cut short with '..'."""
    s = s or ""
    while scale > min_scale and cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > maxw:
        scale = round(scale - 0.02, 2)
    while len(s) > 3 and cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > maxw:
        s = s[:-3].rstrip() + ".."
    return s, scale


def _row(buttons, items, x, y, w, h, gap=6, scale=0.5):
    """items: (label, cmd, colour, active, weight) left -> right, widths by weight. cmd "noop" = a value shown in the
    row (a stepper's current choice: not tappable, not dimmed)."""
    tot = float(sum(it[4] for it in items)) or 1.0
    avail = w - gap * (len(items) - 1)
    xx = x
    for i, (lab, cmd, col, act, wt) in enumerate(items):
        bw = x + w - xx if i == len(items) - 1 else int(avail * wt / tot)
        buttons.append(Button((xx, y, xx + bw, y + h), lab, cmd, col, active=act, scale=scale))
        xx += bw + gap


def _clip_outside(img, rect):
    """Map drawing that spilled past the map frame (a gate bar at the edge) is wiped - drawn first, on blank navy."""
    x1, y1, x2, y2 = rect
    h, w = img.shape[:2]
    t = _CANVAS.get((w, h, tuple(int(c) for c in BG)))       # copied from the cached blank canvas (filling with a
    if t is None:                                            # colour tuple took ~11 ms a frame)
        t = blank(w, h)
    img[:y1] = t[:y1]
    img[y2 + 1:] = t[y2 + 1:]
    img[y1:y2 + 1, :x1] = t[y1:y2 + 1, :x1]
    img[y1:y2 + 1, x2 + 1:] = t[y1:y2 + 1, x2 + 1:]


def _sec_head(buttons, key, title, secs, rx1, rx2, y, info="", col=None):
    open_ = bool(secs.get(key, False))
    tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)[0][0]
    note = _fit(info, rx2 - rx1 - tw - 70, 0.46, 1, 0.46)[0] if info else ""
    buttons.append(Button((rx1, y, rx2, y + 30), title, f"ui:sec:{key}", brand.NAVY_3 if open_ else brand.NAVY_2,
                          scale=0.52, icon="open" if open_ else "closed", align="l", note=note,
                          note_color=col or brand.STEEL))
    return open_, y + SEC_STEP


def _clean_sections(core):
    """The sections this mode shows, in order: its own key actions first, MORE always last."""
    sim = bool(getattr(core.drone, "is_sim", False))
    d = getattr(core, "director", None)
    race = d is not None and (d.active or d.phase != "IDLE")
    ar = getattr(core, "ar", None)
    virtual = ar is not None and ar.active
    if core.active == "GATE-RUN":
        keys = ["race", "virtual"]
    elif core.active == "MANUAL":
        keys = ["virtual"] + (["race"] if race else [])
    else:
        keys = ["mode"] + (["race"] if race else []) + (["virtual"] if virtual else [])
    return keys + (["simcourse"] if sim else []) + ["more"]


def _station_view_clean(cam, core, res, g_raw, g_prog, gestures_on, pad_name, rec_on, fps, sections=None):
    """Streamlined GROUND CONTROL: the live map, a status card, the mode's key actions, ONE collapsed MORE section for
    everything used rarely, and the safety row."""
    W, H = config.STATION_WIN_SIZE
    canvas = blank(W, H)
    st = res.state
    buttons = []
    # ---- top bar: mode chips as on the FLIGHT HUB (left); fullscreen / HELP / PREFLIGHT (right); REC only while on
    x = 8
    for n, lab, act in visible_modes(core):
        bw = 26 + cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0][0]
        buttons.append(Button((x, 6, x + bw, 42), lab, f"brain:{n}", MODE_STYLE.get(n, BTN) if act
                              else CHIP_OFF, active=act, scale=0.5))
        x += bw + 6
    mapfirst = config.UI_STYLE == "refined"                  # the map takes the room, the panel is a slim rail
    rail = (not mapfirst) or config.STATION_RAIL
    tools = [("[ ]", "ui:fullscreen", GREY, 50, True), ("HELP (I)", "ui:controls", BTN, 104, True),
             ("PREFLIGHT", "ui:preflight", (40, 110, 40), 116, not st.is_flying)]
    if mapfirst:
        tools.insert(1, ("PANEL" if not rail else "HIDE PANEL", "ui:rail", GREY, 132, True))
    if rec_on:
        tools.append(("REC ON", "rec", RED, 100, True))
    xr = W - 8
    for lab, cmd, col, bw, en in tools:
        buttons.append(Button((xr - bw, 6, xr, 42), lab, cmd, col, active=(cmd == "rec"), enabled=en, scale=0.5))
        xr -= bw + 6

    # ---- big live map (left; edge to edge when the panel is hidden)
    rail_w = (config.STATION_RAIL_W if mapfirst else W - 8 - 708) if rail else 0
    mx1, my1, mx2, my2 = 8, 52, (W - 16 - rail_w if rail else W - 8), 640
    course_map(canvas, (mx1, my1, mx2, my2), core, res)
    _clip_outside(canvas, (mx1, my1, mx2, my2))
    d_img = getattr(core, "depth_img", None)                  # obstacle sensing: depth view + corridor clearances
    if d_img is not None and config.OBSTACLE_AVOID != "off":
        from .depth import depth_colour
        big3d = config.STATION_MAP_3D and config.STATION_CLOUD_VIEW == "BIG" and len(getattr(core, "cloud", ())) > 50
        iw, ih = (150, 112) if big3d else (224, 168)              # (the 3D map fills the area: a smaller tile)
        x0, y0 = mx2 - iw - 6, my1 + 26
        canvas[y0:y0 + ih, x0:x0 + iw] = depth_colour(d_img, (iw, ih))
        from .style import frame
        frame(canvas, x0, y0, x0 + iw, y0 + ih, brand.GOLD, r=4, alpha=0.6)
        cl = core.obstacle or {}
        txt = "  ".join(f"{k[0].upper()} {v / 100:.1f}m" if v < 9000 else f"{k[0].upper()} clear"
                        for k, v in cl.items())
        text(canvas, f"DEPTH ({core.obstacle_src or '-'})" + ("" if big3d else f"  {config.OBSTACLE_AVOID.upper()}"),
             (x0 + 4, y0 + 16), 0.4 if big3d else 0.46, brand.WHITE)
        text(canvas, txt, (x0 + 4, y0 + ih - 6), 0.34 if big3d else 0.46, brand.WHITE)
    if gestures_on and cam is not None:                       # small laptop-camera inset only when it's used
        iw, ih = 224, 168
        canvas[my2 - ih - 6:my2 - 6, mx1 + 6:mx1 + 6 + iw] = cv2.resize(cam, (iw, ih))
        text(canvas, f"HAND {g_raw.value}", (mx1 + 12, my2 - ih), 0.48, WHITE)

    # ---- status card: mode, status, telemetry, the first warning (logo on the right when there's room)
    if rail:
        rx1, rx2 = W - 8 - rail_w, W - 8
    else:                                  # panel hidden: the status card floats as glass over the map's top right
        rx1, rx2 = mx2 - 420, mx2 - 8
        from .style import glass
        glass(canvas, rx1, 58, rx2, 162, tint=brand.NAVY_2, alpha=0.8, r=14)
    rw = rx2 - rx1
    logo = rail and rw >= 420
    if rail and config.UI_STYLE == "refined":                         # a raised card (the logo keys onto it)
        from .style import card
        card(canvas, rx1, 52, rx2, 160, brand.NAVY_2)
    elif rail:
        cv2.rectangle(canvas, (rx1, 52), (rx2, 160), (60, 90, 120), 1)    # (navy inside: the logo blends in)
    if logo:
        brand.draw_logo(canvas, (rx2 - 62, 98), 104)
    tw = rw - (140 if logo else 24)
    text(canvas, MODE_LABEL.get(core.active, core.active), (rx1 + 12, 78), 0.6, brand.GOLD, 2)
    s, sc = _fit(res.status, tw, 0.6, 2, 0.5)
    text(canvas, s, (rx1 + 12, 106), sc, res.color, 2)
    fl = "FLYING" if st.is_flying else ("LANDED" if not st.busy else st.busy.upper())
    ft = int(st.flight_time)
    s, sc = _fit(f"{fl}   BAT {st.battery:.0f}%   ALT {st.height / 100:.1f} m   {ft // 60}:{ft % 60:02d}   "
                 f"{'SIM' if core.drone.is_sim else 'TELLO'}", tw, 0.52, 1, 0.48)
    bc = WHITE if st.battery > config.LOW_BATTERY_WARN else (AMBER if st.battery > config.CRITICAL_BATTERY_LAND
                                                             else WARN)
    text(canvas, s, (rx1 + 12, 132), sc, bc, 1)
    if res.warnings:
        s, sc = _fit(res.warnings[0], rw - 24, 0.5, 2, 0.46)
        text(canvas, s, (rx1 + 12, 152), sc, WARN, 2)
    else:
        sig = getattr(core.odom, "sigma", 0.0)
        s, sc = _fit(f"POSITION +-{sig:.0f} cm   LAST {core.last_cmd}", tw, 0.46, 1, 0.46)
        text(canvas, s, (rx1 + 12, 152), sc, brand.STEEL if sig < 30 else ((0, 200, 255) if sig < 80 else WARN), 1)

    # ---- sections for this mode (tap a header to open / close; remembered; opening one makes room - accordion)
    secs = sections if sections is not None else dict(SEC_DEFAULT)
    keys = _clean_sections(core) if rail else []                     # (panel hidden: map only + the safety row)
    keep = _LAYOUT.get("opened")                   # too much open (a mode / race brought a section): the one opened
    if core.active != _LAYOUT.get("active") or keep not in keys or not secs.get(keep):   # last stays open - after a
        keep = keys[0] if keys else None                                                 # mode switch: its own
    SEC_HEIGHT_CLEAN["more"] = SEC_STEP + (8 if config.STATION_ADVANCED else 4) * MORE_ROW
    SEC_HEIGHT_CLEAN["mode"] = SEC_STEP + 50 * _mode_rows(core)
    _LAYOUT.update(keys=keys, heights=SEC_HEIGHT_CLEAN, avail=SEC_BOTTOM - SEC_TOP_CLEAN, closed=SEC_STEP,
                   active=core.active)
    if sum(SEC_HEIGHT_CLEAN[k] if secs.get(k) else SEC_STEP for k in keys) > SEC_BOTTOM - SEC_TOP_CLEAN:
        fit_sections(secs, keep)
    y = SEC_TOP_CLEAN
    for k in keys:
        if k == "race":
            y = _clean_race(canvas, buttons, core, secs, rx1, rx2, y)
        elif k == "virtual":
            y = _clean_virtual(buttons, core, secs, rx1, rx2, y)
        elif k == "simcourse":
            y = _clean_simcourse(canvas, buttons, core, secs, rx1, rx2, y)
        elif k == "mode":
            y = _clean_mode(buttons, core, res, rec_on, secs, rx1, rx2, y)
        else:
            y = _clean_more(canvas, buttons, core, secs, rx1, rx2, y, gestures_on, rec_on)

    # ---- safety row (big) - same enabled rules as the FLIGHT HUB rail (LAND, CANCEL and KILL always live)
    flying, busy = st.is_flying, bool(st.busy)
    srow = [("TAKEOFF", "takeoff", GREEN, not flying and not busy), ("LAND", "land", BLUE, True),
            ("HOVER", "hover", TEAL, flying), ("RTH", "rth", (120, 90, 30), flying),
            ("PAD LAND", "padland", (100, 80, 40), flying), ("CANCEL", "do:cancel", (90, 90, 90), True),
            ("KILL", "kill", RED, True)]
    bw = (W - 16 - 6 * 6) // 7
    for i, (lab, cmd, col, en) in enumerate(srow):
        x1 = 8 + i * (bw + 6)
        buttons.append(Button((x1, 652, x1 + bw, H - 34), lab, cmd, col, enabled=en, confirm=(cmd == "kill"),
                              scale=0.75))
    prompt = res.out.overlay.get("prompt")
    if prompt:
        panel(canvas, mx1, my2 - 96, mx2, my2, 0.6)
        buttons += prompt_buttons(prompt, mx1 + 10, my2 - 80, mx2 - mx1 - 20, h=70)
    text(canvas, "GROUND CONTROL  -  fly from the FLIGHT HUB  -  KILL: tap twice (SPACE = instant)", (8, H - 11), 0.46,
         brand.STEEL, 1)
    text(canvas, "   ".join(f"{k} {v:.0f}" for k, v in fps.items()), (W - 8, H - 11), 0.46, brand.STEEL, 1,
         anchor="r")
    return canvas, buttons


def _clean_race(canvas, buttons, core, secs, rx1, rx2, y):
    d = getattr(core, "director", None)
    course = d.course_name() if d is not None else "-"
    phase = d.phase if d is not None else "IDLE"
    open_, y = _sec_head(buttons, "race", "RACE", secs, rx1, rx2, y, course if phase == "IDLE" else phase, AMBER)
    if not open_:
        return y
    w = rx2 - rx1 - 8
    if d is not None and d.active:
        _row(buttons, [("STOP RACE", "hover", RED, False, 1)], rx1 + 4, y, w, 46, scale=0.6)
    else:
        _row(buttons, [("RACE GO  (3-2-1)", "race:go", GREEN, False, 3),
                       ("VIRTUAL RACE", "race:virtual", ORANGE_B, False, 2)], rx1 + 4, y, w, 46, scale=0.6)
    y += 52
    sim = bool(getattr(core.drone, "is_sim", False))
    board = _leaderboard(course, sim, d.path) if d is not None else []
    if d is not None and d.result:
        r = d.result
        laps = r.get("laps") or []
        sp = getattr(core, "race_splits", None) or ()
        tail = (f"laps {', '.join(f'{x:.1f}' for x in laps[:4])}" if len(laps) > 1 else
                ("splits " + " ".join(f"{s:.1f}" for _, s in list(sp)[-7:])) if sp else f"gates {r.get('gates', 0)}")
        tail += (f"   contacts {r['contacts']}" if r.get("contacts") else "") + ("   CRASHED" if r.get("crashed") else "")
        line, col = f"LAST  {r['status']}  {r['total'] if r['total'] is not None else '-'} s   {tail}", WHITE
    elif d is not None and d.active:
        line, col = "any stick, HOVER or LAND stops the race (saved as DNF)", brand.STEEL
    else:
        line, col = "countdown, take off, race, land - the time is saved", brand.STEEL
    s, sc = _fit(line, w - 12, 0.5, 1, 0.46)
    text(canvas, s, (rx1 + 10, y + 16), sc, col, 1)
    best = "BEST  " + ("     ".join(f"#{i + 1}  {b['total']:.1f} s" for i, b in enumerate(board)) or
                       "no finished runs yet")
    s, sc = _fit(best, w - 12, 0.5, 1, 0.46)
    text(canvas, s, (rx1 + 10, y + 40), sc, brand.GOLD, 1)
    return y + 50


def _clean_virtual(buttons, core, secs, rx1, rx2, y):
    ar = getattr(core, "ar", None)
    on = ar is not None and ar.active
    stats = "off"
    if on:
        stats = (f"FINISHED {sum(ar.laps):.1f} s" if ar.finished else
                 f"{len(ar.gates)} gates   next {ar.next + 1}   pass {ar.passes}   miss {ar.misses}")
    open_, y = _sec_head(buttons, "virtual", "VIRTUAL GATES", secs, rx1, rx2, y, stats, (0, 255, 255) if on else None)
    if not open_ or ar is None:
        return y
    w = rx2 - rx1 - 8
    row = [("GATES OFF" if on else "GATES ON", "ar", PURPLE if on else GREEN, on, 3), ("<", "ar:prev", TEAL, False, 1),
           (ar.layout.upper(), "noop", GREY, False, 3), (">", "ar:next", TEAL, False, 1)]
    if on:                                       # who flies them: the autopilot or you
        row.append(("AUTO RACE", "ar:auto", ORANGE_B, False, 3) if isinstance(core.brain, ManualBrain) else
                   ("FLY MANUAL", "ar:manual", BLUE, False, 3))
    _row(buttons, row, rx1 + 4, y, w, 44)
    y += 50
    row = [("-", "ar:laps-", BTN, False, 1), (f"{ar.target_laps} LAPS" if ar.target_laps else "ENDLESS", "noop", GREY,
                                              False, 2), ("+", "ar:laps+", BTN, False, 1)]
    if on:
        row += [("RESTART (Y)", "ar:restart", GREEN, False, 3),
                (_room_label(), "ar:room", (90, 110, 60), False, 3) if config.AR_ROOM_CM else
                ("BUILD HERE", "ar:here", BLUE, False, 3)]
    else:                                        # (the gates' look lives here, not in MORE / SETTINGS)
        row += [("SQUARE" if config.AR_GATE_STYLE == "square" else "HOOPS", "ar:style", BTN, False, 2),
                (_room_label(), "ar:room", (90, 110, 60), False, 3)]
    _row(buttons, row, rx1 + 4, y, w, 44)
    return y + 50


def _room_label():
    """ROOM button text: the classroom size the virtual course is fitted into."""
    r = config.AR_ROOM_CM
    return f"ROOM {r[0] / 100:.1f}x{r[1] / 100:.1f}m" if r else "ROOM: FREE"


def _clean_simcourse(canvas, buttons, core, secs, rx1, rx2, y):
    from . import courselib
    w_ = getattr(core.drone, "world", None)
    cur = getattr(w_, "course_name", None) or config.SIM_COURSE or f"({config.SIM_SCENE})"
    pick = getattr(core, "sim_course_pick", None) or (cur if cur in courselib.LIBRARY else courselib.NAMES[0])
    pending = getattr(core, "sim_course_pending", None)
    open_, y = _sec_head(buttons, "simcourse", "SIM COURSE", secs, rx1, rx2, y,
                         f"loading {pending} after landing" if pending else f"now: {cur}", AMBER if pending else None)
    if not open_:
        return y
    landed = not core.state.is_flying if core.state is not None else True
    w = rx2 - rx1 - 8
    _row(buttons, [("<", "simcourse:prev", TEAL, False, 1), (pick.upper(), "noop", GREY, pick == cur, 4),
                   (">", "simcourse:next", TEAL, False, 1),
                   ("LOAD" if landed else "LAND + LOAD", f"simcourse:{pick}", GREEN, False, 2.4)], rx1 + 4, y, w, 44)
    y += 50
    _row(buttons, [("NEW RANDOM + GO", "simcourse:random+go", (40, 120, 60), False, 1),
                   ("ALL COURSES ...", "ui:courses", BTN, False, 1)], rx1 + 4, y, w, 40, scale=0.48)
    y += 46
    desc = "people, objects, gates, pads - every mode" if pick == "playground" else courselib.LIBRARY[pick][1]
    s, sc = _fit(desc, w - 12, 0.48, 1, 0.46)
    text(canvas, s, (rx1 + 10, y + 16), sc, brand.STEEL, 1)
    return y + 26


def _clean_mode(buttons, core, res, rec_on, secs, rx1, rx2, y):
    """The mode's own key actions (SEEK / FOLLOW, LOCK-ON, SHOWS, ICONIP): at most 8, the rest is on the FLIGHT HUB."""
    open_, y = _sec_head(buttons, "mode", MODE_LABEL.get(core.active, core.active), secs, rx1, rx2, y,
                         "all its controls on the FLIGHT HUB")
    if not open_:
        return y
    items = []
    if core.active in ("LOCK-ON", "FOLLOW-ME") and "LOCK-ON" in core.brains and "FOLLOW-ME" in core.brains:
        follow = core.active == "FOLLOW-ME"      # TRACK: one tab, two ways - switch here
        items.append(("LOCK ON TARGET" if follow else "FOLLOW ME", "brain:LOCK-ON" if follow else "brain:FOLLOW-ME",
                      PURPLE if follow else GREEN, False))
    if core.active == "LOCK-ON":                 # what it looks for - the mode already picked the detector (objects +
        h, o = config.DETECT_HUMANS, config.DETECT_OBJECTS          # people); just switch either kind off / on
        items += [("HUMANS " + ("ON" if h else "OFF"), "ui:humans", GREEN if h else GREY, h),
                  ("OBJECTS " + ("ON" if o else "OFF"), "ui:objects", GREEN if o else GREY, o)]
    for b in context_buttons(core, res, rec_on, 0, 0, 1000, 40):
        if b.cmd in KEY_SKIP or (b.cmd == "show:stop" and not getattr(core.brain, "show", None)):
            continue                             # (STOP SHOW only while a show runs - HOVER stops one too)
        lab = f"SHOW {b.cmd[5:]}" if b.cmd[5:].isdigit() and b.cmd.startswith("show:") else b.label  # name: tooltip
        items.append((lab, b.cmd, b.color, b.active))
    w, cols, gap = rx2 - rx1 - 8, 4, 6
    rows = _mode_rows(core)
    bw = (w - gap * (cols - 1)) // cols
    for k, (lab, cmd, col, act) in enumerate(items[:rows * cols]):
        r, c = divmod(k, cols)
        x1, y1 = rx1 + 4 + c * (bw + gap), y + r * 50
        buttons.append(Button((x1, y1, x1 + bw, y1 + 44), lab, cmd, col, active=act, scale=0.5))
    return y + 50 * rows


def _mode_rows(core):
    """Rows of key actions in the mode panel: TRACK - LOCK ON needs 3 (follow / humans / objects + its targeting and
    TOUCH / RAM / TAG / GO), the others 2."""
    return 3 if core.active == "LOCK-ON" else 2


def _clean_more(canvas, buttons, core, secs, rx1, rx2, y, gestures_on, rec_on):
    """ONE collapsed section for everything used rarely: tools, speed, detection, display, simulator."""
    sim = bool(getattr(core.drone, "is_sim", False))
    open_, y = _sec_head(buttons, "more", "MORE / SETTINGS", secs, rx1, rx2, y, "tools, speed, detection, display")
    if not open_:
        return y
    gon = config.GESTURES_ON
    tools = [("FLIGHT LOG", "ui:flightlog", (110, 80, 30), False, 1),
             ("OPEN DATA", "ui:data", (110, 80, 30), False, 1),
             ("REC ON" if rec_on else "REC DATA", "rec", RED if rec_on else GREY, rec_on, 1),
             ("GESTURES " + ("ON" if gon else "OFF"), "ui:gestures_all", GREEN if gon else GREY, gon, 1.2)]
    if gon:                                      # the laptop camera only matters while gestures are on
        tools.append(("LAPTOP CAM " + ("ON" if gestures_on else "OFF"), "ui:gestures", GREEN if gestures_on else GREY,
                      gestures_on, 1.3))
    pick = (110, 70, 40)                         # option rows: one colour, the chosen one lit
    # everyday rows only; detection runs on AUTO (finds any gate / object by itself) - the manual picks live under
    # ADVANCED, closed by default (user: "I don't understand each option and forget to click through them")
    view = [("3D MAP " + config.STATION_CLOUD_VIEW, "ui:cloud", BTN, config.STATION_CLOUD_VIEW != "OFF", 1.1),
            ("3D WINDOW", "ui:cloudwin", BTN, False, 1.0),             # (colours: a button in that window)
            ("OBSTACLES " + config.OBSTACLE_AVOID.upper(), "ui:avoid", BTN, config.OBSTACLE_AVOID != "off", 1.2)]
    if sim:
        view.append(({"FPV": "DRONE CAM", "CHASE": "3RD PERSON", "SPLIT": "CAM + 3RD"}[config.SIM_VIEW],
                     "ui:view", BTN, config.SIM_VIEW != "FPV", 1.1))
    auto = config.GATE_DETECTOR == "auto" and config.OBJECT_DETECTOR == "fast"
    rows = [("TOOLS", tools),
            ("SPEED", None),
            ("VIEW", view),
            ("DETECT", [("AUTO - the flight mode picks it" if auto else "MANUAL picks (see ADVANCED)",
                         "ui:detauto", GREEN if auto else GREY, auto, 2.4),
                        ("ADVANCED " + ("-" if config.STATION_ADVANCED else "+"), "ui:advanced", BTN,
                         config.STATION_ADVANCED, 1)])]
    if config.STATION_ADVANCED:
        rows += [("OBJECTS", [(lab, f"objdet:{k}", pick, config.OBJECT_DETECTOR == k, 1) for lab, k in OBJ_MODELS]),
                 ("GATES", [(lab, f"gatedet:{k}", pick, config.GATE_DETECTOR == k, 1) for lab, k in GATE_FINDERS]),
                 ("SIZE", [(lab, f"gateprof:{k}", pick, config.GATE_PROFILE == k, 1) for lab, k in GATE_SIZES]),
                 ("MORE", [("BOXES " + ("ON" if config.SHOW_DETECTIONS else "OFF"), "ui:showdet", BTN,
                            config.SHOW_DETECTIONS, 1),
                           ("HUB " + config.HUD_STYLE.upper(), "ui:hudstyle", BTN, config.HUD_STYLE == "clean", 1),
                           ("MANUAL GATES " + ("ON" if config.MANUAL_DETECT_GATES else "OFF"), "ui:manualgates", BTN,
                            config.MANUAL_DETECT_GATES, 1.3),
                           ("SAVE 3D", "ui:cloudsave", BTN, False, 0.9),
                           ("CLEAR 3D", "ui:cloudclear", BTN, False, 0.9)])]
    lw = 92
    x0, w = rx1 + 4 + lw, rx2 - rx1 - 8 - lw
    for lab, items in rows:
        text(canvas, lab, (rx1 + 10, y + 24), 0.48, brand.GOLD, 1)
        if items is None:
            sp = speed_buttons(core, x0, y, w, 36, gap=6)
            for b in sp:
                b.scale = 0.48
            buttons += sp
        else:
            _row(buttons, items, x0, y, w, 36, scale=0.46)
        y += MORE_ROW
    return y


def _info_panel(img, core, res, x1, y1, x2, y2):
    if config.UI_STYLE == "refined":
        from .style import card
        card(img, x1, y1, x2, y2, brand.NAVY_2)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), (70, 70, 70), 1)
    ov = res.out.overlay
    xr = x1 + 10
    tgt = res.out.target
    if "race" in ov:
        r = ov["race"]
        text(img, "RACE", (xr, y1 + 26), 0.55, AMBER, 2)
        text(img, f"lap {r['lap']}/{r['laps'] or '-'}   gates {r['passes']}   mapped {r['gates']}", (xr, y1 + 52), 0.5, WHITE)
        lt = f"{r['lap_time']:.1f}s" if r.get("lap_time") is not None else "-"
        text(img, f"lap time {lt}   last {r['last'] or 0:.1f}s   best {r['best'] or 0:.1f}s", (xr, y1 + 76), 0.5, HUD)
        text(img, f"speed level {r['speed']}   {r['state']}", (xr, y1 + 100), 0.5, HUD2)
    else:
        text(img, "TARGET", (xr, y1 + 26), 0.55, AMBER, 2)
        if tgt is not None:
            d = res.out.target_dist
            text(img, f"{tgt.cls} #{tgt.track_id}" + (f"   {d / 100:.1f} m" if d else ""), (xr, y1 + 56), 0.65, WHITE, 2)
        else:
            text(img, "none", (xr, y1 + 56), 0.6, (150, 150, 150))


def course_map(img, rect, core, res):
    """Top-down live map: path, START, gates (numbered + distance), people around, the drone."""
    x1, y1, x2, y2 = rect
    if config.STATION_MAP_HUB:
        # the same SURROUNDINGS map as the FLIGHT HUB (obstacles, path, home, gates with facing, view cone, scale)
        # (drawn at half size and scaled up: its symbols / labels are sized for the hub's small map)
        from .hud import cloud_view, hub_map
        w, h = x2 - x1, y2 - y1
        cloud = getattr(core, "cloud", None)
        mode = config.STATION_CLOUD_VIEW if config.STATION_MAP_3D else "OFF"
        if mode == "BIG" and cloud is not None and len(cloud) > 50:
            # the room in 3D fills the map (point cloud from the depth, built as it flies); the flat map in a corner
            cloud_view(img, (x1, y1, x2, y2), core, time.time(), max_pts=30000)
            mw, mh = min(int(w * 0.36), 300), min(int(h * 0.36), 220)    # (the map got wider: keep the inset small)
            ix1, iy1 = x1 + 4, y2 - mh - 22
            hub_map(img, (ix1, iy1, ix1 + mw, iy1 + mh), core, legend=False)
            return
        small = cv2.resize(img[y1:y2, x1:x2], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        hub_map(small, (0, 0, w // 2, h // 2), core)
        img[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        from .style import frame
        frame(img, x1, y1, x2, y2, (120, 96, 66) if config.UI_STYLE == "refined" else (60, 90, 120), r=10)
        if mode in ("CORNER", "BIG") and cloud is not None and len(cloud) > 50:
            # the room in 3D - bottom-right corner of the map
            cw, ch = int(w * 0.42), int(h * 0.42)
            cloud_view(img, (x2 - cw - 4, y2 - ch - 4, x2 - 4, y2 - 4), core, time.time())
        return
    if config.UI_STYLE == "refined":
        from .style import card
        card(img, x1, y1, x2, y2, brand.NAVY_2)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), brand.NAVY_2, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 90, 120), 1)
    text(img, "MAP (top view)", (x1 + 8, y1 + 20), 0.5, brand.GOLD)
    o = core.odom
    pts = [(o.x, o.y)] + list(o.trail)
    b = core.brain
    gates, seen, people = [], [], []
    if isinstance(b, GateBrain):
        gates = [(i, g["pos"]) for i, g in enumerate(b.course.gates)]
        seen = [s["pos"] for s in b.seen]
        if b.target_world is not None:
            seen.append(b.target_world)
    ar = getattr(core, "ar", None)
    arg = ar.gates if (ar is not None and ar.active) else []
    for _, p in gates:
        pts.append((p[0], p[1]))
    for p in seen:
        pts.append((p[0], p[1]))
    for g in arg:                                             # (both ends of the gate bar: it stays inside the frame)
        ax, ay = math.cos(g.axis), math.sin(g.axis)
        pts += [(g.pos[0] - ay * g.opening / 2, g.pos[1] + ax * g.opening / 2),
                (g.pos[0] + ay * g.opening / 2, g.pos[1] - ax * g.opening / 2)]
    xs = [p[0] for p in pts] + [0.0]
    ys = [p[1] for p in pts] + [0.0]
    span = max(300.0, max(xs) - min(xs), max(ys) - min(ys)) * 1.15
    cxw, cyw = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    mw, mh = x2 - x1 - 20, y2 - y1 - 34
    k = min(mw, mh) / span
    mcx, mcy = (x1 + x2) // 2, (y1 + 28 + y2) // 2

    def to_px(wx, wy):                         # x forward = up on the map, y right = right
        return int(mcx + (wy - cyw) * k), int(mcy - (wx - cxw) * k)

    grid = 100 if span < 1200 else 200
    for gx in np.arange(math.floor((cxw - span / 2) / grid) * grid, cxw + span / 2, grid):
        a, bb = to_px(gx, cyw - span / 2), to_px(gx, cyw + span / 2)
        cv2.line(img, (max(a[0], x1), a[1]), (min(bb[0], x2), bb[1]), (50, 50, 55), 1)
    for gy in np.arange(math.floor((cyw - span / 2) / grid) * grid, cyw + span / 2, grid):
        a, bb = to_px(cxw - span / 2, gy), to_px(cxw + span / 2, gy)
        cv2.line(img, (a[0], min(a[1], y2)), (bb[0], max(bb[1], y1 + 28)), (50, 50, 55), 1)
    gm = getattr(core, "map", None)                           # camera-only pseudo-LiDAR occupancy map
    if gm is not None and gm.scans and config.MAP_ON:
        r, o0 = gm.res, gm.origin + gm.res / 2
        M = np.float32([[r * k, 0, mcx + (o0 - cyw) * k], [0, -r * k, mcy - (o0 - cxw) * k]])
        H_, W_ = img.shape[:2]
        warped = cv2.warpAffine(gm.image(), M, (W_, H_), flags=cv2.INTER_NEAREST)
        roi = warped[y1 + 26:y2 - 2, x1 + 2:x2 - 2]
        m = roi.any(axis=2)
        dst = img[y1 + 26:y2 - 2, x1 + 2:x2 - 2]
        dst[m] = roi[m]
    if len(o.trail) > 1:
        cv2.polylines(img, [np.array([to_px(px, py) for px, py in o.trail], np.int32)], False, (200, 160, 60), 2, cv2.LINE_AA)
    sp = to_px(0, 0)
    cv2.drawMarker(img, sp, WHITE, cv2.MARKER_SQUARE, 10, 2)
    text(img, "START", (sp[0] + 8, sp[1] + 4), 0.45, WHITE)
    for p in seen:
        q = to_px(p[0], p[1])
        cv2.circle(img, q, 6, (130, 130, 130), 1, cv2.LINE_AA)
    from .hud import PIN_DONE, PIN_NEXT, map_items
    states = [s for _, _, s in map_items(core)["gates"]]
    for i, p in gates:
        q = to_px(p[0], p[1])
        d = math.hypot(p[0] - o.x, p[1] - o.y) / 100
        st_ = states[i] if i < len(states) else "todo"
        col = {"done": PIN_DONE, "next": PIN_NEXT}.get(st_, (200, 200, 200))
        heading = math.radians(b.course.gates[i].get("heading", 0.0))
        dx, dy = math.sin(heading) * 14, -math.cos(heading) * 14       # gate plane drawn across its axis
        cv2.line(img, (int(q[0] - dy), int(q[1] + dx)), (int(q[0] + dy), int(q[1] - dx)), col, 4)
        cv2.circle(img, q, 5, col, -1, cv2.LINE_AA)
        text(img, f"G{i + 1} {p[2]:.0f}cm {d:.1f}m", (q[0] + 8, q[1] - 6), 0.45, col)
    legend_x = x1 + 160
    for lab, c in (("cleared", PIN_DONE), ("next", PIN_NEXT)):
        cv2.circle(img, (legend_x, y1 + 15), 5, c, -1, cv2.LINE_AA)
        text(img, lab, (legend_x + 9, y1 + 20), 0.45, WHITE, 1)
        legend_x += 80
    if arg:                                                   # virtual course: gates across their axis, next = yellow
        if ar.start_pose:
            s0 = to_px(ar.start_pose[0], ar.start_pose[1])
            cv2.drawMarker(img, s0, (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
            text(img, "VIRTUAL START", (s0[0] + 9, s0[1] + 16), 0.45, (0, 255, 255))
        ring = [to_px(g.pos[0], g.pos[1]) for g in arg]
        cv2.polylines(img, [np.array(ring, np.int32)], True, (90, 90, 60), 1, cv2.LINE_AA)
        for g in arg:
            q = to_px(g.pos[0], g.pos[1])
            nxt = g.gid - 1 == ar.next and not ar.finished
            col = (0, 255, 255) if nxt else (255, 160, 60)
            half = max(6, int(g.opening / 2 * k))
            ax, ay = math.cos(g.axis), math.sin(g.axis)         # axis in world (x fwd, y right)
            # gate plane is perpendicular to the axis: world direction (-ay, ax) -> screen
            p1 = to_px(g.pos[0] - ay * g.opening / 2, g.pos[1] + ax * g.opening / 2)
            p2 = to_px(g.pos[0] + ay * g.opening / 2, g.pos[1] - ax * g.opening / 2)
            cv2.line(img, p1, p2, col, 5 if nxt else 3, cv2.LINE_AA)
            tip = to_px(g.pos[0] + ax * 40, g.pos[1] + ay * 40)
            cv2.arrowedLine(img, q, tip, col, 1, cv2.LINE_AA, tipLength=0.4)
            text(img, f"{g.gid}  {g.pos[2]:.0f}cm", (q[0] + 8, q[1] - 6 - half // 4), 0.46, col)
    for m in (getattr(core, "fiducial_map", None) or {}).values():   # fiducial markers at their known spots
        q = to_px(m["x"], m["y"])
        a = math.radians(m["yaw"])
        dx, dy = -math.sin(a) * 8, math.cos(a) * 8            # marker drawn across its facing direction
        p1, p2 = to_px(m["x"] - dy / k, m["y"] + dx / k), to_px(m["x"] + dy / k, m["y"] - dx / k)
        cv2.line(img, p1, p2, brand.GOLD, 4, cv2.LINE_AA)
        text(img, f"ID{m['id']}", (q[0] + 6, q[1] - 6), 0.45, brand.GOLD)
    if getattr(o, "sigma", 0) > 15:                           # position uncertainty ring around the drone
        cv2.circle(img, to_px(o.x, o.y), max(3, int(o.sigma * k)), (0, 200, 255), 1, cv2.LINE_AA)
    for px, py, lab in map_items(core)["people"]:              # people pins (blue)
        q = to_px(px, py)
        cv2.circle(img, q, 6, (240, 160, 40), -1, cv2.LINE_AA)
        text(img, lab, (q[0] + 7, q[1] + 4), 0.45, (240, 160, 40))
    dp = to_px(o.x, o.y)
    h = math.radians(o.heading)
    nose = (int(dp[0] + 16 * math.sin(h)), int(dp[1] - 16 * math.cos(h)))
    cv2.arrowedLine(img, dp, nose, (80, 255, 120), 3, cv2.LINE_AA, tipLength=0.5)
    text(img, f"{span / 100:.0f} m across", (x2 - 8, y2 - 8), 0.45, HUD2, anchor="r")
