"""HORUS | SKYWORKS branding: colours, logo, welcome splash.

Put the company logo at  assets/horus_logo.png  (PNG; transparent or the navy background both work). Until it is
there, a drawn wordmark (H O R U S | SKYWORKS in the logo's blue and gold) stands in.
Colours are sampled from the logo: deep navy background, sky-blue "HORUS", gold "SKYWORKS", white falcon.
"""

import os
import time

import cv2
import numpy as np

COMPANY = "HORUS SKYWORKS"
LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "horus_logo.png")

# BGR (OpenCV)
NAVY = (32, 17, 1)              # #011120 - the logo's own background, so the logo blends in seamlessly
NAVY_2 = (52, 34, 12)           # panels / raised surfaces
NAVY_3 = (78, 54, 24)           # buttons
BLUE = (245, 171, 69)           # #45ABF5 "HORUS"
GOLD = (76, 162, 212)           # #D4A24C "SKYWORKS"
WHITE = (255, 255, 255)
STEEL = (170, 150, 125)         # secondary text on navy
# simulator racing hall (display layer): padded barriers in the brand navy with a gold top edge, charcoal walls
ARENA_PAD = (66, 40, 14)
ARENA_PAD_TOP = GOLD
ARENA_WALL = (52, 46, 42)
ARENA_CEILING = (34, 30, 28)
ARENA_FLOOR = (96, 100, 100)    # grey epoxy
ARENA_LIGHT = (236, 246, 252)   # LED panels, a little warm
ARENA_HAZE = (84, 80, 76)

_logo_cache = {}


def logo(width):
    """The logo scaled to `width` px (BGR, navy background), or None if assets/horus_logo.png isn't there."""
    if width in _logo_cache:
        return _logo_cache[width]
    img = None
    if os.path.exists(LOGO_PATH):
        raw = cv2.imread(LOGO_PATH, cv2.IMREAD_UNCHANGED)
        if raw is not None:
            if raw.ndim == 3 and raw.shape[2] == 4:            # transparent PNG -> composite on navy
                a = raw[:, :, 3:4].astype(np.float32) / 255.0
                bg = np.full(raw.shape[:2] + (3,), NAVY, np.float32)
                raw = (raw[:, :, :3] * a + bg * (1 - a)).astype(np.uint8)
            elif raw.ndim == 2:
                raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            h = int(raw.shape[0] * width / raw.shape[1])
            img = cv2.resize(raw, (width, h), interpolation=cv2.INTER_AREA)
    _logo_cache[width] = img
    return img


def wordmark(img, center, scale=1.0):
    """'H O R U S | SKYWORKS' in the brand colours, centred at `center` (stand-in / small headers)."""
    left, right = "H O R U S", "SKYWORKS"
    font = cv2.FONT_HERSHEY_DUPLEX
    th = max(1, int(2 * scale))
    (lw, lh), _ = cv2.getTextSize(left, font, scale, th)
    (rw, _), _ = cv2.getTextSize(right, font, scale, th)
    gap = int(28 * scale)
    x0 = int(center[0] - (lw + gap + rw) / 2)
    y = int(center[1] + lh / 2)
    cv2.putText(img, left, (x0, y), font, scale, BLUE, th, cv2.LINE_AA)
    bx = x0 + lw + gap // 2
    cv2.line(img, (bx, y - int(lh * 1.25)), (bx, y + int(lh * 0.35)), GOLD, max(2, int(3 * scale)), cv2.LINE_AA)
    cv2.putText(img, right, (bx + gap // 2, y), font, scale, GOLD, th, cv2.LINE_AA)


def draw_logo(img, center, width):
    """The real logo if available, else falcon mark + wordmark; centred at `center`, about `width` px wide."""
    lg = logo(width)
    H, W = img.shape[:2]
    if lg is not None:
        h, w = lg.shape[:2]
        x1, y1 = int(center[0] - w / 2), int(center[1] - h / 2)
        xa, ya, xb, yb = max(0, x1), max(0, y1), min(W, x1 + w), min(H, y1 + h)
        if xb > xa and yb > ya:
            part = lg[ya - y1:yb - y1, xa - x1:xb - x1]
            from . import config
            if config.UI_STYLE == "refined":              # key out the logo's own navy: it sits ON the backdrop
                d = np.abs(part.astype(np.int16) - np.array(NAVY, np.int16)).sum(axis=2).astype(np.float32)
                a = np.clip((d - 18) / 40.0, 0, 1)[..., None]
                img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - a) + part * a).astype(np.uint8)
            else:
                img[ya:yb, xa:xb] = part
        return
    # no logo file yet: ONLY the company name as text - never a drawn imitation of the company's mark
    wordmark(img, center, width / (420.0 if width < 450 else 600.0))


def splash(seconds=None):
    """Welcome screen: logo + WELCOME, then MAIN MENU (tap / ENTER / any key). Returns False if closed."""
    from . import ui
    W, H = 1080, 720
    win = ui.TouchWindow(f"{COMPANY}", (W, H))
    t0 = time.time()
    while True:
        k = min(1.0, (time.time() - t0) / 1.2)                   # fade in
        canvas = np.full((H, W, 3), NAVY, np.uint8)
        draw_logo(canvas, (W // 2, int(H * 0.38)), 760)
        if logo(760) is None:
            ui.text(canvas, f"(company logo goes here: save it as {LOGO_PATH})", (W // 2, int(H * 0.38) + 70), 0.45,
                    STEEL, 1, anchor="c")
        canvas = (canvas.astype(np.float32) * (0.25 + 0.75 * k)).astype(np.uint8)
        ui.text(canvas, "WELCOME", (W // 2, int(H * 0.73)), 1.3, WHITE, 2, anchor="c")
        ui.text(canvas, "autonomous flight control station", (W // 2, int(H * 0.73) + 38), 0.6, STEEL, 1, anchor="c")
        buttons = [ui.Button((W // 2 - 170, H - 120, W // 2 + 170, H - 50), "MAIN MENU", "menu", NAVY_3,
                             scale=0.9, active=k >= 1.0)]
        win.show(canvas, buttons)
        key = cv2.waitKey(30)
        cmds = win.pop_commands()
        if not win.visible():
            return False
        if "menu" in cmds or (key != -1 and k >= 1.0) or (seconds and time.time() - t0 > seconds):
            cv2.destroyWindow(win.name)
            return True
