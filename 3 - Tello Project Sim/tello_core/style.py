"""The station's look: soft shadows, top-lit gradients, rounded corners, frosted-glass overlays - drawn with OpenCV +
numpy only (no extra libraries), and cached so a frame costs about what the flat drawing did.

  button_sprite(...)   a whole button (shadow + gradient body + edge + highlight + label) as a cached BGRA sprite
  blit(img, sprite, x, y)  composites it (alpha) onto the canvas
  glass(img, rect, ...)    frosted glass over whatever is behind (the drone video): blur + tint + rounded + rim
"""
import time

import cv2
import numpy as np

_SPRITES = {}
_MASKS = {}
SHADOW = 10                     # px of room round a sprite for its shadow


def _mask(w, h, r):
    """Anti-aliased rounded-rectangle mask (float 0..1), cached per size."""
    key = (w, h, r)
    m = _MASKS.get(key)
    if m is None:
        if len(_MASKS) > 600:
            _MASKS.clear()
        s = 4                                                     # drawn 4x then shrunk = smooth corners
        big = np.zeros((h * s, w * s), np.uint8)
        rr = max(0, min(r, w // 2, h // 2)) * s
        x2, y2 = w * s - 1, h * s - 1
        if rr < 2:
            big[:] = 255
        else:
            cv2.rectangle(big, (rr, 0), (x2 - rr, y2), 255, -1)
            cv2.rectangle(big, (0, rr), (x2, y2 - rr), 255, -1)
            for c in ((rr, rr), (x2 - rr, rr), (rr, y2 - rr), (x2 - rr, y2 - rr)):
                cv2.circle(big, c, rr, 255, -1)
        m = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        _MASKS[key] = m
    return m


def lighten(c, k):
    """k > 0 toward white, k < 0 toward black (BGR tuple)."""
    return tuple(int(min(255, max(0, v + (255 - v) * k if k > 0 else v * (1 + k)))) for v in c)


def _luma(c):
    return 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]


def button_sprite(w, h, color, label, scale, fg, active=False, enabled=True, armed=False, icon="", align="c",
                  note="", note_color=None, accent=(76, 162, 212), pad=8, sub="", badge="", glyph=""):
    """BGRA sprite (h + 2*SHADOW, w + 2*SHADOW) of one button. Cached on everything that changes its pixels.
    glyph: an icons.py icon - left of the label, or above it on a menu card (sub set)."""
    key = (w, h, color, label, round(scale, 3), fg, active, enabled, armed, icon, align, note, note_color, sub, badge,
           glyph)
    sp = _SPRITES.get(key)
    if sp is not None:
        return sp
    if len(_SPRITES) > 900:
        _SPRITES.clear()
    M = SHADOW
    W, H = w + 2 * M, h + 2 * M
    r = int(min(12, h // 3, w // 4))
    body = _mask(w, h, r)
    out = np.zeros((H, W, 4), np.float32)
    if enabled:                                                    # soft drop shadow
        sh = np.zeros((H, W), np.float32)
        sh[M + 3:M + 3 + h, M:M + w] = body
        sh = cv2.GaussianBlur(sh, (0, 0), 4.0) * (0.55 if not active else 0.7)
        out[..., 3] = sh
    top, bot = lighten(color, 0.16 if enabled else 0.04), lighten(color, -0.12 if enabled else 0.0)
    g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    fill = (np.array(top, np.float32) * (1 - g) + np.array(bot, np.float32) * g) * np.ones((1, w, 1), np.float32)
    canvas = fill.copy()
    # top inner highlight (glass edge) and a crisp rim
    if enabled and h > 12:
        hl = np.zeros((h, w), np.float32)
        hl[1:3, r // 2:w - r // 2] = 0.18
        canvas += (255 - canvas) * hl[..., None]
    rim_col = accent if (active or armed) else lighten(color, 0.32 if enabled else 0.1)
    rim = np.zeros((h, w), np.uint8)
    t = 2 if (active or armed) else 1
    _rounded_outline(rim, w, h, r, t)
    rimf = (rim.astype(np.float32) / 255.0)[..., None] * (0.95 if (active or armed) else 0.55)
    canvas = canvas * (1 - rimf) + np.array(rim_col, np.float32) * rimf
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    # label
    thick = 2 if scale >= 0.42 else 1
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cy = h // 2
    if icon:
        s = max(4, min(7, h // 5))
        cx = 12
        pts = ([(cx - s, cy - s), (cx + s, cy - s), (cx, cy + s)] if icon == "open"
               else [(cx - s // 2 - 1, cy - s), (cx + s - 1, cy), (cx - s // 2 - 1, cy + s)])
        cv2.fillPoly(img, [np.array(pts, np.int32)], accent if enabled else fg, cv2.LINE_AA)
    x = pad if align == "l" else w // 2 - tw // 2 + (pad - 8) // 2
    ly = cy + th // 2 - (14 if sub else 0)
    if glyph:
        from . import icons
        if sub:                                                    # menu card: a big icon above the title
            gs = int(min(44, h * 0.26))
            icons.draw(img, glyph, w // 2, int(h * 0.27), gs, fg, 2)
            ly += int(h * 0.12)
        else:                                                      # icon left of the label, the pair centred
            gs = int(min(28, h * 0.48))
            gap = 9 if label else 0
            if not label:                                          # icon only: centred
                x = w // 2 + gs // 2
            elif align != "l":
                x = w // 2 - (gs + gap + tw) // 2 + gs + gap
            icons.draw(img, glyph, int(x - gap - gs / 2), cy, gs, fg, 2 if gs >= 18 else 1)
    cv2.putText(img, label, (int(x), ly), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)
    if sub:                                                        # second line, smaller and softer
        ss = 0.5
        (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, ss, 1)
        while sw > w - 24 and ss > 0.34:
            ss -= 0.03
            (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, ss, 1)
        sc_col = tuple(int(0.62 * f + 0.38 * c) for f, c in zip(fg, color))
        cv2.putText(img, sub, (w // 2 - sw // 2, ly + 30), cv2.FONT_HERSHEY_SIMPLEX, ss, sc_col, 1, cv2.LINE_AA)
    if badge:                                                      # the key number, in a gold disc top-left
        cv2.circle(img, (22, 22), 13, accent, -1, cv2.LINE_AA)
        (bw_, bh_), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.putText(img, badge, (22 - bw_ // 2, 22 + bh_ // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (32, 17, 1), 2,
                    cv2.LINE_AA)
    if note:
        (nw, nh), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        if x + tw + 16 < w - 10 - nw:
            cv2.putText(img, note, (w - 10 - nw, cy + nh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        note_color or (255, 255, 255), 1, cv2.LINE_AA)
    a = body
    out[M:M + h, M:M + w, :3] = img.astype(np.float32)
    out[M:M + h, M:M + w, 3] = np.maximum(out[M:M + h, M:M + w, 3] * (1 - a), a) if enabled else a
    # shadow pixels are black: colour 0 where only the shadow shows
    alpha = np.ascontiguousarray(out[..., 3], np.float32)
    sp = (np.clip(out[..., :3], 0, 255).astype(np.uint8), alpha, (1 - alpha).astype(np.float32))
    _SPRITES[key] = sp
    return sp


def _rounded_outline(m, w, h, r, t):
    """A t px ring along the rounded edge (outer shape minus the inset one), written into uint8 m."""
    outer = _mask(w, h, r)
    inner = np.zeros_like(outer)
    if w > 2 * t and h > 2 * t:
        inner[t:h - t, t:w - t] = _mask(w - 2 * t, h - 2 * t, max(0, r - t))
    m[:] = (np.clip(outer - inner, 0, 1) * 255).astype(np.uint8)


def _crop(arr, sy, sx, h, w):
    return arr if (sy == 0 and sx == 0 and arr.shape[0] == h and arr.shape[1] == w) else \
        np.ascontiguousarray(arr[sy:sy + h, sx:sx + w])


def blit(img, sprite, x, y):
    """Composite a sprite (colour uint8, alpha, 1 - alpha as float32 maps) whose top-left (shadow margin included)
    lands at x, y - one OpenCV blendLinear (SIMD), not numpy floats."""
    col, a, na = sprite
    H, W = a.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img.shape[1], x + W), min(img.shape[0], y + H)
    if x2 <= x1 or y2 <= y1:
        return
    sx, sy, h, w = x1 - x, y1 - y, y2 - y1, x2 - x1
    roi = img[y1:y2, x1:x2]
    roi[:] = cv2.blendLinear(np.ascontiguousarray(roi), _crop(col, sy, sx, h, w), _crop(na, sy, sx, h, w),
                             _crop(a, sy, sx, h, w))


_WEIGHTS = {}


def _weights(w, h, r, rim_alpha):
    """Cached blend maps for a rounded panel: (body, 1-body, rim, 1-rim) float32."""
    key = (w, h, r, round(rim_alpha, 3))
    wt = _WEIGHTS.get(key)
    if wt is None:
        if len(_WEIGHTS) > 400:
            _WEIGHTS.clear()
        m = _mask(w, h, r)
        rm = np.zeros((h, w), np.uint8)
        _rounded_outline(rm, w, h, r, 1)
        rf = rm.astype(np.float32) * (rim_alpha / 255.0)
        wt = (m, (1 - m).astype(np.float32), rf, (1 - rf).astype(np.float32))
        _WEIGHTS[key] = wt
    return wt


def glass(img, x1, y1, x2, y2, tint=(40, 24, 8), alpha=0.58, r=12, blur=9, rim=(255, 255, 255), rim_alpha=0.14):
    """Frosted glass over the picture behind: blurred, tinted, rounded, with a faint light rim on top."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    X1, Y1 = max(0, x1), max(0, y1)
    X2, Y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if X2 - X1 < 4 or Y2 - Y1 < 4:
        return
    roi = img[Y1:Y2, X1:X2]
    h, w = Y2 - Y1, X2 - X1
    body, nbody, rf, nrf = _weights(x2 - x1, y2 - y1, r, rim_alpha)
    sy, sx = Y1 - y1, X1 - x1
    small = cv2.resize(roi, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(0.6, blur / 4))
    small = cv2.addWeighted(small, 1 - alpha, np.full_like(small, tint), alpha, 0)        # tint while small
    frosted = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    src = np.ascontiguousarray(roi)
    out = cv2.blendLinear(src, frosted, _crop(nbody, sy, sx, h, w), _crop(body, sy, sx, h, w))
    if rim_alpha > 0 and h > 6:
        out = cv2.blendLinear(out, np.full_like(out, rim), _crop(nrf, sy, sx, h, w), _crop(rf, sy, sx, h, w))
    roi[:] = out


def frame(img, x1, y1, x2, y2, color=None, r=12, alpha=0.9):
    """A panel's edge: soft rounded rim (refined) instead of a hard 1 px gold box (flat style keeps the box)."""
    from . import brand, config
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if config.UI_STYLE != "refined":
        cv2.rectangle(img, (x1, y1), (x2, y2), color or brand.GOLD, 1, cv2.LINE_AA)
        return
    X1, Y1, X2, Y2 = max(0, x1), max(0, y1), min(img.shape[1], x2 + 1), min(img.shape[0], y2 + 1)
    w, h = x2 - x1 + 1, y2 - y1 + 1
    if X2 - X1 < 4 or Y2 - Y1 < 4:
        return
    _, _, rf, nrf = _weights(w, h, r, alpha)
    sy, sx, hh, ww = Y1 - y1, X1 - x1, Y2 - Y1, X2 - X1
    roi = img[Y1:Y2, X1:X2]
    src = np.ascontiguousarray(roi)
    roi[:] = cv2.blendLinear(src, np.full_like(src, color or (120, 96, 66)), _crop(nrf, sy, sx, hh, ww),
                             _crop(rf, sy, sx, hh, ww))


def card(img, x1, y1, x2, y2, color=(52, 34, 12), r=14):
    """A raised surface: rounded, top-lit, soft shadow, faint rim (refined); a plain filled box (flat)."""
    from . import config
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if config.UI_STYLE != "refined":
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        return
    if x2 - x1 < 8 or y2 - y1 < 8:
        return
    sp = button_sprite(x2 - x1, y2 - y1, tuple(int(c) for c in color), "", 0.5, (255, 255, 255))
    blit(img, sp, x1 - SHADOW, y1 - SHADOW)


def divider(img, x1, x2, y, color=(76, 162, 212), thick=1):
    """A section line that fades out at both ends (refined) instead of a hard 2 px bar."""
    from . import config
    x1, x2, y = int(x1), int(x2), int(y)
    if config.UI_STYLE != "refined":
        cv2.line(img, (x1, y), (x2, y), color, 2, cv2.LINE_AA)
        return
    if x2 <= x1 or not (0 <= y < img.shape[0]):
        return
    X1, X2 = max(0, x1), min(img.shape[1], x2)
    t = np.linspace(0, 1, x2 - x1, dtype=np.float32)[X1 - x1:X2 - x1]
    a = (np.minimum(1, np.minimum(t, 1 - t) * 6) * 0.85)[:, None]
    for dy in range(thick):
        if 0 <= y + dy < img.shape[0]:
            row = img[y + dy, X1:X2].astype(np.float32)
            img[y + dy, X1:X2] = (row * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


_BACKDROPS = {}


def backdrop(w, h, base):
    """The window background: a soft vertical gradient on the brand navy, a faint glow up top and a vignette -
    depth instead of a flat fill. Cached per size (blank() copies it)."""
    key = (w, h, tuple(base))
    bd = _BACKDROPS.get(key)
    if bd is None:
        b = np.array(base, np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        top = b * 1.0 + np.array([26, 14, 4], np.float32)               # lifted, slightly blue at the top
        g = (top * (1 - y[..., None]) + b * 0.78 * y[..., None]) * np.ones((1, w, 1), np.float32)
        glow = np.exp(-((x * 1.1) ** 2 + ((y - 0.02) * 3.2) ** 2))[..., None] * np.array([30, 22, 10], np.float32)
        vig = (1 - 0.28 * np.clip(x ** 2 + (y * 2 - 1) ** 2 - 0.35, 0, 1))[..., None]
        bd = np.clip((g + glow) * vig, 0, 255).astype(np.uint8)
        if len(_BACKDROPS) > 20:
            _BACKDROPS.clear()
        _BACKDROPS[key] = bd
    return bd


def pulse(period=0.6):
    return int(time.time() / period * 2) % 2 == 0
