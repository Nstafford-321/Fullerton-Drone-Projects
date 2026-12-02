"""FLIGHT HUB - the clean flying view (default; config.HUD_STYLE = "classic" brings back the old one).

  * the camera fills the window; a slim right RAIL holds the safety buttons (KILL is always one tap away)
  * MODE-AWARE overlays: racing -> corner BRACKETS on every gate (target gate bright, numbered, distance);
    people modes -> LOCK-ON CIRCLES on people (target ring turns + LOCK + distance); objects -> brackets
  * one status pill, one battery pill, one telemetry line - the rest of the telemetry is a tap away (DETAILS)
  * race: lap timer / gate count at the top, 3-2-1-GO countdown, result card + leaderboard after landing
  * HUB MAP (pins): green = gates cleared this lap, orange = next gate, grey = gates seen, blue = people,
    gold square = start; collapsible like the action bar (tabs at the edges)
  * EDGES view: what the gate vision sees - edges, gates accepted (green) and shapes turned down (red + why)
"""

import math
import time

import cv2
import numpy as np

from . import brand, config, style, units
from .osd import AMBER, HUD, WARN, WHITE, help_overlay, panel, text
from .ui import (BTN, GREEN, GREY, RED, TEAL, Button, MODE_LABEL, MODE_STYLE, blank, context_buttons, prompt_buttons,
                 rounded_rect, safety_buttons, speed_buttons)

W, H = config.DRONE_WIN_SIZE
RAIL = 147
FPV_W = W - RAIL
FPV_H = H
S = FPV_W / config.FRAME_W                     # camera px -> canvas px
ORANGE = (0, 150, 255)
GATE_NEXT = (0, 220, 255)
PIN_DONE = (60, 200, 60)
PIN_NEXT = (0, 150, 255)
PIN_SEEN = (150, 150, 150)
PIN_PERSON = (240, 160, 40)                    # blue (BGR)
PERSON = (240, 170, 60)


def default_state():
    """What the FLIGHT HUB shows: action bar, map, telemetry line (info), full telemetry (details), EDGES view."""
    return {"actions": True, "map": True, "info": True, "details": False, "edges": False}


# ---------------------------------------------------------------- small drawing helpers
def _pill(img, x, y, txt, color, scale=0.6, thick=2, fill=brand.NAVY, alpha=0.62, anchor="l", pad=10):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    if config.UI_STYLE == "refined":
        pad = pad + 4                                     # a true pill: frosted glass, round ends, faint tinted rim
        x1 = x if anchor == "l" else (x - tw - 2 * pad if anchor == "r" else x - tw // 2 - pad)
        x2, y1, y2 = x1 + tw + 2 * pad, y, y + th + 2 * (pad - 4)
        from . import style
        style.glass(img, x1, y1, x2, y2, tint=fill, alpha=max(alpha, 0.55), r=(y2 - y1) // 2, rim=color,
                    rim_alpha=0.5)
        cv2.putText(img, txt, (x1 + pad, y2 - (pad - 4)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                    cv2.LINE_AA)
        return x2, y2
    x1 = x if anchor == "l" else (x - tw - 2 * pad if anchor == "r" else x - tw // 2 - pad)
    x2, y1, y2 = x1 + tw + 2 * pad, y, y + th + 2 * pad
    roi = img[max(0, y1):y2, max(0, x1):x2]
    if roi.size:
        cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, fill), alpha, 0, dst=roi)
    rounded_rect(img, x1, y1, x2, y2, color, 1, r=5)
    cv2.putText(img, txt, (x1 + pad, y2 - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return x2, y2


def _brackets(img, q, color, thick=2, frac=0.22):
    """Corner brackets on a quad (TL TR BR BL) - the racing look."""
    q = np.asarray(q, float)
    for i in range(4):
        p, a, b = q[i], q[(i + 1) % 4], q[(i - 1) % 4]
        for o in (a, b):
            e = p + (o - p) * frac
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in e), color, thick, cv2.LINE_AA)


def _quad_of(det):
    if det.keypoints is not None and len(det.keypoints) == 4:
        from .detection import order_quad
        return order_quad(np.asarray(det.keypoints, float)) * S
    x1, y1, x2, y2 = (v * S for v in det.box)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


# ---------------------------------------------------------------- mode-aware overlays
def race_brackets(img, gate_dets, core, res):
    """Every gate in view gets corner brackets; the target gate is bright, numbered, with its distance."""
    from .detection import gate_pose
    tgt = res.out.target
    nxt = getattr(core.brain, "passes", 0) + 1
    pg = res.out.overlay.get("predicted_gate")
    if pg is not None:                     # where the map + estimate say the next gate is: blue, green when LOCKED
        cx, cy, hf = pg["center"][0] * S, pg["center"][1] * S, max(12.0, pg["half"] * S)
        col = (90, 220, 90) if pg["locked"] else (230, 160, 60)
        h_, w_ = img.shape[:2]
        if -hf < cx < w_ + hf and -hf < cy < h_ + hf:
            cv2.rectangle(img, (int(cx - hf), int(cy - hf)), (int(cx + hf), int(cy + hf)), col, 2, cv2.LINE_AA)
            _pill(img, int(cx), min(h_ - 120, int(cy + hf + 10)),          # below the box (the gate label is above)
                  "LOCKED" if pg["locked"] else f"GATE {pg['gate']} PREDICTED", col, 0.5, 1, anchor="c")
    for g in gate_dets:
        is_t = tgt is not None and getattr(tgt, "cls", "") == "gate" and tgt.track_id == g.track_id
        q = _quad_of(g)
        _brackets(img, q, GATE_NEXT if is_t else (200, 200, 200), 4 if is_t else 2)
        if is_t:
            p = gate_pose(g, res.state.pitch)
            lab = f"GATE {nxt}" + (f"  {p.dist / 100:.1f} m" if p else "")
            x, y = int(q[:, 0].min()), int(q[:, 1].min()) - 34
            _pill(img, x, max(48, y), lab, GATE_NEXT, 0.6, 2)


def lockon_circles(img, dets, core, res):
    """People: a circle each (label P1, P2 ...); the target: a turning ring with LOCK + distance.
    Objects (LOCK-ON): brackets; the selected / target one bright."""
    tgt = res.out.target
    sel = res.out.overlay.get("selected_id")
    t = time.time()
    for d in dets:
        cx, cy = d.cx * S, d.cy * S
        is_t = tgt is not None and d.track_id == tgt.track_id
        is_sel = sel is not None and d.track_id == sel
        if d.cls == "person":
            r = int(min(130, max(18, 0.36 * max(d.w, d.h) * S)))
            if is_t:
                cv2.circle(img, (int(cx), int(cy)), r, GATE_NEXT, 3, cv2.LINE_AA)
                for k in range(4):                                     # turning ticks
                    a = t * 2.0 + k * math.pi / 2
                    p1 = (int(cx + (r - 10) * math.cos(a)), int(cy + (r - 10) * math.sin(a)))
                    p2 = (int(cx + (r + 12) * math.cos(a)), int(cy + (r + 12) * math.sin(a)))
                    cv2.line(img, p1, p2, GATE_NEXT, 3, cv2.LINE_AA)
                dist = res.out.target_dist
                _pill(img, int(cx), int(cy - r - 40), "LOCK" + (f"  {dist / 100:.1f} m" if dist else ""),
                      GATE_NEXT, 0.55, 2, anchor="c")
            else:
                cv2.circle(img, (int(cx), int(cy)), r, PERSON if not is_sel else WHITE, 2 if is_sel else 1, cv2.LINE_AA)
                text(img, f"P{d.track_id}", (int(cx), int(cy - r - 6)), 0.5, PERSON, 1, anchor="c")
        else:
            q = _quad_of(d)
            col = GATE_NEXT if is_t else (WHITE if is_sel else (190, 120, 200))
            _brackets(img, q, col, 3 if (is_t or is_sel) else 1)
            text(img, d.cls, (int(q[0][0]), int(q[0][1]) - 6), 0.45, col, 1)


# ---------------------------------------------------------------- hub map with pins
def map_items(core):
    """Everything the map shows, in the odometry frame: gates with a state, people, virtual gates."""
    from .controllers import GateBrain, _near3
    o = core.odom
    items = {"gates": [], "people": [], "ar": [], "trail": list(o.trail), "drone": (o.x, o.y, o.heading)}
    b = core.brain
    gb = b if isinstance(b, GateBrain) else next((x for x in core.brains.values() if isinstance(x, GateBrain)), None)
    if gb is not None and gb.course.gates:
        nxt = gb.course.next_after(gb.last_gate) if gb.last_gate is not None else None
        for i, g in enumerate(gb.course.gates):
            done = any(_near3(p, g["pos"], 110) for p, _ in gb.passed_world)
            st = "next" if i == nxt else ("done" if done else "todo")
            items["gates"].append((g["pos"], g.get("heading", 0.0), st))
    if gb is not None:
        if gb.target_world is not None and not any(s == "next" for _, _, s in items["gates"]):
            items["gates"].append((gb.target_world, getattr(gb, "target_heading", 0.0), "next"))
        for s in gb.seen:
            items["gates"].append((s["pos"], None, "seen"))
    sdb = getattr(core, "spatial", None)                       # people pins remembered this flight (spatial DB)
    if sdb is not None:
        for px, py, lab in sdb.recent_people():
            if not any(math.hypot(px - q[0], py - q[1]) < 60 for q in items["people"]):
                items["people"].append((px, py, lab))
    ar = getattr(core, "ar", None)
    items["room"], items["pads"] = [], {}
    if ar is not None and ar.active:
        for g in ar.gates:
            idx = g.gid - 1
            st = "next" if (idx == ar.next and not ar.finished) else ("done" if idx < ar.next or ar.finished else "todo")
            items["ar"].append((g.pos, math.degrees(g.axis), st, g.gid))
        items["room"] = ar.room_corners()                      # the classroom's walls
        if items["room"]:
            from .arcourse import room_pads
            items["pads"] = room_pads()                        # mission pads on the floor
    return items


_TURBO = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


def cloud_view(img, rect, core, t, max_pts=12000):
    """The room in 3D (core.cloud, TRAINING_PLAN phase 4): voxels coloured by HEIGHT (floor blue -> 3 m red), the
    flown path, the gates (gold), the drone (white), from a camera slowly orbiting the drone. ~2-4 ms."""
    x1, y1, x2, y2 = rect
    roi = img[y1:y2, x1:x2]
    key = (id(core), x2 - x1, y2 - y1)
    c = _CLOUD_VIEW.get(key)
    if c is not None and 0 <= t - c[0] < config.CLOUD_VIEW_S and c[1].shape == roi.shape:
        roi[:] = c[1]                                                  # redrawn a moment ago: reuse it
        return
    _cloud_draw(img, rect, core, t, max_pts)
    _CLOUD_VIEW[key] = (t, roi.copy())


_CLOUD_VIEW = {}


def _flight_lessons(core):
    """The racer's mistakes this flight that carry a position (controllers.GateBrain._lesson)."""
    from .controllers import GateBrain
    gb = next((b for b in getattr(core, "brains", {}).values() if isinstance(b, GateBrain)), None)
    return [les for les in (getattr(gb, "lessons", None) or []) if "x" in les]


def learned_card(img, core, now=None):
    """WHAT I LEARNED (after landing, LEARNED_CARD_S): what this flight taught it + what was trimmed - top right."""
    card = getattr(core, "learned_card", None)
    if not card or (now or time.time()) > card[1]:
        return
    lines = card[0]
    w = 470
    h = 34 + 22 * len(lines)
    x1, y1 = img.shape[1] - w - 8, 44
    panel(img, x1, y1, x1 + w, y1 + h, 0.82)
    style.frame(img, x1, y1, x1 + w, y1 + h, brand.GOLD, r=14, alpha=0.6)
    text(img, "WHAT I LEARNED THIS FLIGHT", (x1 + 12, y1 + 24), 0.6, brand.GOLD, 2)
    for i, ln in enumerate(lines):
        last = i == len(lines) - 1
        text(img, ("" if last else "+ ") + ln[:62], (x1 + 12, y1 + 48 + 22 * i), 0.42 if last else 0.5,
             (170, 170, 170) if last else WHITE, 1)


def _splat(roi, u, v, z, col, size_k, max_px=9):
    """Z-buffered square splats: a point at depth z covers size_k / z pixels (its voxel's size on screen)."""
    h, w = roi.shape[:2]
    s = np.clip((size_k / np.maximum(z, 1.0)).round().astype(np.int32), 1, max_px)
    zbuf = np.full(h * w, np.inf, np.float32)
    keyb = np.full(h * w, -1, np.int64)
    for k in range(1, max_px + 1):
        sel = np.nonzero(s == k)[0]
        if not len(sel):
            continue
        h0 = k // 2
        for du in range(-h0, k - h0):
            for dv in range(-h0, k - h0):
                uu, vv = u[sel] + du, v[sel] + dv
                okp = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                pix = vv[okp] * w + uu[okp]
                zz = z[sel][okp]
                np.minimum.at(zbuf, pix, zz)
                win = zz <= zbuf[pix]
                keyb[pix[win]] = sel[okp][win]
    hit = np.nonzero(keyb >= 0)[0]
    roi[hit // w, hit % w] = col[keyb[hit]]                # (roi is a view into the canvas - index, don't reshape)


def _cloud_draw(img, rect, core, t, max_pts, view=None):
    """view (the 3D MAP window): {"az": deg or None (auto orbit), "el": deg, "zoom": x} - the mouse moves it;
    the angle actually drawn is written back as view["az_now"]."""
    x1, y1, x2, y2 = rect
    roi = img[y1:y2, x1:x2]
    cv2.addWeighted(roi, 0.2, _solid(roi.shape, brand.NAVY), 0.8, 0, dst=roi)
    style.frame(img, x1, y1, x2, y2, r=10)
    cloud = getattr(core, "cloud", None)
    if cloud is not None:
        pts, cols = cloud.colored(max_stale=3)
    else:
        pts, cols = np.zeros((0, 3), np.float32), None
    o = core.odom
    tgt = np.array([o.x, o.y, float(getattr(core, "_h_est", None) or 100.0)], np.float32)
    if len(pts):
        reach = float(np.percentile(np.linalg.norm(pts[:, :2] - tgt[:2], axis=1), 90))
    else:
        reach = 300.0
    big = (x2 - x1) > 420
    r_cam = max(350.0, (1.35 if big else 1.6) * reach)
    az_deg, el_deg = (t * (7.0 if big else 12.0)) % 360.0, 30.0
    if view is not None:                                               # the 3D MAP window: the mouse's camera
        az_deg = view["az"] if view.get("az") is not None else az_deg
        el_deg = view.get("el", el_deg)
        r_cam *= view.get("zoom", 1.0)
        view["az_now"] = az_deg
    az, el = math.radians(az_deg), math.radians(el_deg)
    cam = tgt + r_cam * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], np.float32)
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(np.array([0, 0, 1.0], np.float32), fwd)          # (x fwd, y right, z up: right = z x fwd)
    right /= max(np.linalg.norm(right), 1e-6)
    up = np.cross(fwd, right)
    w, h = x2 - x1, y2 - y1
    f = 0.9 * w

    def proj(p):
        d = p - cam
        zc = d @ fwd
        ok = zc > 10
        u = (w / 2 + f * (d @ right) / np.maximum(zc, 1)).astype(np.int32)
        v = (h / 2 - f * (d @ up) / np.maximum(zc, 1)).astype(np.int32)
        return u, v, zc, ok

    def seg3(a, b, colr, th=1):
        u, v, _, ok = proj(np.array([a, b], np.float32))
        if ok.all():
            cv2.line(roi, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), colr, th, cv2.LINE_AA)

    # floor grid (1 m) round the drone: depth + scale at a glance
    gr = int(min(max(reach, 300.0), 1200.0) // 100 + 1) * 100
    gx0, gy0 = round(float(tgt[0]) / 100) * 100, round(float(tgt[1]) / 100) * 100
    for k in range(-gr, gr + 1, 100):
        seg3((gx0 + k, gy0 - gr, 0), (gx0 + k, gy0 + gr, 0), (70, 55, 40))
        seg3((gx0 - gr, gy0 + k, 0), (gx0 + gr, gy0 + k, 0), (70, 55, 40))
    height = config.STATION_CLOUD_COLOUR == "HEIGHT" or cols is None
    if len(pts):
        if len(pts) > max_pts:
            sel = np.linspace(0, len(pts) - 1, max_pts).astype(int)
            pts = pts[sel]
            cols = cols[sel] if cols is not None else None
        u, v, zc, ok = proj(pts)
        ok &= (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
        order = np.argsort(-zc[ok])                                     # far first, near on top
        uu, vv, zz = u[ok][order], v[ok][order], zc[ok][order]
        if height:
            col = _TURBO[np.clip(pts[ok][order, 2] / 300.0 * 255, 0, 255).astype(np.uint8)]
        else:
            col = cols[ok][order]
        if view is not None and view.get("splat"):                     # VIEW 3D: every point as big as its voxel
            _splat(roi, uu, vv, zz, col, f * float(view["splat"]))     # on screen, nearest wins -> solid surfaces
        else:
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                roi[vv + dv, uu + du] = col
            near = zz < 0.85 * r_cam                                    # near points drawn bigger (3 px)
            for du, dv in ((-1, 0), (0, -1), (-1, -1), (2, 0), (0, 2)):
                roi[vv[near] + dv, uu[near] + du] = col[near]
    tr = list(o.trail)[-400:]
    if len(tr) > 1:                                                    # flown path at the drone's current height
        p3 = np.array([[a, b, tgt[2]] for a, b in tr], np.float32)
        u, v, _, ok = proj(p3)
        q = np.stack([u, v], axis=1)[ok]
        if len(q) > 1:
            cv2.polylines(roi, [q.reshape(-1, 1, 2)], False, MAP_TRAIL, 2 if big else 1, cv2.LINE_AA)
    gcol = {"done": PIN_DONE, "next": PIN_NEXT, "todo": (230, 230, 230)}
    half = config.GATE_OPENING_CM / 2
    for p, hd, st in map_items(core)["gates"]:                         # gates as real 3D frames, facing their way
        if st == "seen":
            continue
        cz = float(p[2]) if len(p) > 2 else 100.0
        a = math.radians(hd or 0.0)
        sx, sy = -math.sin(a) * half, math.cos(a) * half               # across the opening (horizontal)
        c4 = [(p[0] - sx, p[1] - sy, cz - half), (p[0] + sx, p[1] + sy, cz - half),
              (p[0] + sx, p[1] + sy, cz + half), (p[0] - sx, p[1] - sy, cz + half)]
        for i in range(4):
            seg3(c4[i], c4[(i + 1) % 4], gcol.get(st, brand.GOLD), 2)
    for les in _flight_lessons(core):                                  # where it went wrong this flight: red X
        u, v, _, ok = proj(np.array([[les["x"], les["y"], les["z"]]], np.float32))
        if ok[0] and 3 <= u[0] < w - 3 and 3 <= v[0] < h - 3:
            q = (int(u[0]), int(v[0]))
            cv2.line(roi, (q[0] - 6, q[1] - 6), (q[0] + 6, q[1] + 6), (40, 40, 255), 2, cv2.LINE_AA)
            cv2.line(roi, (q[0] - 6, q[1] + 6), (q[0] + 6, q[1] - 6), (40, 40, 255), 2, cv2.LINE_AA)
            if big:
                cv2.putText(roi, les.get("kind", ""), (q[0] + 8, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (90, 90, 255), 1, cv2.LINE_AA)
    u, v, _, ok = proj(tgt[None, :])
    if ok[0] and getattr(core, "show_drone", True):                    # the drone + its nose
        hd = math.radians(o.heading)
        seg3(tgt, (tgt[0] + 60 * math.cos(hd), tgt[1] + 60 * math.sin(hd), tgt[2]), (255, 255, 255), 2)
        cv2.circle(roi, (int(u[0]), int(v[0])), 5, (255, 255, 255), -1, cv2.LINE_AA)
    n = len(cloud) if cloud is not None else 0
    lab = f"3D MAP  {n} pts  " + ("height colours" if height else "camera colours")
    cv2.putText(img, lab, (x1 + 6, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if big else 0.4, brand.GOLD, 1,
                cv2.LINE_AA)
    if big:
        cv2.putText(img, "gates: green done  orange next  white to fly    red X = mistake    grid 1 m",
                    (x1 + 6, y2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)


MAP_WALL = (200, 225, 240)                     # mapped obstacles (warm white, BGR)
MAP_FREE = (150, 110, 50)                      # explored free space (steel blue)
MAP_TRAIL = (190, 150, 80)
MAP_CONE = (80, 255, 120)
_MAP_VIEW = {}                                 # id(core) -> smoothed (k, cx, cy): the auto-zoom eases, no jumps
_SOLID = {}


def _solid(shape, colour):
    """A cached one-colour image (blend source for the map)."""
    key = (shape, tuple(colour))
    if key not in _SOLID:
        if len(_SOLID) > 16:
            _SOLID.clear()
        _SOLID[key] = np.full(shape, colour, np.uint8)
    return _SOLID[key]


def _map_extent(core, it, mw):
    """World points the map must show: pins, the recent path, the drone, home - and mapped obstacles within
    MAP_VIEW_OBST_CM of the drone (the surroundings), not every stray cell of a 30 m grid."""
    pts = [(p[0], p[1]) for p, _, _ in it["gates"]] + [(p[0], p[1]) for p, _, _, _ in it["ar"]] + \
          [(x, y) for x, y, _ in it["people"]] + it["trail"][-200:] + [it["drone"][:2], (0.0, 0.0)] + \
          list(it.get("room", []))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if mw is not None:
        dx, dy = it["drone"][:2]
        r = getattr(config, "MAP_VIEW_OBST_CM", 450.0)
        a0, b0 = mw.cell(dx - r, dy - r)
        a1, b1 = mw.cell(dx + r, dy + r)
        a0, b0, a1, b1 = max(a0, 0), max(b0, 0), min(a1, mw.n), min(b1, mw.n)
        if a1 > a0 and b1 > b0:
            ii, jj = np.nonzero(mw.log[a0:a1, b0:b1] > 0.6)
            if ii.size:
                xs += [mw.origin + (a0 + ii.min()) * mw.res, mw.origin + (a0 + ii.max() + 1) * mw.res]
                ys += [mw.origin + (b0 + jj.min()) * mw.res, mw.origin + (b0 + jj.max() + 1) * mw.res]
    return min(xs), max(xs), min(ys), max(ys)


def _nice_m(span_cm):
    """A round scale-bar length (cm) about a quarter of the map's width."""
    for v in (50, 100, 200, 500, 1000, 2000, 5000):
        if v >= span_cm / 5:
            return v
    return 10000


def hub_map(img, rect, core, legend=True):
    """The FLIGHT HUB map (odometry frame, take-off heading up): the SURROUNDINGS from the camera-only occupancy
    map as soft shading (obstacles light, explored free space blue, unknown navy), the flown PATH (older part
    dimmer), HOME, gates with their FACING (bar across the opening + a tick the way to fly through), seen gates,
    people pins, and the drone with its camera's view CONE. Auto-zooms to the content (eased, no jumps); a scale
    bar bottom-right. ~1-2 ms."""
    x1, y1, x2, y2 = rect
    roi = img[y1:y2, x1:x2]
    cv2.addWeighted(roi, 0.25, _solid(roi.shape, brand.NAVY), 0.75, 0, dst=roi)
    it = map_items(core)
    mw = getattr(core, "map", None)
    if mw is None or not getattr(mw, "scans", 0) or not config.MAP_ON:
        mw = None
    top = y1 + (22 if legend else 4)
    w_, h_ = x2 - x1 - 12, y2 - top - 8
    lo_x, hi_x, lo_y, hi_y = _map_extent(core, it, mw)
    span_x, span_y = max(300.0, hi_x - lo_x) * 1.15, max(300.0, hi_y - lo_y) * 1.15
    k_t = min(w_ / span_y, h_ / span_x)
    cx_t, cy_t = (hi_x + lo_x) / 2, (hi_y + lo_y) / 2
    vkey = (id(core), x2 - x1, y2 - y1)              # per map size: the hub's and GROUND CONTROL's zoom separately
    v = _MAP_VIEW.get(vkey)
    if v is None or k_t < v[0] * 0.98:                # zoom OUT at once (keep everything in view), in gently
        k, cx, cy = k_t, cx_t, cy_t
    else:
        k = v[0] + 0.15 * (k_t - v[0])
        cx, cy = v[1] + 0.25 * (cx_t - v[1]), v[2] + 0.25 * (cy_t - v[2])
    _MAP_VIEW[vkey] = (k, cx, cy)
    mx, my = (x1 + x2) // 2, (top + y2) // 2

    def px(wx, wy):                                   # forward = up, right = right
        return int(mx + (wy - cy) * k), int(my - (wx - cx) * k)

    if mw is not None:                                # surroundings: occupancy as soft shading
        sub = roi[top - y1:, :]
        hs, ws = sub.shape[:2]
        i0, j0 = mw.cell(cx - (y2 - my) / k, cy - (mx - x1) / k)            # only the cells in view
        i1, j1 = mw.cell(cx + (my - top) / k, cy + (x2 - mx) / k)
        i0, j0, i1, j1 = max(i0 - 1, 0), max(j0 - 1, 0), min(i1 + 2, mw.n), min(j1 + 2, mw.n)
        if i1 > i0 and j1 > j0:
            oi, oj = mw.origin + (i0 + 0.5) * mw.res, mw.origin + (j0 + 0.5) * mw.res
            M = np.float32([[0.0, k * mw.res, mx - x1 + (oj - cy) * k],      # cells (col = y, row = x)
                            [-k * mw.res, 0.0, my - top - (oi - cx) * k]])   # -> map pixels
            lg = mw.log[i0:i1, j0:j1]
            # one 8-bit picture: obstacle alpha in channel 0 (0.2 .. 1.8 log-odds), free-space alpha in channel 1
            # (obstacles grown by a cell: a 10 cm wall is ~2 px here - too thin to see at a glance)
            a8 = cv2.merge([cv2.dilate(np.clip((lg - 0.2) * (250 / 1.2), 0, 250).astype(np.uint8),
                                       np.ones((2, 2), np.uint8)),
                            np.clip(lg * (-90 / 1.2), 0, 90).astype(np.uint8)])
            a8 = cv2.warpAffine(a8, M, (ws, hs), flags=cv2.INTER_LINEAR, borderValue=0)
            if a8.any():                              # per-pixel alpha blends in OpenCV (SIMD), not numpy floats
                ao, af = a8[:, :, 0].astype(np.float32) * (1 / 255), a8[:, :, 1].astype(np.float32) * (1 / 255)
                wall, free = _solid(sub.shape, MAP_WALL), _solid(sub.shape, MAP_FREE)
                sub[:] = cv2.blendLinear(cv2.blendLinear(sub, free, 1.0 - af, af), wall, 1.0 - ao, ao)
    style.frame(img, x1, y1, x2, y2, r=10)
    if it.get("room"):                                # virtual race: the room's walls + the mission pads on the floor
        cv2.polylines(img, [np.array([px(a, b) for a, b in it["room"]], np.int32)], True, MAP_WALL, 3, cv2.LINE_AA)
        for mid, (a, b) in it["pads"].items():
            q = px(a, b)
            cv2.rectangle(img, (q[0] - 5, q[1] - 5), (q[0] + 5, q[1] + 5), (90, 200, 90), 1, cv2.LINE_AA)
            text(img, f"m{mid}", (q[0] - 8, q[1] + 16), 0.33, (90, 200, 90), 1)
    tr = it["trail"]
    if len(tr) > 1:                                   # flown path: older part dim, the last ~10 s bright
        p_ = np.array([px(a, b) for a, b in tr], np.int32)
        cut = max(0, len(p_) - 60)
        if cut > 1:
            cv2.polylines(img, [p_[:cut + 1]], False, (120, 95, 55), 1, cv2.LINE_AA)
        cv2.polylines(img, [p_[cut:]], False, MAP_TRAIL, 2, cv2.LINE_AA)
    s0 = px(0, 0)                                     # home (take-off point)
    cv2.rectangle(img, (s0[0] - 6, s0[1] - 6), (s0[0] + 6, s0[1] + 6), brand.GOLD, -1)
    cv2.putText(img, "H", (s0[0] - 4, s0[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, brand.NAVY, 1, cv2.LINE_AA)
    col = {"done": PIN_DONE, "next": PIN_NEXT, "todo": (200, 200, 200), "seen": PIN_SEEN}

    def gate(q, hd, c, big):
        if hd is not None:                            # bar across the opening + tick the way to fly through
            a = math.radians(hd)
            bx, by = math.cos(a) * 9, math.sin(a) * 9
            fx, fy = math.sin(a) * 7, -math.cos(a) * 7
            cv2.line(img, (int(q[0] - bx), int(q[1] - by)), (int(q[0] + bx), int(q[1] + by)), c, 3, cv2.LINE_AA)
            cv2.line(img, q, (int(q[0] + fx), int(q[1] + fy)), c, 1, cv2.LINE_AA)
        cv2.circle(img, q, 6 if big else 3, c, 2 if big else -1, cv2.LINE_AA)
    for p, hd, st in it["gates"]:
        q = px(p[0], p[1])
        if st == "seen":
            cv2.circle(img, q, 5, PIN_SEEN, 1, cv2.LINE_AA)
            continue
        gate(q, hd, col[st], st == "next")
    for p, hd, st, gid in it["ar"]:
        q = px(p[0], p[1])
        gate(q, hd, col[st], st == "next")
        text(img, str(gid), (q[0] + 7, q[1] - 6), 0.35, col[st], 1)
    for x, y, lab in it["people"]:
        q = px(x, y)
        cv2.circle(img, q, 5, PIN_PERSON, -1, cv2.LINE_AA)
        text(img, lab, (q[0] + 6, q[1] + 4), 0.35, PIN_PERSON, 1)
    dx_, dy_, hd = it["drone"]                        # drone + its camera's view cone
    d = px(dx_, dy_)
    half = math.radians(config.HFOV_DEG / 2)
    a = math.radians(hd)
    L = 26
    cone = np.array([d, (int(d[0] + L * math.sin(a - half)), int(d[1] - L * math.cos(a - half))),
                     (int(d[0] + L * math.sin(a + half)), int(d[1] - L * math.cos(a + half)))], np.int32)
    bx0, by0 = max(cone[:, 0].min(), x1 + 1), max(cone[:, 1].min(), top)
    bx1, by1 = min(cone[:, 0].max() + 1, x2), min(cone[:, 1].max() + 1, y2)
    if bx1 > bx0 and by1 > by0:                       # translucent fill, only over the cone's own box
        patch = img[by0:by1, bx0:bx1]
        tint = patch.copy()
        cv2.fillConvexPoly(tint, cone - [bx0, by0], MAP_CONE, cv2.LINE_AA)
        cv2.addWeighted(tint, 0.3, patch, 0.7, 0, dst=patch)
    cv2.polylines(img, [cone], True, MAP_CONE, 1, cv2.LINE_AA)
    cv2.circle(img, d, 4, MAP_CONE, -1, cv2.LINE_AA)
    nose = (int(d[0] + 10 * math.sin(a)), int(d[1] - 10 * math.cos(a)))
    cv2.line(img, d, nose, (255, 255, 255), 2, cv2.LINE_AA)
    if legend:
        lx = x1 + 6
        for lab, c in (("done", PIN_DONE), ("next", PIN_NEXT), ("seen", PIN_SEEN), ("wall", MAP_WALL)):
            if lab == "wall":
                cv2.rectangle(img, (lx, y1 + 7), (lx + 8, y1 + 15), c, -1)
            else:
                cv2.circle(img, (lx + 4, y1 + 11), 4, c, -1, cv2.LINE_AA)
            text(img, lab, (lx + 11, y1 + 15), 0.35, WHITE, 1)
            lx += 13 + int(cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0][0]) + 3
        m = _nice_m(w_ / k)                           # scale bar
        bl = int(m * k)
        cv2.line(img, (x2 - 8 - bl, y2 - 8), (x2 - 8, y2 - 8), WHITE, 2)
        for xb in (x2 - 8 - bl, x2 - 8):
            cv2.line(img, (xb, y2 - 12), (xb, y2 - 4), WHITE, 1)
        text(img, f"{m / 100:g} m", (x2 - 8 - bl // 2, y2 - 14), 0.35, WHITE, 1, anchor="c")


# ---------------------------------------------------------------- race HUD
def race_hud(img, core, res):
    ov = res.out.overlay
    d = ov.get("race_director")
    r = ov.get("race")
    ar = getattr(core, "ar", None)
    if d and d["phase"] in ("COUNTDOWN", "TAKEOFF"):
        n = str(d.get("count", ""))
        sc = 6.0 if n != "GO" else 4.5
        (tw, th), _ = cv2.getTextSize(n, cv2.FONT_HERSHEY_DUPLEX, sc, 12)
        x, y = FPV_W // 2 - tw // 2, FPV_H // 2 + th // 2
        cv2.putText(img, n, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, (0, 0, 0), 22, cv2.LINE_AA)
        cv2.putText(img, n, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, GATE_NEXT if n != "GO" else (60, 230, 60), 12,
                    cv2.LINE_AA)
        _pill(img, FPV_W // 2, FPV_H // 2 + th // 2 + 30, d.get("course", ""), WHITE, 0.6, 1, anchor="c")
        return
    if d and d["phase"] in ("LANDING", "RESULT") and d.get("result"):
        result_card(img, d["result"], d.get("board", []), d.get("splits") or ())
        return
    txt = None
    if ar is not None and ar.active and (ar.laps or ar.lap_t0 is not None):
        cur = (time.time() - ar.lap_t0) if ar.lap_t0 is not None and not ar.finished else 0.0
        txt = f"LAP {min(len(ar.laps) + 1, ar.target_laps or 99)}/{ar.target_laps or '-'}   {cur:5.1f}s" + \
              (f"   BEST {min(ar.laps):.1f}s" if ar.laps else "") + f"   GATE {ar.next + 1}/{len(ar.gates)}"
    elif r and r["state"] not in ("IDLE",):
        lt = f"{r['lap_time']:5.1f}s" if r.get("lap_time") is not None else "  -  "
        laps = f"LAP {min(r['lap'] + 1, r['laps'] or 99)}/{r['laps']}" if r.get("laps") else f"GATE {r['passes'] + 1}"
        txt = f"{laps}   {lt}" + (f"   BEST {r['best']:.1f}s" if r.get("best") else "") + \
              (f"   TOTAL {r['total']:.1f}s" if r.get("total") is not None and r.get("laps") else "") + \
              f"   SPD {r['speed']}"
    if txt:
        _, y2 = _pill(img, FPV_W // 2, 50, txt, GATE_NEXT, 0.7, 2, anchor="c")
        sp = (d or {}).get("splits") or ()
        if sp and d.get("phase") == "RACING":                    # last gate's split, under the race bar
            g, s_ = sp[-1]
            _pill(img, FPV_W // 2, y2 + 4, f"GATE {g}  {s_:.2f}s", WHITE, 0.5, 1, anchor="c")


def _split_strip(img, x1, x2, y, splits):
    """Per-gate split times as a row of small bars (fastest green, slowest amber) with the seconds under them."""
    sp = list(splits)[-16:]
    if not sp:
        return
    n = len(sp)
    gap = 4
    bw = max(14, min(44, (x2 - x1 - gap * (n - 1)) // n))
    x0 = (x1 + x2) // 2 - (n * bw + (n - 1) * gap) // 2
    vals = [s for _, s in sp]
    lo, hi = min(vals), max(vals)
    for k, (g, s) in enumerate(sp):
        bx = x0 + k * (bw + gap)
        f = 0.35 + 0.65 * ((s - lo) / (hi - lo) if hi > lo else 0.5)
        bh = int(22 * f)
        col = (60, 200, 60) if s == lo else (AMBER if s == hi and hi > lo else (170, 150, 120))
        cv2.rectangle(img, (bx, y + 22 - bh), (bx + bw, y + 22), col, -1)
        lab = f"{s:.1f}" if bw >= 26 else f"{s:.0f}"
        (tw, _), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(img, lab, (bx + bw // 2 - tw // 2, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, WHITE, 1, cv2.LINE_AA)


def result_card(img, res_, board, splits=()):
    extra = 50 if splits else 0                     # (grows upward: the RACE AGAIN / NEXT COURSE row sits under it)
    w, h = 520, 300 + extra
    x1, y1 = FPV_W // 2 - w // 2, FPV_H // 2 - 150 - extra
    if config.UI_STYLE == "refined":                     # glass card, soft gold rim
        style.glass(img, x1, y1, x1 + w, y1 + h, tint=brand.NAVY, alpha=0.86, r=18, rim=brand.GOLD, rim_alpha=0.7)
    else:
        roi = img[y1:y1 + h, x1:x1 + w]
        roi[:] = (roi * 0.15 + np.array(brand.NAVY) * 0.85).astype(np.uint8)
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), brand.GOLD, 2, cv2.LINE_AA)
    ok = res_.get("status") == "FINISHED"
    text(img, "RACE COMPLETE" if ok else f"RACE {res_.get('status')}", (x1 + w // 2, y1 + 40), 0.95,
         (60, 230, 60) if ok else WARN, 2, anchor="c")
    text(img, res_.get("course", ""), (x1 + w // 2, y1 + 68), 0.55, WHITE, 1, anchor="c")
    tot = res_.get("total")
    text(img, f"{tot:.2f} s" if tot is not None else "-", (x1 + w // 2, y1 + 118), 1.4, GATE_NEXT, 3, anchor="c")
    laps = res_.get("laps") or []
    if len(laps) > 1:
        text(img, "laps  " + "   ".join(f"{x:.1f}" for x in laps[:6]), (x1 + w // 2, y1 + 145), 0.5, WHITE, 1,
             anchor="c")
    rank = res_.get("rank")
    hits = res_.get("contacts") or 0
    clean = f"   contacts {hits} (gates {res_.get('gate_hits', 0)})" if hits else "   clean run - no contacts"
    text(img, (f"#{rank} on the leaderboard   " if rank else "") + f"gates {res_.get('gates', 0)}" +
         ("   CRASHED" if res_.get("crashed") else clean), (x1 + w // 2, y1 + 176), 0.5,
         WARN if (res_.get("crashed") or hits) else brand.GOLD, 1, anchor="c")
    les = {k: n for k, n in (res_.get("lessons") or {}).items() if k != "contact"}
    if les or res_.get("adjust"):                   # learning from mistakes: what went wrong, what it changed
        line = "learned: " + ", ".join(f"{n} {k}" for k, n in les.items())
        if res_.get("adjust"):
            line += "  -> next race adjusted"
        text(img, line, (x1 + w // 2, y1 + 195), 0.42, AMBER, 1, anchor="c")
    verdict = []                                    # this flight: stick lag, speed through the gates, line error
    if res_.get("lag_s") is not None:
        verdict.append(f"lag {res_['lag_s']:.2f} s")
    if res_.get("commit_v") is not None:
        verdict.append(f"through the gates {res_['commit_v']} cm/s")
    if res_.get("line_cm") is not None:
        verdict.append(f"line +-{res_['line_cm']} cm")
    if res_.get("gate_cm") is not None:
        verdict.append(f"gates ~{res_['gate_cm']} cm")
    if verdict:
        text(img, "   ".join(verdict), (x1 + w // 2, y1 + (161 if len(laps) > 1 else 150)), 0.42, (200, 200, 200), 1,
             anchor="c")
    y = y1 + 204
    if splits:
        text(img, "GATE SPLITS (s)", (x1 + 20, y), 0.45, brand.GOLD, 1)
        _split_strip(img, x1 + 20, x1 + w - 20, y + 6, splits)
        y += extra
    text(img, "LEADERBOARD", (x1 + 20, y), 0.5, brand.GOLD, 1)
    for i, r in enumerate(board[:4]):
        text(img, f"{i + 1}.  {r.get('total', 0):7.2f} s   {r.get('time', '')[5:16]}", (x1 + 30, y + 22 * (i + 1)),
             0.5, (60, 230, 60) if r.get("time") == res_.get("time") else WHITE, 1)


# ---------------------------------------------------------------- course picker (simulator)
def course_picker(img, buttons, core, flying):
    """COURSES page over the camera: every simulator course (current one lit), NEW RANDOM COURSE, SHOWCASE, CLOSE.
    Picking loads it (the drone back on the start pad); asked while flying it lands first, then loads."""
    from . import courselib
    w = getattr(core.drone, "world", None)
    cur = getattr(w, "course_name", None) or config.SIM_COURSE or "playground"
    pending = getattr(core, "sim_course_pending", None)
    x1, y1, x2, y2 = 30, 52, FPV_W - 30, FPV_H - 66
    if config.UI_STYLE == "refined":
        style.glass(img, x1, y1, x2, y2, tint=brand.NAVY, alpha=0.88, r=18, rim=brand.GOLD, rim_alpha=0.6)
    else:
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(roi, 0.12, np.full_like(roi, brand.NAVY), 0.88, 0, dst=roi)
        rounded_rect(img, x1, y1, x2, y2, brand.GOLD, 2, r=10)
    text(img, "COURSES", (x1 + 24, y1 + 40), 1.0, brand.WHITE, 2)
    sub = (f"loading {pending.upper()} as soon as it has landed" if pending else
           "FLYING - picking a course LANDS first, then loads it" if flying else
           "tap a course: the gates change, the drone goes back on the start pad")
    text(img, sub, (x1 + 190, y1 + 36), 0.55, AMBER if (flying or pending) else brand.STEEL, 1)
    names = courselib.NAMES + ["playground"]
    cols, gap = 4, 12
    bw = (x2 - x1 - 40 - gap * (cols - 1)) // cols
    bh, pitch = 40, 52                                      # (what each course is: hover tooltip - controls.tip_for)
    for k, n in enumerate(names):
        r, c = divmod(k, cols)
        bx, by = x1 + 20 + c * (bw + gap), y1 + 62 + r * pitch
        col = (60, 110, 40) if n.startswith("ladder ") else ((110, 80, 40) if n == "playground" else (38, 104, 150))
        buttons.append(Button((bx, by, bx + bw, by + bh), n.upper(), f"simcourse:{n}", col, active=(n == cur),
                              scale=0.5))
    by = y2 - 62
    cols4 = (x2 - x1 - 40 - 3 * gap) // 4
    row = [("NEW RANDOM COURSE", "simcourse:random", (40, 130, 60), False),
           ("NEW RANDOM + GO", "simcourse:random+go", (0, 140, 60), False),
           ("SHOWCASE: " + ("ON" if config.SHOWCASE else "OFF"), "ui:showcase", TEAL, bool(config.SHOWCASE)),
           ("CLOSE", "ui:courses", GREY, False)]
    for k, (lab, cmd, col, act) in enumerate(row):
        bx = x1 + 20 + k * (cols4 + gap)
        buttons.append(Button((bx, by, bx + cols4, by + 46), lab, cmd, col, active=act, scale=0.55))
    lx = x1 + 22
    for lab, col in (("gate courses", (38, 104, 150)), ("stacked LADDERS (in at the top, out at the bottom)", (60, 110, 40)),
                     ("PLAYGROUND (people, objects, every mode)", (110, 80, 40))):
        rounded_rect(img, lx, by - 24, lx + 14, by - 12, col, -1, r=3)
        cv2.putText(img, lab, (lx + 20, by - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, brand.GOLD, 1, cv2.LINE_AA)
        lx += 20 + cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0] + 24
    cv2.putText(img, "SHOWCASE = every course in a row, hands-free", (x2 - 20 - cv2.getTextSize(
        "SHOWCASE = every course in a row, hands-free", cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0], by + 59),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, brand.STEEL, 1, cv2.LINE_AA)


def _fit(s, width, scale, thick=1):
    """s cut (with ..) to fit `width` px in FONT_HERSHEY_SIMPLEX at `scale`."""
    if cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] <= width:
        return s
    while s and cv2.getTextSize(s + "..", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > width:
        s = s[:-1]
    return s.rstrip(" ,-(") + ".."


def _caption(img, x, y, s):
    cv2.putText(img, s, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, brand.GOLD, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- the whole window
BIG_VIEW = {"az": None, "el": 30.0, "zoom": 1.0}      # the enlarged 3D map's camera (buttons turn / zoom it)
_BIG_CACHE = {}


def big_view_cmd(cmd):
    """ui:bigview:<left|right|up|down|in|out|orbit> - the enlarged 3D map's camera."""
    v = BIG_VIEW
    az = v["az"] if v["az"] is not None else v.get("az_now", 0.0)
    if cmd == "left":
        v["az"] = (az + 25.0) % 360.0
    elif cmd == "right":
        v["az"] = (az - 25.0) % 360.0
    elif cmd == "up":
        v["el"] = min(85.0, v["el"] + 12.0)
    elif cmd == "down":
        v["el"] = max(5.0, v["el"] - 12.0)
    elif cmd == "in":
        v["zoom"] = max(0.25, v["zoom"] * 0.8)
    elif cmd == "out":
        v["zoom"] = min(4.0, v["zoom"] * 1.25)
    elif cmd == "orbit":
        v.update(az=None, el=30.0, zoom=1.0)
    _BIG_CACHE.clear()


def _big_map(canvas, buttons, core, kind):
    """The tapped map card filling the camera area. 3D is redrawn ~4x a second (or at once after a turn / zoom)."""
    rect = (0, 0, FPV_W, FPV_H)
    cloud = getattr(core, "cloud", None)
    has3d = cloud is not None and len(cloud) > 50
    canvas[0:FPV_H, 0:FPV_W] = blank(FPV_W, FPV_H)[:, :]          # solid backdrop: no ghost of the camera
    if kind == "3d" and has3d:
        t = time.time()
        key = (round(t * 4) if BIG_VIEW["az"] is None else 0, BIG_VIEW["az"], BIG_VIEW["el"], BIG_VIEW["zoom"])
        c = _BIG_CACHE.get("img")
        if c is not None and c[0] == key and len(cloud) == c[2]:
            canvas[0:FPV_H, 0:FPV_W] = c[1]
        else:
            _cloud_draw(canvas, rect, core, t, max_pts=60000, view=BIG_VIEW)
            _BIG_CACHE["img"] = (key, canvas[0:FPV_H, 0:FPV_W].copy(), len(cloud))
    else:
        small = cv2.resize(canvas[0:FPV_H, 0:FPV_W], (FPV_W // 2, FPV_H // 2), interpolation=cv2.INTER_AREA)
        hub_map(small, (0, 0, FPV_W // 2, FPV_H // 2), core)              # (symbols sized for a small map)
        canvas[0:FPV_H, 0:FPV_W] = cv2.resize(small, (FPV_W, FPV_H), interpolation=cv2.INTER_LINEAR)
    x, y, h = 12, FPV_H - 112, 40                       # (above the action bar)
    row = []
    if kind == "3d" and has3d:
        row += [("<", "ui:bigview:left", 48), (">", "ui:bigview:right", 48), ("UP", "ui:bigview:up", 56),
                ("DOWN", "ui:bigview:down", 70), ("+", "ui:bigview:in", 48), ("-", "ui:bigview:out", 48),
                ("ORBIT", "ui:bigview:orbit", 86)]
    row += [("FLAT MAP" if kind == "3d" else "3D MAP", "ui:bigmap:flat" if kind == "3d" else "ui:bigmap:3d", 116),
            ("BACK TO CAMERA", "ui:bigmap:off", 170)]
    for lab, cmd, w in row:
        buttons.append(Button((x, y, x + w, y + h), lab, cmd, GREEN if cmd == "ui:bigmap:off" else GREY, scale=0.45))
        x += w + 6


def flight_hub(disp, core, res, info, rec_on, st, dets=(), gate_dets=(), edges_img=None):
    """disp: the camera frame (FRAME_W x FRAME_H) with world overlays (virtual gates, effects) but NO OSD.
    st: what to show - default_state() keys + "courses" (the course picker is open)."""
    canvas = blank(W, H, brand.NAVY)
    src = edges_img if (st.get("edges") and edges_img is not None) else disp
    if st.get("details"):
        from . import osd
        src = osd.draw(src.copy(), info, touch_ui=True)        # full classic telemetry on top of the camera
    canvas[0:FPV_H, 0:FPV_W] = cv2.resize(src, (FPV_W, FPV_H), interpolation=cv2.INTER_LINEAR)
    fpv = canvas[0:FPV_H, 0:FPV_W]
    s = res.state
    buttons = []
    b = core.brain
    is_sim = bool(getattr(core.drone, "is_sim", False))
    picker = bool(st.get("courses")) and is_sim
    racing = type(b).__name__ == "GateBrain" or (getattr(core, "ar", None) is not None and core.ar.active)
    # simulator 3RD PERSON view: the big picture is the chase camera - the drone camera's brackets / crosshair would
    # land in the wrong place on it (the drone camera is the inset, top-right)
    chase = is_sim and config.SIM_VIEW == "CHASE" and not st.get("edges")
    if config.SHOW_DETECTIONS and not st.get("edges") and not chase:
        if gate_dets and racing:
            race_brackets(fpv, gate_dets, core, res)
        if dets and not racing:
            lockon_circles(fpv, dets, core, res)
    # crosshair (small) while flying
    if s.is_flying and not picker and not chase and not st.get("details"):     # (DETAILS draws its own)
        from . import osd
        osd.crosshair(fpv, size=0.8)

    # ---- top: mode chips (left), battery / link / time (right)
    from .ui import visible_modes
    x = 8
    for n, lab, act in visible_modes(core):           # (TRACK = follow + lock-on; ICONIP only in the simulator)
        bw = 18 + int(cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)[0][0])
        buttons.append(Button((x, 6, x + bw, 36), lab, f"brain:{n}", MODE_STYLE.get(n, BTN) if act
                              else (50, 40, 30), active=act, scale=0.45))
        x += bw + 4
    if not st.get("details"):
        bat = s.battery
        bc = HUD if bat > config.LOW_BATTERY_WARN else (AMBER if bat > config.CRITICAL_BATTERY_LAND else WARN)
        link_ok = s.link_age < config.LINK_LOST_S
        ft = int(s.flight_time)
        hot = s.temph >= config.TEMP_WARN_C - 4             # warm: amber; HOT (>= TEMP_WARN_C): red - here in the
        tc = WARN if s.temph >= config.TEMP_WARN_C else AMBER    # corner, never a banner mid-screen
        col = WARN if not link_ok else (tc if hot else bc)
        sim = bool(info.get("sim"))
        relink = getattr(core.drone, "link_status", "ok") == "reconnecting"
        link_txt = "LINK" if link_ok else ("RECONNECTING - swap battery / switch Tello on" if relink else "NO LINK")
        corner = (f"{bat:.0f}%   {ft // 60:02d}:{ft % 60:02d}   {link_txt}"
                  + ("" if sim else ("   HOT " if s.temph >= config.TEMP_WARN_C else "   ") + units.temp(s.temph))
                  + ("   SIM" if sim else ""))
        _pill(fpv, FPV_W - 8, 6, corner, col, 0.55, 2, anchor="r")
        x_left = FPV_W - 8 - cv2.getTextSize(corner, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0] - 2 * (
            14 if config.UI_STYLE == "refined" else 10)
        pad = info.get("pad")
        if pad:                                           # controller chip: which pad, and its battery
            kind, pw = pad
            lvl = {"full": "FULL", "max": "FULL", "medium": "MED", "low": "LOW", "empty": "EMPTY",
                   "wired": "USB"}.get(str(pw), "")
            pc = WARN if lvl in ("LOW", "EMPTY") else (200, 200, 200)
            _pill(fpv, x_left - 8, 6, f"{kind} {lvl}".strip(), pc, 0.5, 1, anchor="r")
        # ---- status pill + warnings
        ov = res.out.overlay                              # (narrower while the race bar is up in the middle)
        race_bar = (ov.get("race") or {}).get("state", "IDLE") != "IDLE" or (core.ar.active if getattr(
            core, "ar", None) is not None else False) or ov.get("race_director")
        _pill(fpv, 8, 44, _fit(res.status or "", 330 if race_bar else 620, 0.6, 2), res.color, 0.6, 2)
    if rec_on and int(time.time() * 2) % 2 == 0:
        cv2.circle(fpv, (FPV_W - 20, 60), 8, (0, 0, 255), -1, cv2.LINE_AA)
    y = 96 if not st.get("details") else 150
    for w_ in (res.warnings or [])[:3]:
        _, y2 = _pill(fpv, FPV_W // 2, y, w_[:60], WHITE, 0.62, 2, fill=(0, 0, 150), alpha=0.85, anchor="c")
        y = y2 + 6
    learned_card(fpv, core)
    bar = st.get("actions")
    if not st.get("details") and not picker:
        race_hud(fpv, core, res)
        if st.get("info", True):
            # ---- telemetry line (bottom-left)
            o = core.odom
            rel = math.radians(o.home_bearing_rel)
            line = f"ALT {s.height / 100:.1f} m   SPD {o.speed / 100:.1f} m/s   HOME {o.distance / 100:.1f} m"
            bottom = FPV_H - (66 if bar else 46)
            x2, y2 = _pill(fpv, 8, bottom - 40, line, WHITE, 0.55, 1)
            ax, ay = x2 + 22, (bottom - 40 + y2) // 2
            cv2.circle(fpv, (ax, ay), 14, (60, 60, 60), -1, cv2.LINE_AA)
            cv2.arrowedLine(fpv, (int(ax - 9 * math.sin(rel)), int(ay + 9 * math.cos(rel))),
                            (int(ax + 10 * math.sin(rel)), int(ay - 10 * math.cos(rel))), AMBER, 2, cv2.LINE_AA,
                            tipLength=0.5)
            if info.get("next_hint"):
                _pill(fpv, FPV_W // 2, FPV_H - (106 if bar else 84), f"NEXT >  {info['next_hint']}"[:80],
                      HUD, 0.5, 1, anchor="c")
        if not s.is_flying and not s.busy and not res.out.overlay.get("race_director"):
            hint = "LANDED  -  TAKEOFF (T)  or  RACE GO" if racing else "LANDED  -  TAKEOFF (T)"
            _pill(fpv, FPV_W // 2, FPV_H // 2 + 80, hint, AMBER, 0.7, 2, anchor="c")
        cand, prog = info.get("gesture_prog", (None, 0))
        if cand is not None and getattr(cand, "value", "none") != "none" and prog > 0:
            x0, y0 = 8, 92
            cv2.rectangle(fpv, (x0, y0), (x0 + 220, y0 + 14), HUD, 1)
            cv2.rectangle(fpv, (x0, y0), (x0 + int(220 * min(prog, 1.0)), y0 + 14), HUD if prog >= 1 else AMBER, -1)
            text(fpv, f"hold {cand.value}", (x0 + 228, y0 + 12), 0.45, WHITE, 1)

    # ---- ONE WINDOW: a map card tapped -> it fills the view (3D: turn / zoom / orbit buttons on it), CLOSE -> camera
    big = st.get("bigmap")
    if big and not picker:
        _big_map(canvas, buttons, core, big)
    # ---- hub map: bottom-right, above the action bar - out of the way of the view ahead (gates come from the top /
    # middle). x hides it, the MAP tab (or the MAP chip on the rail / ',') brings it back; the expand corner of each
    # card makes it big
    mw, mh = 230, 170
    mbottom = FPV_H - (64 if bar else 44)
    mx1, my1 = FPV_W - mw - 8, mbottom - mh
    more = bool(st.get("more"))
    if st.get("map") and not picker and not big and not more:
        hub_map(canvas, (mx1, my1, mx1 + mw, my1 + mh), core)
        buttons.append(Button((mx1 + mw - 26, my1 + 2, mx1 + mw - 2, my1 + 26), "x", "ui:map", GREY, scale=0.4))
        buttons.append(Button((mx1 + mw - 54, my1 + 2, mx1 + mw - 30, my1 + 26), "[]", "ui:bigmap:flat", GREY,
                              scale=0.4))
        cloud = getattr(core, "cloud", None)
        if config.STATION_CLOUD_VIEW != "OFF" and cloud is not None and len(cloud) > 50:
            # the room in 3D next to the flat map (the same cloud as GROUND CONTROL's 3D MAP)
            cloud_view(canvas, (mx1 - mw - 8, my1, mx1 - 8, my1 + mh), core, time.time())
            buttons.append(Button((mx1 - 34, my1 + 2, mx1 - 10, my1 + 26), "[]", "ui:bigmap:3d", GREY, scale=0.4))
    elif not picker and not big and not more:
        buttons.append(Button((FPV_W - 84, mbottom - 32, FPV_W - 8, mbottom - 2), "MAP", "ui:map", GREY,
                              scale=0.45, icon="closed"))

    # ---- action bar (bottom): v hides it, the ACTIONS tab (or the BAR chip) brings it back
    if bar:
        panel(canvas, 0, FPV_H - 58, FPV_W, FPV_H, 0.55)
        acts = context_buttons(core, res, rec_on, 8, FPV_H - 52, FPV_W - 16 - 60, 46)
        for bt in acts:
            bt.scale = min(bt.scale, 0.5)
        buttons += acts
        buttons.append(Button((FPV_W - 64, FPV_H - 52, FPV_W - 8, FPV_H - 6), "v", "ui:actions", GREY, scale=0.5))
    else:
        buttons.append(Button((8, FPV_H - 36, 128, FPV_H - 6), "ACTIONS", "ui:actions", GREY, scale=0.45,
                              icon="closed"))

    prompt = res.out.overlay.get("prompt")
    if prompt and not picker:
        panel(canvas, 0, FPV_H - 190, FPV_W, FPV_H - 62, 0.6)
        text(canvas, res.status, (FPV_W // 2, FPV_H - 160), 0.7, AMBER, 2, anchor="c")
        buttons += prompt_buttons(prompt, 30, FPV_H - 140, FPV_W - 60, h=70)
    d = res.out.overlay.get("race_director")
    if d and d.get("phase") == "RESULT" and not picker:          # what next: race again / another course / done
        y0 = FPV_H // 2 + 162
        row = [("RACE AGAIN", "race:go", (0, 140, 60))]
        if is_sim:
            row += [("NEW RANDOM + GO", "simcourse:random+go", (40, 130, 60)),
                    ("NEXT COURSE", "simcourse:nextload", (60, 110, 40)), ("COURSES", "ui:courses", BTN)]
        row.append(("OK", "race:dismiss", GREY))
        bw2, gap = 136, 8
        x0 = FPV_W // 2 - (len(row) * bw2 + (len(row) - 1) * gap) // 2
        for k, (lab, cmd, col) in enumerate(row):
            buttons.append(Button((x0 + k * (bw2 + gap), y0, x0 + k * (bw2 + gap) + bw2, y0 + 42), lab, cmd, col,
                                  scale=0.5))
    if picker:
        course_picker(canvas, buttons, core, s.is_flying or bool(s.busy))
    if st.get("more") and not picker and not big:              # ONE WINDOW: Ground Control's extras, over the view
        from .ui import _clean_more, _clean_virtual
        x1, y1, x2 = FPV_W - 540, 48, FPV_W - 8
        panel(canvas, x1, y1, x2, FPV_H - 66, 0.85)
        secs = {"virtual": True, "more": True}
        y = _clean_virtual(buttons, core, secs, x1 + 10, x2 - 10, y1 + 10)
        _clean_more(canvas, buttons, core, secs, x1 + 10, x2 - 10, y + 6, bool(info.get("gestures_on")), rec_on)
        buttons.append(Button((x2 - 40, y1 + 6, x2 - 8, y1 + 34), "x", "ui:hubmore", GREY, scale=0.45))

    # ---- right rail: speed, safety (KILL always), race, course, view, tools
    rx = FPV_W + 6
    rw = RAIL - 12
    half = (rw - 4) // 2
    buttons.append(Button((rx, 6, rx + half, 36), "[ ]", "ui:fullscreen", GREY, scale=0.5))
    buttons.append(Button((rx + half + 4, 6, rx + rw, 36), "HELP", "ui:controls", brand.NAVY_3, scale=0.45))
    sp = speed_buttons(core, rx, 42, rw, 28, gap=3)
    for i, bt in enumerate(sp):                              # 2 x 2 grid
        r_, c_ = divmod(i, 2)
        bt.rect = (rx + c_ * (half + 4), 42 + r_ * 31, rx + c_ * (half + 4) + half, 42 + r_ * 31 + 27)
        bt.scale = 0.42
    buttons += sp
    saf = safety_buttons(s, rx, 108, rw, h=50, gap=6)
    for bt in saf:
        bt.scale = 0.5
        bt.label = {"rth": "RTH", "hover": "HOVER", "do:cancel": "CANCEL", "kill": "KILL"}.get(bt.cmd, bt.label)
    buttons += saf
    y = 108 + 6 * 56 + 4
    director = getattr(core, "director", None)
    if director is not None and (type(b).__name__ == "GateBrain" or director.active):
        buttons.append(Button((rx, y, rx + rw, y + 44), "RACE GO" if not director.active else "STOP RACE",
                              "race:go" if not director.active else "hover",
                              (0, 140, 60) if not director.active else RED, scale=0.55))
        y += 50
        if not is_sim and not director.active:                # real gates: a short run first - verdict on the card
            buttons.append(Button((rx, y, rx + rw, y + 34), f"PRACTICE ({config.PRACTICE_BUTTON_GATES} GATES)",
                                  "race:practice", (40, 110, 70), scale=0.45))
            y += 40
    w_ = getattr(core.drone, "world", None)
    if w_ is not None and is_sim:                             # simulator: change the course right here
        cname = getattr(w_, "course_name", None) or "playground"
        _caption(canvas, rx, y + 10, "SIM COURSE")
        buttons.append(Button((rx, y + 14, rx + rw, y + 48), cname.upper(), "ui:courses", (60, 110, 40),
                              active=picker, scale=0.42, icon="closed"))
        y += 54
    _caption(canvas, rx, y + 10, "VIEW")
    y += 14
    chips = [("MAP", "ui:map", st.get("map")), ("BAR", "ui:actions", st.get("actions")),
             ("INFO", "ui:info", st.get("info", True)), ("DETAILS", "ui:details", st.get("details")),
             ("EDGES", "ui:edges", st.get("edges"))]
    clean = not any(st.get(k) for k in ("map", "actions", "info", "details"))
    chips.append(("SHOW ALL" if clean else "CLEAN", "ui:clean", clean))
    for i, (lab, cmd, on) in enumerate(chips):
        r_, c_ = divmod(i, 2)
        cx, cy = rx + c_ * (half + 4), y + r_ * 31
        col = ((150, 120, 20) if cmd == "ui:edges" else (110, 80, 30)) if on else GREY
        buttons.append(Button((cx, cy, cx + half, cy + 27), lab, cmd, col, active=bool(on), scale=0.4))
    y += 3 * 31 + 4
    if is_sim:                                               # simulator camera: drone cam / 3rd person / both (U)
        lab = {"FPV": "CAM: DRONE", "CHASE": "CAM: 3RD PERSON", "SPLIT": "CAM: BOTH"}.get(config.SIM_VIEW, "CAM")
        buttons.append(Button((rx, y, rx + rw, y + 30), lab, "ui:view", (110, 80, 40) if config.SIM_VIEW != "FPV"
                              else GREY, active=config.SIM_VIEW != "FPV", scale=0.42))
        y += 34
    buttons.append(Button((rx, y, rx + half, y + 30), "PREFLIGHT", "ui:preflight", (40, 110, 40), scale=0.4,
                          enabled=not s.is_flying))
    buttons.append(Button((rx + half + 4, y, rx + rw, y + 30), "MORE", "ui:hubmore", (110, 80, 30) if st.get("more")
                          else GREY, active=bool(st.get("more")), scale=0.42))       # (Ground Control's extras)
    y += 34
    if is_sim:
        buttons.append(Button((rx, y, rx + half, y + 30), "BATT", "sim:battery", (40, 120, 150), scale=0.42,
                              enabled=not s.is_flying))
        buttons.append(Button((rx + half + 4, y, rx + rw, y + 30), "RESET", "sim:reset", (110, 60, 120), scale=0.42))
        y += 34
    if H - y > 70:
        brand.draw_logo(canvas, (FPV_W + RAIL // 2, H - 34), RAIL - 20)
    if info.get("show_help"):
        help_overlay(fpv, info.get("help_sections", []))
    return canvas, buttons
