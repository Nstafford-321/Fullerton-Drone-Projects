"""SIMULATOR COURSE LIBRARY - the physical gates of the simulator. Three courses (user 10-27: the real Tello is what
matters, keep the AI Grand Prix ones):

  AI GRAND PRIX (Elodin practice sim, github.com/elodin-sys/ai-grand-prix): STANDING gates, 1.5 m opening in a
  2.7 m frame - the CHICANE (5 gates in an S) and PROCEDURAL courses (a new unknown layout every build). They
  declare the 'aigp' gate PROFILE (profile_for) so the vision sizes its gates to match.
  OVAL - your real 55 cm gates, in the same coordinates as the virtual 'oval' (tello_core.arcourse) you fly on the
  real Tello, so what is rehearsed here is what the drone then flies.

The racer never gets the positions: it finds every gate with its camera.

Switch with the station's SIM COURSE buttons (landed: the drone goes back on the start pad, battery kept) or start
with --sim-course <name>.
"""

import contextlib
import math

import numpy as np

from . import config

GATE_BAR = 10.0
AIGP_OPENING, AIGP_BAR, AIGP_DEPTH = 150.0, 60.0, 26.0     # AI-GP gate: 1.5 m opening, 2.7 m outer frame, 26 cm deep


def profile_bar():
    """Frame bar thickness that makes the simulated gate match the gate PROFILE the vision assumes (opening + outer
    size: 'small' = 60 / 80 cm -> 10 cm bars). A mismatch (15 cm bars = 90 cm outer) made every 8-corner pose ~20 %
    short and the racer clipped frames on the grand prix."""
    if config.GATE_OUTER_CM:
        return max(4.0, (config.GATE_OUTER_CM - config.GATE_OPENING_CM) / 2)
    return 0.25 * config.GATE_OPENING_CM


def _gate(name, x, y, zc, axis, opening=None, color=None, hanging=False, bar=GATE_BAR):
    """A simulator gate whose OPENING CENTRE is at height zc, flown along `axis` (deg)."""
    from .sim import SimObject
    op = opening or config.GATE_OPENING_CM
    g = SimObject(name, "gate", (float(x), float(y), float(zc - bar - op / 2)), (bar, op + 2 * bar, op + 2 * bar),
                  color or config.AR_GATE_COLOR, kind="gate", yaw=float(axis), opening=op, bar=bar)
    g.hanging = hanging
    return g


def _from_layout(layout, rng):
    """A virtual-course layout as real gates (same coordinates as the AR course built at the take-off spot)."""
    from .arcourse import LAYOUTS, _random_course, is_open
    spec = LAYOUTS[layout] if LAYOUTS[layout] is not None else _random_course(10, rng)
    gates = [_gate(f"gate{i + 1}", f, r, z, ax, hanging=True, bar=profile_bar())
             for i, (f, r, z, ax) in enumerate(spec)]
    fmt = (0, len(gates)) if is_open(layout) else (config.GATE_LAPS, None)
    return gates, fmt, None


def _racing_line_axes(pts):
    """Each gate faces the racing line through it: halfway between the leg in and the leg out (the drone starts at
    the origin), the last gate along its leg in. Aimed straight at the NEXT gate, a chicane gate would be met up to
    82 deg off its axis (nearly edge-on); halfway, every opening is met and left within half the turn (41 deg)."""
    xy = [np.zeros(2)] + [np.array(p[:2], float) for p in pts]
    legs = [(b - a) / np.linalg.norm(b - a) for a, b in zip(xy, xy[1:])]
    axes = []
    for i in range(len(pts)):
        d = legs[i] + (legs[i + 1] if i + 1 < len(legs) else legs[i])
        axes.append(math.degrees(math.atan2(d[1], d[0])))
    return axes


def _aigp_gates(pts):
    """STANDING AI-GP gates (legs to the floor) at pts [(x, y, opening centre z)] in race order, solid orange."""
    gates = [_gate(f"gate{i + 1}", x, y, z, ax, opening=AIGP_OPENING, color=config.AR_GATE_COLOR, bar=AIGP_BAR)
             for i, ((x, y, z), ax) in enumerate(zip(pts, _racing_line_axes(pts)))]
    for g in gates:                              # spec frame: 2700 x 2700 x 260 mm - 60 cm bars, 26 cm deep
        g.depth = AIGP_DEPTH
        g.size = (AIGP_DEPTH,) + tuple(g.size[1:])
    return gates


AIGP_CHICANE = [(800, 0, 170), (1600, 350, 150), (2400, -350, 200), (3200, 350, 160), (4000, 0, 185)]


def _aigp_procedural(rng):
    """Seeded unknown AI-GP course (the Elodin sim's procedural courses): 6-8 gates, 8-12 m legs, each turning up to
    +-45 deg, opening centres 1.5-2.2 m. Every gate >= 6 m from the others and from the start, and >= 3 m off every
    other leg (a 2.7 m frame next to the racing line gets clipped, or flown through out of order)."""
    def seg_d(p, u, v):
        uv = v - u
        k = float(np.clip((p - u) @ uv / max(uv @ uv, 1e-9), 0, 1))
        return float(np.linalg.norm(p - (u + k * uv)))
    for _ in range(500):
        n = int(rng.integers(6, 9))
        head, p = float(rng.uniform(-15, 15)), np.zeros(2)
        xy = []
        for i in range(n):
            head += float(rng.uniform(-45, 45)) if i else 0.0
            p = p + rng.uniform(800, 1200) * np.array([math.cos(math.radians(head)), math.sin(math.radians(head))])
            xy.append(p)
        route = [np.zeros(2)] + xy
        spread = all(np.linalg.norm(route[i] - route[j]) >= 600 for i in range(len(route)) for j in range(i))
        clear = all(seg_d(q, route[k], route[k + 1]) >= 300
                    for k in range(n) for j, q in enumerate(xy) if j not in (k - 1, k))
        if spread and clear:
            break
    return _aigp_gates([(q[0], q[1], float(rng.uniform(150, 220))) for q in xy]), (0, n), None


LIBRARY = {
    # name: (builder(rng) -> (objects, (laps, max_gates), brief), one-line description)
    "aigp chicane": (lambda r: (_aigp_gates(AIGP_CHICANE), (0, 5), None),
                     "AI-GP chicane: 5 standing 1.5 m gates in an S, 8 m on, 3.5 m either side"),
    "aigp procedural": (_aigp_procedural, "unknown AI-GP course: 6-8 standing gates, 8-12 m legs (new every build)"),
    "oval": (lambda r: _from_layout("oval", r), "4-gate oval with YOUR 55 cm gates (same as the virtual 'oval')"),
}
# The three simulator courses (user 10-27: "keep the AI Grand Prix options", the real Tello is what matters):
#   aigp chicane     5 standing 1.5 m AI-GP gates in an S
#   aigp procedural  a NEW unknown AI-GP course every time - nothing to memorise, the real test of autonomy
#   oval             YOUR gates (55 cm noodle gates) - what the real Tello races; also its virtual course
NAMES = list(LIBRARY)

# gate PROFILE (tello_core.detection.GATE_PROFILES) the vision must use on a course - everything else 'small'
PROFILE = {"aigp chicane": "aigp", "aigp procedural": "aigp"}
PROFILE_KEYS = ("GATE_PROFILE", "GATE_SHAPE", "GATE_OPENING_CM", "GATE_OPENING_H_CM", "GATE_OUTER_CM",
                "GATE_OUTER_H_CM")                       # what detection.apply_gate_profile sets (+ OBJECT_SIZES_CM)


def profile_for(name):
    """'aigp' (150 / 270 cm), 'iconip' (rings) or 'small' (60 / 80 cm): the gates this course is built from."""
    return PROFILE.get(name, "small")


@contextlib.contextmanager
def using_profile(profile):
    """The global gate sizes set to `profile` for the duration, then put back exactly as they were (custom sizes
    too, not just the profile name)."""
    from .detection import apply_gate_profile
    saved = {k: getattr(config, k) for k in PROFILE_KEYS}
    saved_obj = config.OBJECT_SIZES_CM.get("gate")
    try:
        apply_gate_profile(profile)
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        if saved_obj is not None:
            config.OBJECT_SIZES_CM["gate"] = saved_obj


_FENCE0 = config.GATE_GEOFENCE_CM


def fit_fence(world):
    """SIMULATOR station: the race geofence = the configured one, or the course's furthest gate + 5 m if that's
    further (AI-GP courses run 40-80 m). Returns the fence (cm). Never called for a real drone."""
    far = max((float(np.hypot(o.pos[0], o.pos[1])) for o in world.objects if o.kind == "gate"), default=0.0)
    config.GATE_GEOFENCE_CM = max(_FENCE0, far + 500.0)
    return config.GATE_GEOFENCE_CM


def build(name, rng):
    """(objects, race_format, brief) for a library course. Built under the course's OWN gate profile: the layouts
    size their frames from the current profile, so otherwise an oval loaded right after an AI-GP course would keep
    150 / 270 cm frames while the vision goes back to 60 / 80 cm."""
    builder, _ = LIBRARY[name]
    with using_profile(profile_for(name)):
        return builder(rng)


def install(world, name, seed=0, log=print):
    """Swap the simulator's physical course (drone landed): new gates, the drone back on the start pad."""
    from . import sim
    rng = np.random.default_rng(seed)
    objs, fmt, brief = build(name, rng)
    keep = [o for o in world.objects if o.kind != "gate" and o.cls not in ("wall", "gate")] \
        if getattr(world, "keep_props", False) else []
    world.objects = list(objs) + keep
    world.race_format = fmt
    world.race_brief = brief
    world.course_name = name
    world.gate_profile = profile_for(name)          # the caller switches the vision to it (apply_gate_profile)
    world.no_billboards = False
    world.decals, world.floor_decals, world.brand_boxes = [], [], []
    world.__dict__.pop("_branded", None)
    for o in world.objects:
        o.__dict__.pop("_cache", None)
    world._gate_side.clear()
    world.gate_passes.clear()
    if not world.pads:
        world.pads = [(1, 0.0, 0.0)]
    world.reset_drone()
    if config.SIM_BRANDING:
        sim.add_branding(world)
    log(f"SIM COURSE: {name} - {LIBRARY[name][1]} ({len(objs)} gates, "
        + (f"{fmt[0]} laps" if fmt[0] else "point to point") + ")")
    return world
