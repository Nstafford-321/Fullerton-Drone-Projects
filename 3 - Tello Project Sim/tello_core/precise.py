"""PRECISE racing - stop, measure, line up, commit through the CENTRE with the Tello's own position hold.

Why (11-16 real session: 0 gates in 14 races): the racer steered by rc sticks in a vision loop. On the real Tello a
stick takes ~0.4-0.55 s to act, the station loop fell to 5-8 Hz, and every commit at 94 cm/s clipped a post or flew
over. The Tello EDU teams that fly hoops reliably (e.g. WPI RBE595: PnP, centre, then forward = depth + 40 cm) don't
steer by sticks: they hover, measure, and send SDK MOVES ('cw' / 'ccw' turn, 'go x y z speed') that the drone flies on
its own downward-camera position hold - accurate to a few cm whatever the stick lag or the laptop's speed.

The loop, per gate:
  LOOK     hover still (the video catches up), take the gate's position from several frames (median)
  LINE UP  far / off to the side / not at its height: turn to face a point 1.6 m in front of the gate, fly there,
           measure again
  COMMIT   only from close (<= ~2.1 m): turn to face the gate CENTRE, one straight move through it to 45 cm past it
  NEXT     look for the next gate (turning in steps when nothing is in view); a virtual course's map says where
A pass counts only when the drone answered 'ok' to the commit move. Lap after lap it flies faster.

Reviewed 11-17 (adversarial review: blind long commits, refused moves counted as passes, virtual laps one gate
short, turning to face a point it was on) - all fixed here.

Nicholas Stafford, developed with Claude Code.
"""
import math

import numpy as np

from . import config


def _ang(a):
    return (a + 180.0) % 360.0 - 180.0


class PreciseRace:
    def __init__(self, gb):
        self.gb = gb
        self.reset()

    def reset(self):
        self.plan = []                 # steps still to fly: ("face", xyz) / ("heading", deg) / ("goto", xyz, speed, tag)
        self.pending = None            # the move under way: {"t", "busy_seen", "tag", "ok0", "fail0"}
        self.t_settle = -1e9
        self.samples = []              # (gate centre world xyz, axis heading, dist, view) while hovering
        self.look_t0 = None
        self.search_turns = 0
        self.lineups = 0
        self.lap = 0
        self.lap_clean = True
        self.vi = 0                    # virtual course: index of the next gate
        self.flown = []                # (world xyz, t) gates flown - never measured again for a while
        self.seen = []                 # (world xyz, t) every gate seen lately - moves must not cross their frames
        self.last_status = ""
        self._last_key = None

    # ------------------------------------------------ helpers
    def _cam_h(self, ctx):
        st = ctx.state
        h = getattr(ctx, "cam_h", None)
        if h:
            return float(h)
        return float(st.tof if st.tof and 10 < st.tof < 400 else st.height or 100)

    def _counts(self):
        f = getattr(self.gb, "sdk_counts", None)
        return f() if f else None

    def speed_commit(self):
        sp = config.PRECISE_COMMIT_SPEEDS if self.gb.course.fixed else config.PRECISE_COMMIT_SPEEDS_REAL
        return sp[min(self.lap, len(sp) - 1)]

    def _k(self):
        """Gate size factor (1 = the 60 cm classroom gates, 2.5 = 1.5 m AI-GP gates): every distance scales with it
        (11-17: hard-coded 60 cm numbers - AI-GP gates 8-12 m apart were never measured, it spun in circles)."""
        return float(getattr(self.gb, "size_k", 1.0) or 1.0)

    def _cap(self):
        return min(500.0, config.PRECISE_MAX_MOVE_CM * self._k())

    def _clamp_z(self, z):
        return float(min(config.MAX_ALTITUDE_CM - 40, max(config.PRECISE_MIN_Z_CM, z)))

    def _issue(self, ctx, out, step):
        """Turn the next plan step into ONE SDK command (computed from where the drone is NOW). False = nothing to do."""
        o = ctx.odom
        kind = step[0]
        tag = None
        if kind in ("face", "heading"):
            if kind == "face":
                tx, ty = step[1][0], step[1][1]
                if math.hypot(tx - o.x, ty - o.y) < 30:           # on the point already: its bearing is noise
                    return False
                want = math.degrees(math.atan2(ty - o.y, tx - o.x))
            else:
                want = step[1]
            d = _ang(want - o.heading)
            if abs(d) < config.PRECISE_TURN_MIN_DEG:
                return False
            out.action = f"turn:{d:.0f}"
        else:
            tgt, spd, tag = np.asarray(step[1], float), step[2], step[3]
            h = math.radians(o.heading)
            dx, dy = tgt[0] - o.x, tgt[1] - o.y
            f = dx * math.cos(h) + dy * math.sin(h)
            r = -dx * math.sin(h) + dy * math.cos(h)
            up = self._clamp_z(float(tgt[2])) - self._cam_h(ctx)
            n = math.hypot(f, r)
            if n > self._cap():                                   # never one long blind move (a wrong gate = a wall)
                k = self._cap() / n
                f, r = f * k, r * k
                if tag == "passed":
                    tag = None                                    # (a shortened commit is not a pass: look again)
            if max(abs(f), abs(r), abs(up)) < 20:
                return False
            if not self.gb.course.fixed:
                hit = self._path_blocked(ctx, np.array([o.x, o.y]),
                                         np.array([o.x + f * math.cos(h) - r * math.sin(h),
                                                   o.y + f * math.sin(h) + r * math.cos(h)]), tgt)
                if hit is not None:
                    # the straight move would pass through ANOTHER gate's frame (zig-zag: the line-up crossed gate
                    # 2's plane 40 cm off its centre - into its post): don't fly it, choose again from here
                    self.plan = []
                    if self.gb.target_world is not None:
                        self.flown.append((np.array(self.gb.target_world, float),
                                           ctx.t - config.PRECISE_FLOWN_S + 8.0))     # skip that target 8 s
                    self.gb.log(f"[precise] that move would cross another gate's frame ({hit:.0f} cm from its "
                                f"centre) - choosing again")
                    return None                                   # (blocked: NOT 'nothing to fly' - never a pass)
            out.action = f"move:{f:.0f},{r:.0f},{up:.0f},{spd:.0f}"
        c = self._counts()
        self.pending = {"t": ctx.t, "busy_seen": False, "tag": tag,
                        "ok0": c[0] if c else None, "fail0": c[1] if c else None}
        return True

    def _path_blocked(self, ctx, a, b, tgt):
        """Distance (cm) from the move a->b to the nearest OTHER known gate's centre (seen in the last minute or already
        flown) when it is under PRECISE_CLEAR_CM - else None. The gate being flown (near the target) doesn't count."""
        aim = np.asarray(self.gb.target_world if self.gb.target_world is not None else tgt, float)
        others = [w for w, _ in self.seen] + [w for w, _ in self.flown if ctx.t - _ < config.PRECISE_FLOWN_S]
        d_ab = b - a
        L2 = float(d_ab @ d_ab)
        best = None
        for w in others:
            w = np.asarray(w, float)
            if np.linalg.norm(w[:2] - aim[:2]) < config.PRECISE_SAME_CM:
                continue                                         # (that's the gate we're flying through)
            if np.linalg.norm(w[:2] - a) < config.PRECISE_CLEAR_CM + 25:
                continue                                         # (the gate we just came out of - moving away from it)
            u = 0.0 if L2 < 1e-6 else float(np.clip((w[:2] - a) @ d_ab / L2, 0.0, 1.0))
            dist = float(np.linalg.norm(a + u * d_ab - w[:2]))
            if dist < config.PRECISE_CLEAR_CM and (best is None or dist < best):
                best = dist
        return best

    def _move_result(self):
        """Did the move just finished succeed? True / False / None (can't tell: no counters)."""
        c = self._counts()
        p = self.pending
        if c is None or p["ok0"] is None:
            return None
        if c[1] > p["fail0"]:
            return False
        if c[0] > p["ok0"]:
            return True
        return None                                           # nothing reported (yet)

    # ------------------------------------------------ main
    def update(self, ctx, out):
        gb = self.gb
        st = ctx.state
        out.rc = (0.0, 0.0, 0.0, 0.0)                       # hover between moves: the Tello holds its position
        busy = bool(getattr(st, "busy", ""))
        tilt = max(abs(float(st.roll or 0.0)), abs(float(st.pitch or 0.0)))
        if self.pending is not None and ctx.flying and tilt > config.PRECISE_CRASH_TILT_DEG:
            # hit something (a post / the bar): a Tello flying a 'go' tilts ~5-10 deg - not 35. Stop, hover, never
            # count it as a pass (11-16: 'gate 1 done' was logged after the drone had flipped)
            self.pending, self.plan = None, []
            gb.state = "IDLE"
            gb.log(f"[precise] HIT something (tilt {tilt:.0f} deg) - stopped, not counted")
            out.action, out.status = "precise:hit", "HIT SOMETHING - stopped"     # (a crashed DNF, not FINISHED)
            return out
        if self.pending is not None:                        # a move / turn under way: wait for it
            if busy:
                self.pending["busy_seen"] = True
                out.status = self.last_status
                return out
            ok = self._move_result()
            if not self.pending["busy_seen"] and ok is None and ctx.t - self.pending["t"] < config.PRECISE_CMD_WAIT_S:
                out.status = self.last_status
                return out                                  # (the command hasn't started yet)
            started = self.pending["busy_seen"] or ok is not None
            tag = self.pending["tag"]
            self.pending = None
            self.t_settle = ctx.t
            if ok is False or not started or (ok is None and tag == "passed" and getattr(ctx, "real", False)):
                # refused ('error' - e.g. no valid IMU over a plain floor), stopped, or never confirmed: NOT a pass
                if tag == "passed" and started and gb.target_world is not None:
                    self.flown.append((np.array(gb.target_world, float), ctx.t))   # (flown, unconfirmed: don't
                self.plan, self.samples, self.look_t0 = [], [], None              #  fly it again backwards)
                self.lap_clean = False
                self.refused = getattr(self, "refused", 0) + 1
                if self.refused >= config.PRECISE_MAX_REFUSED:
                    self.refused = 0
                    gb.state = "IDLE"
                    gb.log(f"[precise] {config.PRECISE_MAX_REFUSED} moves in a row not completed - hovering. The Tello "
                           f"refuses moves when it can't see the floor: light + a textured floor (tape / mat)")
                    return out
                gb.log("[precise] move not completed (refused / stopped) - looking again")
                gb.state = "SEARCH"
                return out
            self.refused = 0
            if tag:
                self._done(ctx, tag)
                if gb.state in ("DONE", "IDLE"):
                    return out
        if ctx.t - self.t_settle < config.PRECISE_SETTLE_S:  # let it stop swinging + the video catch up
            out.status = self.last_status or "PRECISE: settling"
            return out
        while self.plan:                                    # next step of the plan
            step = self.plan.pop(0)
            res = self._issue(ctx, out, step)
            if res is None:                                 # blocked (would cross another gate): look again
                self.plan, self.samples, self.look_t0 = [], [], None
                gb.state = "SEARCH"
                return out
            if res:
                self.last_status = self._step_text(step)
                out.status = self.last_status
                gb.state = "COMMIT" if (step[0] == "goto" and step[3] == "passed") else "APPROACH"
                return out
            if step[0] == "goto" and step[3] == "passed":   # commit too small to fly: we are through already
                self._done(ctx, "passed")
                if gb.state in ("DONE", "IDLE"):
                    return out
        if gb.course.fixed:
            return self._virtual(ctx, out)
        return self._real(ctx, out)

    def _done(self, ctx, tag):
        if tag == "passed":
            self._passed(ctx)

    def _step_text(self, step):
        g = self.gb.passes + 1
        if step[0] in ("face", "heading"):
            return f"GATE {g}: turning to line up"
        if step[3] == "passed":
            return f"GATE {g}: COMMIT through the centre @ {step[2]:.0f} cm/s"
        return f"GATE {g}: to the line-up point @ {step[2]:.0f} cm/s"

    # ------------------------------------------------ virtual course: the map is exact
    def _virtual(self, ctx, out):
        gb = self.gb
        c = gb.course
        if not c.gates:
            return out
        g = c.gates[c.order[self.vi % len(c.order)]]
        pos = np.asarray(g["pos"], float)
        a = math.radians(g["heading"])
        ax = np.array([math.cos(a), math.sin(a), 0.0])
        entry = pos - ax * config.PRECISE_ENTRY_CM
        exit_ = pos + ax * config.PRECISE_PAST_CM
        here = np.array([ctx.odom.x, ctx.odom.y])
        rel = pos[:2] - here
        along = float(rel @ ax[:2])
        lat = float(-rel[0] * ax[1] + rel[1] * ax[0])
        lined = (along > 40 and abs(lat) < config.PRECISE_LINED_CM
                 and abs(_ang(ctx.odom.heading - g["heading"])) < config.PRECISE_LINED_DEG)
        self.plan = []
        if not lined:
            self.plan += [("face", entry), ("goto", entry, config.PRECISE_APPROACH_SPEED, None),
                          ("heading", g["heading"])]
        self.plan += [("face", pos), ("goto", exit_, self.speed_commit(), "passed")]
        gb.state = "APPROACH"
        self.last_status = f"GATE {gb.passes + 1}: planned ({'straight through' if lined else 'line up first'})"
        out.status = self.last_status
        return out

    # ------------------------------------------------ real gates: look, measure, line up, commit
    def _real(self, ctx, out):
        gb = self.gb
        t = ctx.t
        self.flown = [(w, tt) for w, tt in self.flown if t - tt < config.PRECISE_FLOWN_S]
        self.seen = [(w, tt) for w, tt in self.seen if t - tt < config.PRECISE_OBSTACLE_S]   # (a gate stays put)
        poses = gb._poses(ctx) if ctx.gate_dets else []
        for _g, _p, _w in poses:                                     # remember every gate seen (frames to avoid)
            if _p.dist < config.PRECISE_SEE_CM:
                _w = np.asarray(_w, float)
                for i, (sw, _st) in enumerate(self.seen):
                    if np.linalg.norm(sw[:2] - _w[:2]) < 50:
                        self.seen[i] = (0.8 * sw + 0.2 * _w, t)
                        break
                else:
                    self.seen.append((_w, t))
        poses = [(g, p, w) for g, p, w in poses
                 if p.dist < config.PRECISE_FAR_CM * self._k() and not getattr(g, "truncated", False)
                 and not any(np.linalg.norm(np.asarray(w)[:2] - fw[:2]) < config.PRECISE_FLOWN_CM for fw, _ in self.flown)
                 and (not getattr(ctx, "real", False) or _is_gate_colour(ctx.frame, g))]
        if self.look_t0 is None:
            self.look_t0, self.samples = t, []
        if poses:
            g, p, w = min(poses, key=lambda c: c[1].dist)           # the nearest gate not flown yet
            if g is self._last_key:                                   # the same camera frame again: not a new sample
                poses = []                                            # (same Detection object until a new frame)
            self._last_key = g
        if poses:
            same = max(config.PRECISE_SAME_CM, 0.25 * p.dist)        # (position noise grows with the distance)
            if self.samples and np.linalg.norm(np.median([s[0] for s in self.samples], axis=0) - w) > same:
                self.samples = []                                     # a different gate: start again
                self.lineups = 0
            ah = math.degrees(math.atan2(*_world_axis(ctx, p)[::-1]))
            self.samples.append((np.array(w, float), ah, p.dist, p.view_deg))
        gb.state = "SEARCH" if not self.samples else "APPROACH"
        if len(self.samples) >= config.PRECISE_SAMPLES:
            self._plan_real(ctx)
            self.look_t0, self.samples = None, []
            out.status = self.last_status
            return out
        if t - self.look_t0 > config.PRECISE_LOOK_S:                 # nothing (steady) in view: turn and look again
            self.look_t0, self.samples, self.lineups = None, [], 0
            self.search_turns += 1
            if self.search_turns * config.PRECISE_SEARCH_STEP_DEG > config.PRECISE_SEARCH_MAX_DEG:
                self.search_turns = 0
                gb.state = "IDLE"
                gb.log("[precise] no gate found all the way round (twice) - hovering; RACE GO to look again")
                out.status = "NO GATE FOUND - hovering"
                return out
            self.plan = [("heading", ctx.odom.heading + config.PRECISE_SEARCH_STEP_DEG * gb.search_dir)]
            self.last_status = f"GATE {gb.passes + 1}: looking for it"
            out.status = self.last_status
            return out
        out.status = (f"GATE {gb.passes + 1}: measuring ({len(self.samples)}/{config.PRECISE_SAMPLES})"
                      if self.samples else f"GATE {gb.passes + 1}: looking")
        return out

    def _plan_real(self, ctx):
        gb = self.gb
        W = np.array([s[0] for s in self.samples])
        centre = np.median(W, axis=0)
        centre[2] = self._clamp_z(centre[2])
        axes = np.array([s[1] for s in self.samples])
        a_ref = axes[0]
        ad = np.array([_ang(x - a_ref) for x in axes])
        axis_ok = float(np.std(ad)) < config.PRECISE_AXIS_STD_DEG
        axis_h = a_ref + float(np.median(ad))
        here = np.array([ctx.odom.x, ctx.odom.y, self._cam_h(ctx)])
        to_c = centre[:2] - here[:2]
        dist = float(np.linalg.norm(to_c))
        line_h = math.degrees(math.atan2(to_c[1], to_c[0]))        # the drone -> centre line
        view = abs(_ang(axis_h - line_h))
        # fly along the gate's own axis only when PnP agrees with itself and we're clearly off to the side;
        # otherwise straight at the centre (PnP's facing flips sign on a square seen nearly head-on)
        use_axis = axis_ok and config.PRECISE_AXIS_MIN_DEG < view < 70
        h = axis_h if use_axis else line_h
        ax = np.array([math.cos(math.radians(h)), math.sin(math.radians(h)), 0.0])
        # REAL gates: line up 1.6 m out - inside ~1.1 m a 60 cm floor gate's bottom leaves the picture and the last
        # metre was flown blind (11-16 forensics); the line-up move also brings the camera to the centre's height
        k = self._k()
        past_d = config.PRECISE_PAST_REAL_CM * k
        # the line-up point must lie INSIDE commit range (11-17 live sim, 1.5 m AI-GP gates: line-up 400 cm out, but a
        # commit could only start from 378 cm - it lined up, never committed, gave up and searched in circles)
        entry_d = min(config.PRECISE_ENTRY_REAL_CM * k, self._cap() - past_d - 40)
        entry = centre - ax * entry_d
        entry[2] = centre[2]
        exit_ = centre + ax * past_d
        # commit only when the whole commit (to PAST beyond the gate) fits in ONE move under the cap - a capped commit
        # dropped its pass and the gate was flown again backwards (2nd review)
        near = dist <= min(entry_d + config.PRECISE_NEAR_SLACK_CM * k, self._cap() - past_d - 10)
        far = dist > entry_d + 2 * config.PRECISE_NEAR_SLACK_CM * k
        low = abs(centre[2] - here[2]) > config.PRECISE_HEIGHT_TOL_CM      # not at the centre's height yet
        gb.target_world = centre.copy()
        gb.target_id = None
        self.search_turns = 0
        if near and not use_axis and not low:
            self.plan = [("face", centre), ("goto", exit_, self.speed_commit(), "passed")]
            self.last_status = f"GATE {gb.passes + 1}: COMMIT through the centre"
            gb.log(f"[precise] COMMIT gate {gb.passes + 1}: {dist:.0f} cm, centre {centre[2]:.0f} cm high, "
                   f"through to {config.PRECISE_PAST_REAL_CM:.0f} cm past it @ {self.speed_commit():.0f} cm/s")
        elif far or self.lineups < config.PRECISE_MAX_LINEUPS:
            if not far:
                self.lineups += 1                                   # (far away: just closing in - not a line-up try)
            # get close + square on + at its height, measure again
            self.plan = [("face", entry), ("goto", entry, config.PRECISE_APPROACH_SPEED, None), ("face", centre)]
            self.last_status = f"GATE {gb.passes + 1}: {dist / 100:.1f} m - lining up"
            gb.log(f"[precise] gate {gb.passes + 1} at {dist:.0f} cm, centre {centre[2]:.0f} cm high"
                   f"{' (square on along its axis)' if use_axis else ''} - lining up ({self.lineups})")
        elif near:
            self.plan = [("face", centre), ("goto", exit_, self.speed_commit(), "passed")]
            self.last_status = f"GATE {gb.passes + 1}: COMMIT through the centre"
            gb.log(f"[precise] COMMIT gate {gb.passes + 1} (after {self.lineups} line-ups): {dist:.0f} cm")
        else:                                                       # still far after the line-ups: not trustworthy
            self.lineups = 0
            self.flown.append((centre.copy(), ctx.t - config.PRECISE_FLOWN_S + 10.0))   # skip it for 10 s
            self.last_status = f"GATE {gb.passes + 1}: gave up on that one - looking on"
            gb.log(f"[precise] gate at {dist:.0f} cm still far after line-ups - not committing blind, looking on")

    # ------------------------------------------------ bookkeeping
    def _passed(self, ctx):
        gb = self.gb
        t = ctx.t
        gb.passes += 1
        lap = False
        if gb.course.fixed:
            n = len(gb.course.order)
            gi = self.vi % n                                         # the gate just flown
            g = gb.course.gates[gb.course.order[gi]]
            w = np.asarray(g["pos"], float)
            self.vi += 1
            lap = gi == 0 and self.vi > 1                            # back THROUGH gate 1 = a lap (as the AR course)
        else:
            w = gb.target_world if gb.target_world is not None else np.array([ctx.odom.x, ctx.odom.y, 0.0])
        self.flown.append((np.array(w, float), t))
        self.seen.append((np.array(w, float), t))                    # a flown gate is still an obstacle later
        gb.passed_world.append((np.array(w, float), t))
        gb.last_passed_w = np.array(w, float)
        split = t - gb.split_t if gb.split_t is not None else None
        gb.split_t = t
        gb.log(f"[gates] gate {gb.passes} done (precise)" + (f" split {split:.2f}s" if split else ""))
        self.lineups = 0
        if lap:
            lt = t - gb.lap_t0 if gb.lap_t0 is not None else None
            gb.lap += 1
            if lt is not None:
                gb.lap_times.append(lt)
            if self.lap_clean:
                self.lap += 1                                        # learned: faster next lap
            self.lap_clean = True
            gb.log(f"[gates] LAP {gb.lap}" + (f" {lt:.2f}s" if lt else "") +
                   f" - next lap commits at {self.speed_commit():.0f} cm/s")
        if gb.lap_t0 is None or lap:
            gb.lap_t0 = t
        done = (gb.max_gates and gb.passes >= gb.max_gates) or (gb.laps and gb.lap >= gb.laps)
        if done:
            gb.state = "DONE"
            gb.log(f"[gates] race finished: {gb.passes} gates")
        else:
            gb.state = "SEARCH"
            gb.target_world = None


def _is_gate_colour(frame, det):
    """REAL gates are coloured pool noodles: the band just outside the opening is strongly saturated. 11-16 real
    frames: every true gate scored 139-181 (75th percentile saturation), every false target - projector screen, door
    window, cabinet glass, printer box, posters - 33-117. (No frame / no corners: let it through.)"""
    if not config.PRECISE_COLOUR_CHECK or frame is None or getattr(det, "keypoints", None) is None:
        return True
    import cv2
    q = np.asarray(det.keypoints, np.float32).reshape(-1, 2)[:4]
    c = q.mean(axis=0)
    outer = (c + (q - c) * 1.25).astype(np.int32)
    x1, y1 = np.maximum(outer.min(axis=0) - 1, 0)
    x2, y2 = outer.max(axis=0) + 2
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return True
    m = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(m, [outer - (x1, y1)], 255)
    cv2.fillPoly(m, [q.astype(np.int32) - (x1, y1)], 0)
    s = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1][m > 0]
    return s.size < 20 or float(np.percentile(s, 75)) >= config.PRECISE_MIN_FRAME_SAT


def _world_axis(ctx, p):
    """The gate's fly-through axis (from PnP, camera level frame x right / z forward) in the world (x, y)."""
    h = math.radians(ctx.odom.heading)
    f, r = float(p.axis[2]), float(p.axis[0])
    return (f * math.cos(h) - r * math.sin(h), f * math.sin(h) + r * math.cos(h))
