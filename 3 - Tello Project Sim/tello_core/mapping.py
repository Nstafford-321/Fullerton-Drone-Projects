"""Camera-only "pseudo-LiDAR" mapping: a 2D occupancy grid of the room, built live from the depth image.

Idea from Rostum, Salih & Vasarhelyi, "Efficient real-time drone mapping with visual SLAM and Python" (Pollack
Periodica 2025, DJI Tello, monocular camera, virtual laser rays into a 2D occupancy grid; SSIM 0.92 vs the floor
plan). Their monocular SLAM had no metric scale; here the depth is already in centimetres (floor-calibrated network
on the real drone, ground truth in the simulator), so the map comes out to scale directly.

  * scan_from_depth : the depth image -> a horizontal "laser scan" over the camera's 70 deg view (per image column:
                      the nearest obstacle at the drone's height, or 'nothing within range')
  * OccupancyGrid   : log-odds grid (10 cm cells): free space carved along every ray, a hit at its end
  * plan()          : A* on the grid (obstacles inflated by the drone's size) - used by RETURN HOME to fly round
                      walls / furniture instead of straight into them

Map quality (flags below, config.<NAME> overrides; measured with run_simulations.py -s map, sim truth):
  * MAP_POINT_HITS (off, see DEFAULTS) : every obstacle PIXEL at the drone's height band becomes evidence in its cell (the visible
                     faces of a box seen at an angle, not just the nearest point per ray) - the "pseudo-LiDAR"
                     point cloud. A cell needs MAP_HIT_MIN_PTS points in one scan to count (lone stray pixels don't)
  * MAP_L_HIT      : log-odds a cell gains per scan that hits it. Below the 0.6 'occupied' line on its own, so a
                     cell becomes an obstacle when TWO scans agree (a one-frame glitch / pose jump doesn't stick)
"""

import heapq
import math

import cv2
import numpy as np

from . import config
from .depth import rays

DEFAULTS = {
    "MAP_POINT_HITS": False,         # obstacle pixels -> cell evidence (False: one hit per ray, the old map).
                                     # OFF: offline (8 sim flights) no gain - recall / precision 0.539 / 0.678 ->
                                     # 0.538 / 0.683 on odometry poses, 0.942 / 1.00 either way on TRUE poses (the
                                     # map's error is odometry drift) - and in one drifting closed-loop flight RTH
                                     # then planned into a box (308 contacts vs 0)
    "MAP_HIT_MIN_PTS": 2,            # points needed in a cell (one scan) to count as a hit
    "MAP_L_HIT": 0.45,               # log-odds per scan that hits a cell (old map: 0.9 = one scan is enough)
    "MAP_POINT_STEP": 2,             # subsample the depth image by this for the point hits
}


def _cfg(name):
    return getattr(config, name, DEFAULTS[name])


def scan_from_depth(depth, cam_h, pitch, n=48, max_range=None):
    """(bearings deg (+ right), ranges cm, hit bool, points) - one ray per image column band; points = the obstacle
    pixels at the drone's height (forward cm, right cm) within range, or None (MAP_POINT_HITS off)."""
    max_range = max_range or config.MAP_MAX_RANGE_CM
    rx, ry = rays(depth.shape, pitch)
    valid = depth > 0
    up = cam_h + depth * ry
    obst = valid & (up > config.OBST_FLOOR_CM) & (np.abs(up - cam_h) < config.OBST_BAND_CM)
    H, W = depth.shape
    edges = np.linspace(0, W, n + 1).astype(int)
    bear, rng, hit = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        col = slice(a, b)
        f = depth[:, col][obst[:, col]]
        r = (depth[:, col] * rx[:, col])[obst[:, col]]
        ang = math.degrees(math.atan(float(rx[H // 2, (a + b) // 2])))
        if f.size >= 3:
            dist = np.hypot(f, r)
            d = float(np.percentile(dist, 5))
            if d < max_range:
                bear.append(ang), rng.append(d), hit.append(True)
                continue
        # nothing at the drone's height in this direction: free up to where the floor is still seen clearly
        fl = depth[:, col][valid[:, col] & (up[:, col] <= config.OBST_FLOOR_CM)]
        free = min(max_range, float(np.percentile(fl, 90))) if fl.size else max_range * 0.5
        bear.append(ang), rng.append(free), hit.append(False)
    pts = None
    if _cfg("MAP_POINT_HITS"):
        s = max(1, int(_cfg("MAP_POINT_STEP")))
        m = obst[::s, ::s]
        f = depth[::s, ::s][m]
        r = (depth[::s, ::s] * rx[::s, ::s])[m]
        near = np.hypot(f, r) < max_range
        pts = (f[near].astype(np.float32), r[near].astype(np.float32))
    return np.array(bear), np.array(rng), np.array(hit), pts


class OccupancyGrid:
    """Log-odds occupancy grid centred on the take-off point (odometry frame: x forward at take-off, y right)."""

    L_FREE, L_OCC, L_MIN, L_MAX = -0.4, 0.9, -2.0, 3.5

    def __init__(self, size_cm=None, res_cm=None):
        self.res = res_cm or config.MAP_RES_CM
        self.size = size_cm or config.MAP_SIZE_CM
        self.n = int(self.size / self.res)
        self.origin = -self.size / 2.0                      # world coord of cell 0 (both axes)
        self.log = np.zeros((self.n, self.n), np.float32)   # [ix (x), iy (y)]
        self.scans = 0

    def cell(self, x, y):
        return int((x - self.origin) / self.res), int((y - self.origin) / self.res)

    def world(self, ix, iy):
        return self.origin + (ix + 0.5) * self.res, self.origin + (iy + 0.5) * self.res

    def update_scan(self, x, y, heading, bearings, ranges, hits, pts=None):
        """Carve free cells along each ray, add an obstacle at the end of the rays that hit something - and, with
        `pts` (forward, right obstacle points from scan_from_depth), in every cell enough of them fall into."""
        free = np.zeros_like(self.log, np.uint8)
        occ = np.zeros_like(self.log, np.uint8)
        c0 = self.cell(x, y)
        for b, r, h in zip(bearings, ranges, hits):
            a = math.radians(heading + b)
            ex, ey = x + r * math.cos(a), y + r * math.sin(a)
            c1 = self.cell(ex, ey)
            cv2.line(free, (c0[1], c0[0]), (c1[1], c1[0]), 1, 1)          # (col = iy, row = ix)
            if h and 0 <= c1[0] < self.n and 0 <= c1[1] < self.n:
                occ[c1[0], c1[1]] = 1
        l_hit = self.L_OCC
        if pts is not None and len(pts[0]):
            f, r = pts
            h = math.radians(heading)
            ix = ((x + f * math.cos(h) - r * math.sin(h) - self.origin) / self.res).astype(np.int64)
            iy = ((y + f * math.sin(h) + r * math.cos(h) - self.origin) / self.res).astype(np.int64)
            ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
            cnt = np.bincount(ix[ok] * self.n + iy[ok], minlength=self.n * self.n).reshape(self.n, self.n)
            occ[cnt >= int(_cfg("MAP_HIT_MIN_PTS"))] = 1
            l_hit = float(_cfg("MAP_L_HIT"))
        free[occ > 0] = 0
        self.log[free > 0] += self.L_FREE
        self.log[occ > 0] += l_hit
        np.clip(self.log, self.L_MIN, self.L_MAX, out=self.log)
        self.scans += 1

    def match(self, x, y, heading, bearings, ranges, hits, pts=None):
        """Scan-to-map matching (correlative, like a LiDAR SLAM front end): try small position offsets and keep the
        one where this scan's obstacle hits land best on obstacles already in the map. Returns (dx, dy) cm, or
        None if the map / scan can't tell (too few hits, flat score). `pts` (the scan's obstacle points) is not
        used: a dense point matcher was tried and drifted MORE than no matching (offline, 8 sim flights)."""
        occ = self.occupied()
        if occ.sum() < config.MAP_MATCH_MIN_CELLS or hits.sum() < 6:
            return None
        like = cv2.GaussianBlur(occ.astype(np.float32), (0, 0), 1.2)       # soft "how wall-like is this cell"
        a = np.radians(heading + bearings[hits])
        hx, hy = ranges[hits] * np.cos(a), ranges[hits] * np.sin(a)
        best, base = None, None
        R, step = config.MAP_MATCH_RANGE_CM, config.MAP_MATCH_STEP_CM
        for dx in np.arange(-R, R + 1, step):
            for dy in np.arange(-R, R + 1, step):
                ix = ((x + dx + hx - self.origin) / self.res).astype(int)
                iy = ((y + dy + hy - self.origin) / self.res).astype(int)
                ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
                s = float(like[ix[ok], iy[ok]].sum())
                if dx == 0 and dy == 0:
                    base = s
                if best is None or s > best[0]:
                    best = (s, float(dx), float(dy))
        if best is None or base is None or best[0] < 1.0 or best[0] < 1.15 * base + 0.3:
            return None                                     # no clear improvement: don't move the estimate
        return best[1], best[2]

    def occupied(self):
        return self.log > 0.6

    def known(self):
        return np.abs(self.log) > 0.2

    def shade(self, x0, x1, y0, y1):
        """Occupancy as soft numbers over the world box x0..x1, y0..y1 (cm), for drawing: (occ 0..1, free 0..1,
        (i0, j0) = the first cell) - float32 arrays, rows = x cells (ascending), cols = y cells; None if the box
        misses the grid."""
        i0, j0 = self.cell(x0, y0)
        i1, j1 = self.cell(x1, y1)
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1 + 1, self.n), min(j1 + 1, self.n)
        if i1 <= i0 or j1 <= j0:
            return None
        lg = self.log[i0:i1, j0:j1]
        occ = np.clip((lg - 0.2) / 1.6, 0.0, 1.0)            # 0.2 (one weak hit) .. 1.8 (seen many times)
        free = np.clip(-lg / 1.2, 0.0, 1.0)
        return occ, free, (i0, j0)

    def image(self):
        """Colour picture (rows = x cells, cols = y cells): free = dark blue, occupied = white, unknown = black."""
        img = np.zeros((self.n, self.n, 3), np.uint8)
        img[self.log < -0.3] = (120, 82, 30)                  # explored free space: steel blue (visible on navy)
        img[self.occupied()] = (255, 255, 255)
        return img

    def plan(self, start, goal, inflate_cm=None):
        """A* from start to goal (world cm) around inflated obstacles. Unknown cells are allowed (cost a bit more).
        Returns a list of world waypoints (simplified) or None if no path."""
        inflate_cm = inflate_cm or config.MAP_INFLATE_CM
        occ = self.occupied().astype(np.uint8)
        k = max(1, int(round(inflate_cm / self.res)))
        blocked = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
        unknown = ~self.known()
        s, g = self.cell(*start), self.cell(*goal)
        if not (0 <= s[0] < self.n and 0 <= s[1] < self.n and 0 <= g[0] < self.n and 0 <= g[1] < self.n):
            return None
        blocked[s] = False
        blocked[g] = False
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        openq = [(0.0, s)]
        gcost = {s: 0.0}
        came = {}
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                break
            for dx, dy, c in moves:
                nx, ny = cur[0] + dx, cur[1] + dy
                if not (0 <= nx < self.n and 0 <= ny < self.n) or blocked[nx, ny]:
                    continue
                ng = gcost[cur] + c * (1.3 if unknown[nx, ny] else 1.0)
                if ng < gcost.get((nx, ny), 1e18):
                    gcost[(nx, ny)] = ng
                    came[(nx, ny)] = cur
                    heapq.heappush(openq, (ng + math.hypot(nx - g[0], ny - g[1]), (nx, ny)))
        if g not in came and g != s:
            return None
        path = [g]
        while path[-1] != s:
            path.append(came[path[-1]])
        path.reverse()
        # keep only the corners: drop cells that lie on a straight, obstacle-free line
        pts = [path[0]]
        for i in range(1, len(path) - 1):
            a, c = pts[-1], path[i + 1]
            n = max(abs(c[0] - a[0]), abs(c[1] - a[1]))
            line_ok = all(not blocked[int(round(a[0] + (c[0] - a[0]) * t / n)), int(round(a[1] + (c[1] - a[1]) * t / n))]
                          for t in range(n + 1))
            if not line_ok:
                pts.append(path[i])
        pts.append(path[-1])
        return [self.world(*p) for p in pts[1:]]

    def obstacle_on_line(self, start, goal):
        """Is the straight line start -> goal blocked by a (inflated) mapped obstacle?"""
        occ = self.occupied().astype(np.uint8)
        k = max(1, int(round(config.MAP_INFLATE_CM / self.res)))
        blocked = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
        a, c = self.cell(*start), self.cell(*goal)
        n = max(abs(c[0] - a[0]), abs(c[1] - a[1]), 1)
        for t in range(n + 1):
            i, j = int(round(a[0] + (c[0] - a[0]) * t / n)), int(round(a[1] + (c[1] - a[1]) * t / n))
            if 0 <= i < self.n and 0 <= j < self.n and blocked[i, j] and (i, j) != a:
                return True
        return False


# ---------------------------------------------------------------- 3D point cloud (TRAINING_PLAN phase 4)
def cloud_from_depth(depth, cam_h, pitch, step=None, max_range=None, frame=None):
    """A sample of the depth image as 3D points in the drone's level frame: (forward, right, up above the floor) cm,
    + their camera COLOUR (N, 3) BGR uint8 when the camera frame is given (else None)."""
    s = max(1, int(step or config.CLOUD_STEP))
    max_range = max_range or config.CLOUD_MAX_RANGE_CM
    rx, ry = rays(depth.shape, pitch)
    d = depth[::s, ::s]
    m = (d > 0) & (d < max_range)
    f = d[m]
    r = (d * rx[::s, ::s])[m]
    up = cam_h + (d * ry[::s, ::s])[m]
    keep = (up > config.CLOUD_MIN_UP_CM) & (up < config.CLOUD_MAX_H_CM)     # (the floor: most points, no news)
    bgr = None
    if frame is not None:
        small = cv2.resize(frame, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_AREA)
        bgr = small[::s, ::s][m][keep]
    return f[keep].astype(np.float32), r[keep].astype(np.float32), up[keep].astype(np.float32), bgr


class PointCloud:
    """The room in 3D, built as it flies: depth points placed with the odometry pose into CLOUD_VOXEL_CM voxels with
    a hit count (a voxel shows once CLOUD_MIN_HITS frames agreed - one noisy frame doesn't paint the air).
    Same frame as the odometry / occupancy map (take-off point, take-off heading = +x, right = +y, up = +z)."""

    def __init__(self, voxel_cm=None):
        self.vox = float(voxel_cm or config.CLOUD_VOXEL_CM)
        self.hits = {}
        self.col = {}                        # voxel -> (b, g, r) camera colour, a running average
        self.frames = 0

    def add(self, x, y, heading, f, r, up, bgr=None):
        if f is None or not len(f):
            return
        h = math.radians(heading)
        wx = x + f * math.cos(h) - r * math.sin(h)
        wy = y + f * math.sin(h) + r * math.cos(h)
        self.add_points(np.stack([wx, wy, up], axis=1), bgr)

    def add_points(self, xyz, bgr=None):
        """Map-frame points (N, 3) cm (+ BGR colours) into the voxels - for full 6-DoF poses (tools/build_3d_model.py)."""
        if xyz is None or not len(xyz):
            return
        keys = np.floor(np.asarray(xyz, np.float64) / self.vox).astype(np.int32)
        uk, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        hits, col = self.hits, self.col
        if bgr is not None and len(bgr) == len(keys):
            sums = np.zeros((len(uk), 3), np.float64)
            np.add.at(sums, inv, bgr.astype(np.float64))
            means = sums / np.bincount(inv, minlength=len(uk))[:, None]
            for key, cm in zip(map(tuple, uk), means):
                n = hits.get(key, 0)
                hits[key] = n + 1
                old = col.get(key)
                col[key] = tuple(cm) if old is None else tuple(0.7 * o + 0.3 * c for o, c in zip(old, cm))
        else:
            for key in map(tuple, uk):
                hits[key] = hits.get(key, 0) + 1
        self.frames += 1
        if len(hits) > config.CLOUD_MAX_VOXELS:            # full: forget the voxels seen least
            keep = sorted(hits.items(), key=lambda kv: -kv[1])[:int(config.CLOUD_MAX_VOXELS * 0.8)]
            self.hits = dict(keep)
            self.col = {k: col[k] for k, _ in keep if k in col}

    def colored(self, min_hits=None, max_stale=0):
        """((N, 3) voxel centres in cm, (N, 3) BGR uint8 camera colours or None) - voxels seen at least min_hits
        times. max_stale: a result up to that many frames old will do (the 3D view asks often)."""
        mh = config.CLOUD_MIN_HITS if min_hits is None else min_hits
        c = getattr(self, "_cache", None)
        if c is not None and c[0] == mh and self.frames - c[1] <= max_stale:
            return c[2], c[3]
        ks = [k for k, n in self.hits.items() if n >= mh]
        p = (np.array(ks, np.float32) + 0.5) * self.vox if ks else np.zeros((0, 3), np.float32)
        cols = None
        if ks and self.col:
            grey = (128.0, 128.0, 128.0)
            cols = np.array([self.col.get(k, grey) for k in ks], np.float32).clip(0, 255).astype(np.uint8)
        self._cache = (mh, self.frames, p, cols)
        return p, cols

    def points(self, min_hits=None, max_stale=0):
        """(N, 3) voxel centres seen at least min_hits times (cm)."""
        return self.colored(min_hits, max_stale)[0]

    def __len__(self):
        return len(self.hits)

    def save_npz(self, path, takeoff_yaw=None):
        """The whole cloud (every voxel, hit counts, colours) + the take-off yaw its frame was built in."""
        ks = list(self.hits)
        np.savez_compressed(path, keys=np.array(ks, np.int32).reshape(-1, 3),
                            hits=np.array([self.hits[k] for k in ks], np.int32),
                            cols=np.array([self.col.get(k, (128.0, 128.0, 128.0)) for k in ks], np.float32).reshape(-1, 3),
                            vox=np.float32(self.vox), yaw=np.float32(np.nan if takeoff_yaw is None else takeoff_yaw))
        return path

    @classmethod
    def load_npz(cls, path):
        """(cloud, take-off yaw or None) from save_npz, or (None, None)."""
        try:
            z = np.load(path)
            pc = cls(float(z["vox"]))
            pc.hits = {tuple(int(v) for v in k): int(n) for k, n in zip(z["keys"], z["hits"])}
            pc.col = {tuple(int(v) for v in k): tuple(float(c) for c in cc) for k, cc in zip(z["keys"], z["cols"])}
            yaw = float(z["yaw"])
            return pc, (None if np.isnan(yaw) else yaw)
        except (OSError, KeyError, ValueError):
            return None, None

    def save_ply(self, path, min_hits=None):
        """ASCII .ply (x forward, y right, z up, metres; camera colours when known) - opens in MeshLab /
        CloudCompare / Blender."""
        p, cols = self.colored(min_hits)
        if not len(p):
            return None
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(p)}\nproperty float x\nproperty float y\n"
                     "property float z\n")
            if cols is not None:
                fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            fh.write("end_header\n")
            for i, (a, b, c) in enumerate(p / 100.0):
                if cols is not None:
                    bb, gg, rr = (int(v) for v in cols[i])
                    fh.write(f"{a:.2f} {b:.2f} {c:.2f} {rr} {gg} {bb}\n")
                else:
                    fh.write(f"{a:.2f} {b:.2f} {c:.2f}\n")
        return path
