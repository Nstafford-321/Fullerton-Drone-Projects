"""FIDUCIAL LOCALIZATION: printed ArUco markers taped at KNOWN spots fix the drone's position in the room.

Dead reckoning drifts (~5-15 % of distance flown - 1-1.5 m over an 18 m round trip in our tests). A marker of known
size at a known place, seen by the camera, gives the camera's pose by PnP (OpenCV IPPE_SQUARE) - so the drone's
ABSOLUTE position, to a few cm up close. Each fix goes into the odometry's Kalman update (Odometry.fix) weighted by
how good it is (range, view angle, fit), and outliers are rejected.

fiducials.json (project folder) - one entry per marker, take-off frame (x forward, y right, z up, cm):
    [{"id": 20, "x": 500, "y": 0,   "z": 120, "yaw": 180, "size": 20},     # on the wall ahead, facing back at us
     {"id": 21, "x": 250, "y": 300, "z": 120, "yaw": -90, "size": 20}]     # on the right wall, facing left
  yaw = the direction the marker FACES (out of the wall, into the room), degrees in the same frame.
  Print with:  python tools/make_fiducials.py   (DICT_4X4_50, ids 20+; gate markers use 1-19). Measure the black
  square's size exactly - the range is only as good as that number.
"""

import json
import math
import os

import cv2
import numpy as np

from . import config


def load_map(path=None):
    path = path or config.FIDUCIAL_FILE
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {int(m["id"]): m for m in json.load(f)}


def camera_matrix(w, h):
    fx = (w / 2) / math.tan(math.radians(config.HFOV_DEG / 2))
    fy = (h / 2) / math.tan(math.radians(config.VFOV_DEG / 2))
    return np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], np.float64)


def marker_axes(yaw_deg):
    """World directions of the marker's x (viewer's right), y (up) and z (out of the wall) axes."""
    n = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0.0])
    hd = math.radians(yaw_deg + 180.0)                        # a viewer facing the marker looks this way
    x = np.array([-math.sin(hd), math.cos(hd), 0.0])           # ...and this is their right (y = right of x)
    return x, np.array([0.0, 0.0, 1.0]), n


class FiducialLocalizer:
    def __init__(self, markers=None):
        self.markers = markers if markers is not None else load_map()
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.FIDUCIAL_DICT))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)
        self.last = []                                         # last fixes, for the display

    def locate(self, bgr):
        """[(id, (x, y) cm, sigma cm, range cm)] - one absolute position per known marker in view."""
        if not self.markers:
            return []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            self.last = out
            return out
        from .detection import square_pnp                      # verified 2-branch PnP (OpenCV 5's IPPE is unreliable)
        sx = config.FRAME_W / gray.shape[1]
        for c, i in zip(corners, ids.ravel()):
            m = self.markers.get(int(i))
            if m is None or int(i) < config.FIDUCIAL_MIN_ID:
                continue
            s = float(m["size"]) / 2.0
            obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)   # TL TR BR BL, y up
            raw = c.reshape(4, 2)
            gh, gw = gray.shape[:2]
            if (raw[:, 0].min() < 6 or raw[:, 1].min() < 6 or raw[:, 0].max() > gw - 6
                    or raw[:, 1].max() > gh - 6):
                continue                                       # touching the frame edge: corners unreliable
            img = raw.astype(np.float64) * sx                  # square_pnp's camera model is FRAME_W x FRAME_H
            best = None
            for err, R, t in square_pnp(obj, img):
                p = (-R.T @ t.reshape(3, 1)).ravel()           # camera position in the marker frame (x r, y up, z out)
                if p[2] > 0 and (best is None or err < best[0]):
                    best = (err, p)
            if best is None:
                continue
            err, p = best
            rng = float(np.linalg.norm(p))
            if rng > config.FIDUCIAL_MAX_RANGE_CM or err > 2.5:
                continue
            ax, ay, az = marker_axes(float(m["yaw"]))
            world = np.array([m["x"], m["y"], m["z"]], float) + p[0] * ax + p[1] * ay + p[2] * az
            off_axis = math.degrees(math.acos(min(1.0, p[2] / max(rng, 1e-6))))
            sigma = 3.0 + 0.035 * rng + 0.15 * off_axis + 4.0 * err      # cm: near, square-on, clean = precise
            out.append((int(i), (float(world[0]), float(world[1])), sigma, rng))
        self.last = out
        return out


def marker_image(marker_id, px=200):
    """ArUco marker with a white quiet zone (what you print / what the simulator draws)."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.FIDUCIAL_DICT))
    core = cv2.aruco.generateImageMarker(d, int(marker_id), px)
    b = px // 4
    return cv2.copyMakeBorder(core, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
