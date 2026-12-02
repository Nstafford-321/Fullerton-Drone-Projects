"""gate_detector - AI Grand Prix Practice computer vision.

Author: Nicholas Stafford, built with Claude Code
Copyright (c) 2026 Nicholas Stafford. All rights reserved. Shared for academic review only -
do not copy, modify, redistribute or reuse without written permission.

Gate detector: finds race-gate openings in one FPV camera frame and measures
where each one is - distance, direction and which way it faces - from its four
corners and the known gate size (monocular depth, as A2RL allows one camera).

Pipeline per frame:
  1. color segmentation of the gate panels (HSV), small gaps closed;
  2. edge contours: an opening is a hole inside a panel contour;
  3. the hole's outline is reduced to its 4 corners, refined to sub-pixel
     accuracy on the image edges;
  4. Perspective-n-Point on the known square opening -> 3D position and
     orientation of the opening relative to the camera, then the drone body.

Pure OpenCV + numpy, no Webots code: the same class runs on a real drone's
companion computer (e.g. a Jetson) given a calibrated camera matrix.
"""
import math

import cv2
import numpy as np

# Gate panel colors in OpenCV HSV (hue 0-180). The size is the square hole the
# mask leaves: the 5 cm glowing edge strips around each 1.5 m opening are too
# bright to match the panel color, so the hole measures 1.6 m (calibrated on
# recorded flights: blue and orange ranges both within 1% of truth).
COLOR_CLASSES = {
    "blue": {"ranges": [((108, 80, 60), (142, 255, 255))], "size": 1.6},
    "orange": {"ranges": [((4, 130, 100), (17, 255, 255))], "size": 1.6},
}
MIN_HOLE_AREA = 80          # px, smallest opening worth measuring (~25 m away at 640x480)
MIN_SOLIDITY = 0.85         # hole area / its convex hull area: a gate opening is convex
MAX_CORNER_FIT_ERROR = 0.08 # |quadrilateral area - outline area| / outline area, for a large opening
MAX_RANGE = 40.0            # m, farther estimates are too coarse to use
EDGE_OFFSET_PX = 0.0        # px each corner moves outward (calibrated: 0 is unbiased within 15 m)
RANGE_GAIN = 0.0023         # far openings measure short (a few pixels across): +0.23% range per m beyond
RANGE_GAIN_START = 12.0     # this distance (m), calibrated on recorded flights


class Detection:
    """One gate opening seen in the image."""

    def __init__(self, color, size, corners, center_body, normal_body, distance, area, fit_error):
        self.color = color              # "blue" / "orange"
        self.size = size                # m, side of the square that was measured
        self.corners = corners          # 4x2 image points (top-left, top-right, bottom-right, bottom-left)
        self.center_body = center_body  # opening center in the drone body frame (x fwd, y left, z up), m
        self.normal_body = normal_body  # opening's facing direction in the body frame (sign ambiguous)
        self.distance = distance        # m, camera to opening center
        self.area = area                # px
        self.fit_error = fit_error      # how square-like the outline was (0 = perfect)


class GateDetector:
    def __init__(self, width, height, fov, cam_translation, cam_pitch_up, classes=None):
        """Webots-style pinhole camera: `fov` horizontal (rad), mounted at
        `cam_translation` in the body frame and pitched up by `cam_pitch_up` (rad).
        `classes` overrides COLOR_CLASSES (other gate colors / opening sizes)."""
        self.classes = classes if classes is not None else COLOR_CLASSES
        self.width, self.height = width, height
        f = (width / 2) / math.tan(fov / 2)
        self.K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
        c, s = math.cos(cam_pitch_up), math.sin(cam_pitch_up)
        # Camera optical frame (x right, y down, z forward) -> body frame (x fwd, y left, z up).
        optical_to_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
        cam_to_body = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float64)
        self.R = cam_to_body @ optical_to_cam
        self.t = np.array(cam_translation, dtype=np.float64)
        self.kernel = np.ones((3, 3), np.uint8)
        self.last_mask = None

    def project(self, points_body):
        """Image pixels of 3D points given in the body frame (None if any is behind the camera)."""
        pixels = []
        for b in points_body:
            o = self.R.T @ (np.asarray(b, dtype=np.float64) - self.t)
            if o[2] < 0.3:
                return None
            u = self.K @ (o / o[2])
            pixels.append(u[:2])
        return np.array(pixels)

    def detect(self, bgr):
        """All gate openings in one BGR image, nearest first."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = None
        found = []
        self.last_mask = None   # every gate-colored pixel in this frame (for the debug view)
        for color, spec in self.classes.items():
            mask = None
            for lo, hi in spec["ranges"]:
                m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
                mask = m if mask is None else cv2.bitwise_or(mask, m)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            self.last_mask = mask if self.last_mask is None else cv2.bitwise_or(self.last_mask, mask)
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is None:
                continue
            for i, contour in enumerate(contours):
                if hierarchy[0][i][3] < 0:          # outer panel outline, not a hole
                    continue
                area = cv2.contourArea(contour)
                if area < MIN_HOLE_AREA:
                    continue
                hull = cv2.convexHull(contour)
                if area / max(cv2.contourArea(hull), 1.0) < MIN_SOLIDITY:
                    continue
                if self.touches_border(hull):       # cut off by the image edge: corners unknown
                    continue
                quad = self.four_corners(hull)
                if quad is None or quad.size != 8:
                    continue
                quad = quad.reshape(4, 2).astype(np.float32)
                fit_error = abs(cv2.contourArea(quad) - area) / area
                # Small, far openings are only a few pixels across: allow for pixel rounding.
                if fit_error > MAX_CORNER_FIT_ERROR + 2.0 / math.sqrt(area):
                    continue
                if gray is None:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                corners = self.refine(gray, self.order(quad), area, self.width, self.height)
                if EDGE_OFFSET_PX:
                    out = corners - corners.mean(axis=0)
                    corners = corners + out / np.linalg.norm(out, axis=1, keepdims=True) * EDGE_OFFSET_PX * math.sqrt(2)
                det = self.measure(color, spec["size"], corners, area, fit_error)
                if det is not None:
                    found.append(det)
        found.sort(key=lambda d: d.distance)
        return found

    @staticmethod
    def four_corners(hull):
        """The outline reduced to its best 4-corner fit. cv2.approxPolyN needs OpenCV 4.11+;
        older versions fall back to Douglas-Peucker with a growing tolerance, so the vision
        works the same on any computer."""
        if hasattr(cv2, "approxPolyN"):
            return cv2.approxPolyN(hull, 4, ensure_convex=True)
        perimeter = cv2.arcLength(hull, True)
        for eps in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
            approx = cv2.approxPolyDP(hull, eps * perimeter, True)
            if len(approx) == 4:
                return approx
            if len(approx) < 4:
                break
        return None

    def touches_border(self, pts, pad=2):
        x, y, w, h = cv2.boundingRect(pts)
        return x <= pad or y <= pad or x + w >= self.width - pad or y + h >= self.height - pad

    @staticmethod
    def order(quad):
        """Corners as top-left, top-right, bottom-right, bottom-left (image y down)."""
        center = quad.mean(axis=0)
        angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
        quad = quad[np.argsort(angles)]               # clockwise in image coordinates
        start = np.argmin(quad[:, 0] + quad[:, 1])    # top-left = smallest x + y
        return np.roll(quad, -start, axis=0)

    @staticmethod
    def refine(gray, corners, area, width, height):
        """Sub-pixel corner positions from the image edges around each corner.
        A corner whose search window would reach past the image edge keeps its
        fitted position (OpenCV can't search outside the image)."""
        win = int(max(2, min(6, math.sqrt(area) / 10)))
        margin = 2 * win + 3
        inside = ((corners[:, 0] >= margin) & (corners[:, 0] < width - margin)
                  & (corners[:, 1] >= margin) & (corners[:, 1] < height - margin))
        if not inside.any():
            return corners
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05)
        refined = corners.copy()
        pts = corners[inside].reshape(-1, 1, 2).copy()
        refined[inside] = cv2.cornerSubPix(gray, pts, (win, win), (-1, -1), criteria).reshape(-1, 2)
        # Keep a refinement only if it stayed near the fitted corner.
        moved = np.linalg.norm(refined - corners, axis=1)
        return np.where((moved < 1.5 * win)[:, None], refined, corners)

    def measure(self, color, size, corners, area, fit_error):
        h = size / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float64), self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        tvec = tvec.reshape(3)
        distance = float(np.linalg.norm(tvec))
        if tvec[2] <= 0.0 or distance > MAX_RANGE:
            return None
        if distance > RANGE_GAIN_START:   # range calibration for far, few-pixel openings
            scale = 1.0 + RANGE_GAIN * (distance - RANGE_GAIN_START)
            tvec, distance = tvec * scale, distance * scale
        normal_optical = cv2.Rodrigues(rvec)[0][:, 2]
        center_body = self.R @ tvec + self.t
        normal_body = self.R @ normal_optical
        return Detection(color, size, corners, center_body, normal_body, distance, area, fit_error)

    @staticmethod
    def draw(bgr, detections):
        """Debug view: outline and range of every detection."""
        for d in detections:
            pts = d.corners.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(bgr, [pts], True, (0, 255, 0), 2)
            x, y = d.corners[0]
            cv2.putText(bgr, f"{d.distance:.1f}m", (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        return bgr
