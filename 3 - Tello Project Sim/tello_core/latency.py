"""Video latency, MEASURED live - keeps the virtual gates glued to the picture.

The virtual gates are drawn for where the drone WAS when the frame on screen was taken. That needs the video's real
delay: published Tello numbers are ~0.17 s (0.10-0.22 s), but the laptop's decoder can add more and it changes with
the Wi-Fi and the CPU. A fixed guess that is 0.1 s off makes every gate slide sideways by ~10 % of the picture in a
90 deg/s turn - "the gates move as the drone flies".

How it is measured (no extra hardware): when the drone turns, the whole picture pans. The pan rate between two frames
(phase correlation of small grey images -> pixels -> deg/s) is the yaw rate AS THE CAMERA SAW IT; the telemetry yaw
gives the yaw rate as it really happened. The video copy is the same signal, late - the lag that lines the two up best
(cross-correlation, 0-0.9 s) is the video latency. Updated every few seconds while the drone turns, smoothed, and only
trusted when the two signals clearly agree.

Nicholas Stafford, developed with Claude Code.
"""
import collections
import math

import cv2
import numpy as np

from . import config


class VideoLatency:
    def __init__(self, default=None):
        self.default = config.VIDEO_LATENCY_S if default is None else default
        self.value = None                       # measured latency (s), None until trusted
        self.quality = 0.0                      # correlation of the last accepted measurement
        self.video = collections.deque(maxlen=400)    # (t frame arrived, yaw rate from the picture deg/s)
        self.yaw = collections.deque(maxlen=1200)     # (t, heading deg) from telemetry
        self._prev = None                       # (t, small grey float32)
        self._win = None
        self._last_est = -1e9
        self.n = 0

    @property
    def latency(self):
        return self.value if self.value is not None else self.default

    # ------------------------------------------------ feeding
    def feed_yaw(self, t, heading):
        self.yaw.append((float(t), float(heading)))

    def feed_frame(self, frame, t):
        """A NEW camera frame arrived at wall time t. Cheap: ~0.3 ms (160 px wide grey)."""
        if frame is None:
            return
        w = 160
        h = max(8, int(frame.shape[0] * w / frame.shape[1]))
        g = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = np.float32(g)
        if self._win is None or self._win.shape != g.shape:
            self._win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        prev, self._prev = self._prev, (float(t), g)
        if prev is None:
            return
        dt = t - prev[0]
        if not 0.01 < dt < 0.25:
            return
        (dx, _dy), resp = cv2.phaseCorrelate(prev[1], g, self._win)
        if resp < 0.08:
            return                              # blurred / featureless: no reading
        deg_px = config.HFOV_DEG / w
        # the scene moves LEFT in the picture when the drone yaws RIGHT -> yaw rate = -dx
        self.video.append((float(t) - 0.5 * dt, -dx * deg_px / dt * config.YAW_SIGN_VIDEO))

    # ------------------------------------------------ estimating
    def _yaw_rate(self, ts):
        """Telemetry yaw rate (deg/s) at times ts (from the heading history, unwrapped)."""
        if len(self.yaw) < 10:
            return None
        t = np.array([a for a, _ in self.yaw])
        h = np.unwrap(np.radians([b for _, b in self.yaw]))
        h = np.degrees(h)
        if np.any(np.diff(t) <= 0):
            keep = np.concatenate([[True], np.diff(t) > 0])
            t, h = t[keep], h[keep]
        rate = np.gradient(h, t)
        k = max(1, int(round(0.06 / max(np.median(np.diff(t)), 1e-3))))   # light smoothing (~60 ms)
        if k > 1:
            rate = np.convolve(rate, np.ones(k) / k, mode="same")
        return np.interp(ts, t, rate, left=np.nan, right=np.nan)

    def estimate(self, now, every=3.0):
        """Re-measure (at most every `every` s). Returns the latency in use."""
        if now - self._last_est < every or len(self.video) < 40:
            return self.latency
        self._last_est = now
        v = np.array(self.video)
        tv, rv = v[:, 0], v[:, 1]
        sel = tv > now - 12.0
        tv, rv = tv[sel], rv[sel]
        if len(tv) < 40 or np.std(rv) < config.LAT_MIN_TURN_DPS:
            return self.latency                 # not turning enough to tell
        best, best_lag = -1.0, None
        for lag in np.arange(0.0, 0.9, 0.01):
            rt = self._yaw_rate(tv - lag)
            if rt is None:
                return self.latency
            ok = ~np.isnan(rt)
            if ok.sum() < 30 or np.std(rt[ok]) < 1e-6:
                continue
            c = float(np.corrcoef(rv[ok], rt[ok])[0, 1])
            if c > best:
                best, best_lag = c, float(lag)
        if best_lag is None or best < config.LAT_MIN_CORR:
            return self.latency
        # physically possible only: the Tello's video is never under ~0.1 s late (11-13 real: '30 ms' on a weak 0.62
        # match made the gates swim in every turn) - an implausible lag is a bad measurement, not the answer
        if not config.LAT_MIN_S <= best_lag <= config.LAT_MAX_S:
            return self.latency
        self.quality = best
        self.n += 1
        self.value = best_lag if self.value is None else 0.7 * self.value + 0.3 * best_lag
        return self.latency
