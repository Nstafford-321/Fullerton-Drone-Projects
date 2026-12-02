"""One interface for the real Tello and the simulator.

    drone.connect(); drone.start_video()
    frame, frame_id = drone.get_frame()   # BGR, FRAME_W x FRAME_H
    state = drone.get_state()             # DroneState
    drone.set_rc(lr, fb, ud, yaw)         # latest setpoint; a sender thread transmits at 20 Hz
    drone.takeoff() / land() / flip('f')  # non-blocking, run on a command worker
    drone.emergency()                     # immediate motor cut, bypasses everything

Failsafes built in here:
  * RC setpoint older than RC_STALE_S -> zeros are sent (main loop froze -> drone hovers)
  * If this whole program dies the sender stops -> Tello auto-lands after ~15 s on its own.
"""

import queue
import threading
import time

import cv2
import numpy as np

from . import config
from .types import DroneState


class BaseDrone:
    is_sim = False
    v_full = config.TELLO_RC_FULL_CMS      # cm/s per 100 % stick (measured on the real Tello)
    real_model = True                      # real Tello: stick dead band + speed saturation apply
    name = "drone"

    def __init__(self, log=print):
        self.log = log
        self._sp = (0, 0, 0, 0)
        self._sp_time = 0.0
        self._sp_lock = threading.Lock()

    def set_rc(self, lr, fb, ud, yaw):
        sp = tuple(int(max(-100, min(100, round(v)))) for v in (lr, fb, ud, yaw))
        with self._sp_lock:
            self._sp = sp
            self._sp_time = time.time()

    def _current_sp(self):
        with self._sp_lock:
            if time.time() - self._sp_time > config.RC_STALE_S:
                return (0, 0, 0, 0)
            return self._sp


# ====================================================================== REAL
class RealDrone(BaseDrone):
    name = "TELLO"

    def __init__(self, log=print, host=None, video=None):
        super().__init__(log)
        import logging
        from djitellopy import Tello
        # djitellopy logs every 'rc' packet at INFO (5,500 lines in a 7-minute flight buried the real events in
        # app_*.log); command replies / errors still come through - ours log what matters
        Tello.LOGGER.setLevel(logging.INFO if config.TELLO_LIB_VERBOSE else logging.WARNING)
        self.host = host or "192.168.10.1"
        try:
            self.tello = Tello(host=self.host)
        except OSError as e:                                     # UDP 8889 taken (10-26: the app clicked open 3x)
            raise ConnectionError("another copy of HORUS SKYWORKS (or the Tello app) is already using the drone's "
                                  "connection - close it, then start again") from e
        self._video = video          # swarm: shared SwarmVideo receiver (frames sorted by drone IP)
        self._frame_read = None
        self._last_raw = None
        self._frame = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._last_state_obj = None
        self._last_state_time = time.time()
        self._cmd_q = queue.Queue()
        self._busy = ""
        self._flying = False
        self._stop = threading.Event()
        self._io_lock = threading.Lock()   # serialises commands that wait for a reply
        self._snr = -1
        self.sport_now = False             # FlightCore: SPORT selected AND the pilot is flying (never autonomy)

    def set_sport(self, on):
        """The real Tello flies through the SDK only (its Fast mode needed DJI's app protocol - removed 11-04, the
        project is race-only now)."""
        return "SPORT is a simulator speed mode - the real Tello races on the SDK sticks" if on else None

    def connect(self):
        self.log("Connecting to Tello (are you on the TELLO-XXXXXX Wi-Fi?)...")
        if self._video is None and not self._answers():          # nothing at the drone's own Wi-Fi address
            ip = self._find_on_network()
            if ip is None:
                raise ConnectionError(
                    "no Tello answered - is it switched on, and is this laptop on its TELLO-xxxxxx Wi-Fi (or on the "
                    "swarm Wi-Fi it was put on)?")
            from djitellopy import Tello
            self.host = ip
            self.tello = Tello(host=ip)
        self.tello.connect()
        self._last_state_time = time.time()
        from .units import temp
        c = self.tello.get_temperature()
        self.log(f"Connected. Battery {self.tello.get_battery()}%  Temp {temp(c)} ({c}C)")
        if config.MISSION_PADS:
            try:                                  # Tello EDU only; a plain Tello answers 'error' -> ignored
                self.tello.enable_mission_pads()
                self.tello.set_mission_pad_detection_direction(0)     # downward only = 20 Hz
                self.log("Mission pads ON (downward camera, 20 Hz)")
            except Exception as e:
                self.log(f"Mission pads not available ({e})")
        threading.Thread(target=self._rc_loop, daemon=True, name="rc-sender").start()
        threading.Thread(target=self._cmd_loop, daemon=True, name="cmd-worker").start()
        threading.Thread(target=self._snr_loop, daemon=True, name="wifi-snr").start()
        if config.RELINK and self._video is None:          # (swarm drones: the swarm keeps its own links)
            from . import swarm_wifi as sw
            from .relink import Relink
            self.relink = Relink(send=self.tello.send_command_without_return,
                                 wifi=lambda: sw.parse_interface(sw.netsh(["wlan", "show", "interfaces"])[1])["ssid"],
                                 join=lambda ssid: sw.netsh(["wlan", "connect", f"name={ssid}"]),
                                 on_back=self._after_relink, log=self.log)
            self.relink.remember_wifi()
            threading.Thread(target=self._relink_loop, daemon=True, name="relink").start()

    def _answers(self, tries=3, timeout=2):
        """Quick 'command' through djitellopy's own socket (UDP 8889 - the Tello replies there; a check from another
        port never hears it). Any reply counts: djitellopy only keeps packets from the drone's address, and the Tello
        sometimes answers the first 'command' with a binary 0xCC packet ('response decode error') - it IS there
        (10-27 evening: a single try took that for 'no Tello'). Up to 3 tries, ~6 s at most."""
        for _ in range(tries):
            try:
                r = str(self.tello.send_command_with_return("command", timeout=timeout)).lower()
            except Exception:
                continue
            if "ok" in r or "decode error" in r:
                return True
        return False

    def _find_on_network(self):
        """The Tello isn't on its own Wi-Fi: after SWARM setup it lives on the shared Wi-Fi (router mode). Find it there
        (the laptop must be on that Wi-Fi too) -> its IP, or None."""
        from . import swarm_wifi as sw
        try:
            ssid = sw.parse_interface(sw.netsh(["wlan", "show", "interfaces"])[1])["ssid"]
        except Exception:
            ssid = None
        pfx = sw.local_prefix()
        if sw.is_drone_ssid(ssid) or pfx == "192.168.10" or "TELLO" in (ssid or "").upper():
            self.log(f"[link] on the drone's Wi-Fi ({ssid}) but it didn't answer - switched on? (restart it)")
            return None                                          # on its own Wi-Fi (any name) but silent
        if not pfx:
            return None
        self.log(f"[link] no Tello on its own Wi-Fi - looking on {ssid or 'this network'} ({pfx}.x) ...")
        ips = sw.scan_safe(pfx)
        if not ips:
            return None
        self.log(f"[link] found the Tello at {ips[0]} on {ssid or 'this network'} (router mode, from SWARM setup). "
                 "Back to its own Wi-Fi: hold its power button ~5 s.")
        return ips[0]

    @property
    def link_status(self):
        r = getattr(self, "relink", None)
        return r.status if r is not None else "ok"

    def _relink_loop(self):
        while not self._stop.is_set():
            time.sleep(1.0)
            try:
                self.relink.step(time.time() - self._last_state_time, self._flying)
            except Exception as e:
                self.log(f"[link] watchdog: {e}")

    def _after_relink(self):
        """The Tello answered again after a battery swap: video on, wait for frames, new reader if the old one
        doesn't resume; mission pads again."""
        with self._io_lock:
            try:
                self.tello.send_control_command("command")
                self.tello.streamon()
            except Exception as e:
                self.log(f"[link] streamon after reconnect: {e}")
        if config.MISSION_PADS:
            try:
                self.tello.enable_mission_pads()
                self.tello.set_mission_pad_detection_direction(0)
            except Exception:
                pass
        t0 = time.time()
        while time.time() - t0 < 5.0 and (self._frame_time < t0):
            time.sleep(0.25)
            self.get_frame()
        if self._frame_time < t0 and self._video is None:   # the old decoder didn't pick the stream up again
            try:
                old = self.tello.background_frame_read
                if old is not None:
                    old.stop()
                self.tello.background_frame_read = None
                self._frame_read = self.tello.get_frame_read()
                self.log("[link] video reader restarted")
            except Exception as e:
                self.log(f"[link] video didn't come back yet ({e}) - VIDEO button / restart if it stays black")

    def start_video(self):
        self.tello.streamon()
        if self._video is None:
            self._frame_read = self.tello.get_frame_read()
        self.log("Video stream on")

    # ------------------------------------------------ video
    def get_frame(self):
        if self._video is not None:                       # swarm: decoded by the shared receiver
            img, t = self._video.frame(self.host)
            if img is not None and t != self._frame_time:
                if img.shape[1] != config.FRAME_W or img.shape[0] != config.FRAME_H:
                    img = cv2.resize(img, (config.FRAME_W, config.FRAME_H))
                self._frame, self._frame_time = img, t
                self._frame_id += 1
            return self._frame, self._frame_id
        if self._frame_read is None:
            return None, self._frame_id
        raw = self._frame_read.frame
        if raw is not None and raw is not self._last_raw and raw.ndim == 3 and raw.shape[0] > 100:
            self._last_raw = raw
            # djitellopy 2.5 decodes to RGB; OpenCV wants BGR
            bgr = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
            if bgr.shape[1] != config.FRAME_W or bgr.shape[0] != config.FRAME_H:
                bgr = cv2.resize(bgr, (config.FRAME_W, config.FRAME_H))
            self._frame = bgr
            self._frame_id += 1
            self._frame_time = time.time()
        return self._frame, self._frame_id

    def video_age(self):
        return time.time() - self._frame_time if self._frame_time else 99.0

    # ------------------------------------------------ state
    def get_state(self):
        try:
            s = self.tello.get_current_state()
        except Exception:
            s = {}
        if s and s is not self._last_state_obj:
            self._last_state_obj = s
            self._last_state_time = time.time()
        g = s.get if s else (lambda k, d=0: d)
        if s:
            self._touchdown_check(g("tof", 0), g("h", 0), g("roll", 0), g("pitch", 0))
        return DroneState(
            battery=g("bat", 0), height=g("h", 0), tof=g("tof", 0), baro=g("baro", 0),
            pitch=g("pitch", 0), roll=g("roll", 0), yaw=g("yaw", 0),
            vgx=g("vgx", 0), vgy=g("vgy", 0), vgz=g("vgz", 0),
            templ=g("templ", 0), temph=g("temph", 0), flight_time=g("time", 0),
            is_flying=self._flying, busy=self._busy,
            link_age=time.time() - self._last_state_time, wifi_snr=self._snr,
            pad_id=g("mid", -1) if g("mid", -1) not in (None, 0) else -1,
            pad_x=g("x", 0), pad_y=g("y", 0), pad_z=g("z", 0),
        )

    def _touchdown_check(self, tof, h, roll=0.0, pitch=0.0):
        """Down on the floor WITHOUT a land command (real log 2026-10-14: the Tello came down during a show's 360 -
        ToF 10, h <= 0 - and the station kept flying it for 3 s, then sent LAND to a landed drone ('error')): ToF at
        the floor + baro height not above take-off for TOUCHDOWN_S, no command running -> landed.
        Also TUMBLED: roll / pitch far past anything it flies (race 2026-10-22: it lay upside down - roll 179, the ToF
        reading the ceiling - for 9 s while the racer kept 'exploring')."""
        t_up = getattr(self, "_takeoff_t", None)
        if t_up is not None and self._flying and not self._busy:
            # take-off 'ok' but did it go up? (10-27 evening: 'ok' after 2 s, then h 0 / ToF no reading for 40 s - too
            # hot - while the station believed it was flying and every LAND got 'error')
            if h >= 30 or 40 <= tof <= 300:
                self._takeoff_t = None                       # climbing: a real take-off
            elif time.time() - t_up >= config.TAKEOFF_VERIFY_S:
                self._takeoff_t = None
                self._flying = False
                self.tello.is_flying = False
                self.last_error = ("TAKE-OFF DIDN'T HAPPEN - the Tello said ok but stayed on the ground (too hot? "
                                   "battery? props?) - let it cool / check it, then TAKEOFF", time.time())
                self.log("[safety] take-off answered ok but the Tello never left the ground - treated as landed")
                return
        if not self._flying or self._busy or not config.TOUCHDOWN_DETECT:
            self._ground_t = None
            return
        tumbled = abs(roll) > config.TOUCHDOWN_TUMBLE_DEG or abs(pitch) > config.TOUCHDOWN_TUMBLE_DEG
        if (tof <= config.TOUCHDOWN_TOF_CM and h <= 10) or tumbled:
            now = time.time()
            if getattr(self, "_ground_t", None) is None:
                self._ground_t = now
            elif now - self._ground_t >= config.TOUCHDOWN_S:
                self._flying = False
                self.tello.is_flying = False
                self._ground_t = None
                self.touchdowns = getattr(self, "touchdowns", 0) + 1     # the race director counts it as a crash
                self.last_error = ("THE TELLO IS DOWN - it touched down without a LAND (bumped something, low battery "
                                   "or too hot?) - check it, then TAKEOFF", time.time())
                self.log("[safety] touched down without a LAND command - flight ended (autonomy stopped)")
        else:
            self._ground_t = None

    # ------------------------------------------------ commands
    def pad_go(self, x, y, z, speed, mid, then_land=False):
        """SDK 'go x y z speed mN' - fly relative to mission pad N (the drone does the geometry)."""
        self._cmd_q.put(f"sdk:go {int(x)} {int(y)} {int(z)} {int(speed)} m{int(mid)}")
        if then_land:
            self._cmd_q.put("land")

    # ---- PRECISE moves (11-17 rebuild): the Tello flies these with its OWN position hold (downward camera) - no
    # stick lag, no odometry in the loop. What Tello EDU teams use to fly through hoops reliably.
    def move_rel(self, fwd, right, up, speed):
        """Fly straight to a point (body frame, cm) at `speed` cm/s - SDK 'go x y z speed' (+y = LEFT on the Tello).
        Every axis 0 or 20..500 cm (the SDK refuses a move under 20 cm on every axis)."""
        x, y, z = _go_axes(fwd, right, up)
        if x is None:
            return False
        self._cmd_q.put(f"sdk:go {x} {y} {z} {int(max(10, min(100, speed)))}")
        return True

    def turn(self, deg):
        """Turn on the spot (+ = right / clockwise) - SDK 'cw' / 'ccw'."""
        d = int(round(deg))
        if abs(d) < 3:
            return False
        self._cmd_q.put(f"sdk:{'cw' if d > 0 else 'ccw'} {min(360, abs(d))}")
        return True

    def stop_move(self):
        """Abort a move NOW (hover in place) - straight onto the socket, like KILL (the command thread is waiting for
        the move's 'ok')."""
        self.sdk_fail = getattr(self, "sdk_fail", 0) + 1         # (the stopped move is never a pass)
        try:
            self.tello.send_command_without_return("stop")
        except Exception as e:
            self.log(f"stop send error: {e}")
        while not self._cmd_q.empty():
            try:
                self._cmd_q.get_nowait()
            except queue.Empty:
                break

    def takeoff(self):
        self._cmd_q.put("takeoff")

    def land(self):
        # one LAND at a time (10-27 night: LAND pressed twice during a slow take-off - both queued, the second got
        # 'error' from a drone already down)
        if self._busy == "land" or "land" in list(self._cmd_q.queue):
            return
        self._cmd_q.put("land")

    def flip(self, d):
        self._cmd_q.put(f"flip:{d}")

    def emergency(self):
        # straight onto the socket, no queue, no lock, no waiting
        try:
            self.tello.send_command_without_return("emergency")
        except Exception as e:
            self.log(f"EMERGENCY send error: {e}")
        self._flying = False
        self.tello.is_flying = False
        while not self._cmd_q.empty():
            try:
                self._cmd_q.get_nowait()
            except queue.Empty:
                break
        self.log("EMERGENCY: motors cut")

    def _cmd_loop(self):
        while not self._stop.is_set():
            try:
                cmd = self._cmd_q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._busy = cmd.split(":")[0]
            try:
                with self._io_lock:
                    self._drain_replies()
                    if cmd == "takeoff":
                        if self._flying:
                            continue
                        self.tello.send_rc_control(0, 0, 0, 0)
                        self.tello.takeoff()
                        self._flying = True
                        self._takeoff_t = time.time()       # _touchdown_check: it must really climb
                        self.log("Takeoff complete")
                    elif cmd == "land":
                        self.tello.send_rc_control(0, 0, 0, 0)
                        self.tello.land()
                        self._flying = False
                        self.log("Landed")
                    elif cmd.startswith("flip:"):
                        # the Tello flips reliably only from a steady hover: stop the sticks, settle, flip;
                        # it answers 'error' when it won't (battery < 50 %, still moving) -> settle and try once more
                        d = cmd.split(":")[1]
                        self.tello.send_rc_control(0, 0, 0, 0)
                        time.sleep(0.4)
                        try:
                            self.tello.flip(d)
                        except Exception as e1:
                            self.log(f"Flip {d} refused ({e1}) - settling and retrying once")
                            self.tello.send_rc_control(0, 0, 0, 0)
                            time.sleep(0.8)
                            self.tello.flip(d)
                        self.log(f"Flip {d} done")
                        self.flips_done = getattr(self, "flips_done", 0) + 1
                    elif cmd.startswith("sdk:"):
                        self.tello.send_rc_control(0, 0, 0, 0)
                        c = cmd[4:]
                        # a move answers 'ok' only when it is FINISHED: wait long enough, and send it ONCE
                        # (djitellopy re-sends on its 7 s time-out - a slow move would be flown twice)
                        r = str(self.tello.send_command_with_return(c, timeout=_sdk_timeout(c))).strip().lower()
                        if r != "ok":
                            self.sdk_fail = getattr(self, "sdk_fail", 0) + 1     # (the racer never counts it)
                            self.log(f"[precise] '{c}' answered '{r}'")
                            self.last_error = (f"MOVE REFUSED: {r}", time.time())
                        else:
                            self.sdk_ok = getattr(self, "sdk_ok", 0) + 1
                            self.log(f"'{c}' done")
            except Exception as e:
                self.log(f"Command '{cmd}' failed: {e}")
                if cmd == "takeoff":                       # surfaced on screen by FlightCore (real log 2026-10-09)
                    self.last_error = (self._takeoff_refused_why(), time.time())
                if cmd == "land":
                    # if land 'failed' it may still be landing; trust height
                    self._flying = self.get_state().tof > 30
            finally:
                self._busy = ""

    def _drain_replies(self):
        """Drop replies that came late for an EARLIER command (10-28: the background 'wifi?' answered '90' after its
        time-out, and the next TAKEOFF read that as its own reply -> 'takeoff failed: 90')."""
        try:
            self.tello.get_own_udp_object()["responses"].clear()
        except Exception:
            pass

    def _takeoff_refused_why(self):
        """The LIKELY reason the Tello said no (10-28: after 3 crashes at 88-91 C the generic 'flat surface...' text
        sent the pilot looking at the floor)."""
        st = self.get_state()
        from .units import temp
        if st.temph >= config.TEMP_WARN_C - 6:
            return f"TAKEOFF REFUSED - the Tello is hot ({temp(st.temph)}): switch it OFF 10 min to cool"
        if getattr(self, "touchdowns", 0):
            return ("TAKEOFF REFUSED - after a crash the Tello's level sensor needs a reset: switch it OFF and ON, "
                    "check the props spin freely")
        if st.battery < 15:
            return f"TAKEOFF REFUSED - battery {st.battery:.0f}%: swap it"
        return ("TAKEOFF REFUSED BY THE TELLO - flat level surface, props free; switch it OFF and ON if it repeats")

    def _rc_loop(self):
        period = 1.0 / config.RC_SEND_HZ
        while not self._stop.is_set():
            t0 = time.time()
            if not self._busy:
                lr, fb, ud, yw = self._current_sp()
                try:
                    self.tello.send_rc_control(lr, fb, ud, yw)
                except Exception:
                    pass
            time.sleep(max(0.0, period - (time.time() - t0)))

    def _snr_loop(self):
        while not self._stop.is_set():
            time.sleep(5.0)
            if self._busy or (self._flying and config.RACE_PRECISE):
                continue        # (in flight a late 'wifi?' answer could be read as a precise move's reply)
            if self._io_lock.acquire(timeout=0.1):
                try:
                    r = self.tello.send_read_command("wifi?")
                    self._snr = int(str(r).strip().split()[0])
                except Exception:
                    pass
                finally:
                    self._io_lock.release()

    def close(self):
        """Quick: fire-and-forget 'streamoff' and stop the video reader. (djitellopy's streamoff() / end() retry 4 x 7 s
        each when the drone has gone quiet - 10-27: closing the window then hung and left the app running unseen.)"""
        self._stop.set()
        for cmd in ("rc 0 0 0 0", "streamoff"):
            try:
                self.tello.send_command_without_return(cmd)
            except Exception:
                pass
        try:
            if self.tello.background_frame_read is not None:
                self.tello.background_frame_read.stop()
        except Exception:
            pass


# ====================================================================== SIM
class SimDrone(BaseDrone):
    """Simulated Tello. realtime=True runs physics in a thread against the wall
    clock (interactive); realtime=False is stepped by the caller (headless batch).
    camera='render' draws the synthetic world; camera=<int> uses that webcam as
    the 'drone camera' while the drone itself is simulated.
    """
    is_sim = True
    name = "SIM"

    def __init__(self, world, realtime=True, camera="render", log=print):
        super().__init__(log)
        self.world = world
        self.realtime = realtime
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame = None
        self._frame_id = 0
        self._frame_t = -1.0
        self._cap = None
        self._cam_mode = camera
        self._seen_events = 0
        if realtime:                                   # interactive sim flies like the MEASURED real Tello
            world.v_full = config.TELLO_RC_FULL_CMS
            world.real_model = True                    # dead band + ~140 cm/s saturation, like the real drone

    @property
    def v_full(self):
        return self.world.v_full or config.RC_MAX_SPEED_CMS

    @property
    def real_model(self):
        return bool(getattr(self.world, "real_model", False))

    def connect(self):
        self.log("SIM drone connected")
        if self.realtime:
            threading.Thread(target=self._physics_loop, daemon=True, name="sim-physics").start()

    def start_video(self):
        if self._cam_mode != "render":
            self._cap = cv2.VideoCapture(int(self._cam_mode), cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self.log("Webcam-as-camera failed to open, falling back to rendered sim")
                self._cap = None
        self.log("SIM video on")

    def _physics_loop(self):
        last = time.time()
        period = 1.0 / max(config.SIM_PHYSICS_HZ, 10)
        while not self._stop.is_set():
            # SIM_PHYSICS_HZ steps a second (it was a 5 ms sleep = ~110 Hz of Python collision checks holding the GIL:
            # the live station's main loop - vision, racer, windows - fell to 7-13 Hz and the racer skipped gates)
            time.sleep(max(0.001, period - (time.time() - last)))
            now = time.time()
            dt = min(now - last, 0.05)
            last = now
            self.advance(dt)

    def set_sport(self, on):
        """Simulator: the Tello's Fast mode is always available (SPORT speed mode, manual flying)."""
        return None

    def advance(self, dt):
        with self._lock:
            self.world.sport = bool(getattr(self, "sport_now", False))
            lr, fb, ud, yw = self._current_sp_sim()
            self.world.set_rc(lr, fb, ud, yw)
            self.world.step(dt)
            self._drain_events()

    def _current_sp_sim(self):
        # In headless mode wall-clock staleness is meaningless; the caller sets rc every tick.
        if not self.realtime:
            return self._sp
        return self._current_sp()

    def _drain_events(self):
        ev = self.world.events
        while self._seen_events < len(ev):
            t, kind, detail = ev[self._seen_events]
            self._seen_events += 1
            self.log(f"[sim t={t:5.1f}] {kind} {detail}".rstrip())

    def get_frame(self):
        if self._cap is not None:
            ok, img = self._cap.read()
            if ok:
                self._frame = cv2.resize(img, (config.FRAME_W, config.FRAME_H))
                self._frame_id += 1
            return self._frame, self._frame_id
        t = self.world.t
        if t - self._frame_t >= 1 / 30 or self._frame is None:
            with self._lock:
                _, pos, yaw, pitch = self.world.delayed_pose()
                self._frame_pose = (np.array(pos, float), yaw, pitch)
                self._frame = self.world.render_pose(pos, yaw, pitch)          # the vision's frame
                self._disp = None
            self._frame_t = t
            self._frame_id += 1
        return self._frame, self._frame_id

    def display_frame(self):
        """What the operator sees of the drone camera: the vision's frame at the same pose, plus the display layers -
        HORUS SKYWORKS branding, racing-hall look, camera realism (None when there's nothing to add - then the vision
        frame is shown as it is)."""
        w = self.world
        if self._cap is not None or not w.display_differs():
            return None
        if getattr(self, "_disp", None) is None and getattr(self, "_frame_pose", None) is not None:
            with self._lock:
                pos, yaw, pitch = self._frame_pose
                self._disp = w.render_display(pos, yaw, pitch)
        return getattr(self, "_disp", None)

    def video_age(self):
        return 0.0

    def get_state(self):
        with self._lock:
            return self.world.tello_state()

    def detections(self):
        with self._lock:
            return self.world.ground_truth_detections()

    def takeoff(self):
        with self._lock:
            self.world.takeoff()

    def land(self):
        with self._lock:
            self.world.land()

    def flip(self, d):
        with self._lock:
            self.world.flip(d)

    def pad_go(self, x, y, z, speed, mid, then_land=False):
        with self._lock:
            self.world.go_pad(x, y, z, speed, mid, then_land)

    def move_rel(self, fwd, right, up, speed):
        x, y, z = _go_axes(fwd, right, up)
        if x is None:
            return False
        with self._lock:                                  # (the sim takes body-frame fwd / right / up)
            self.world.go_rel(x, -y if config.TELLO_GO_Y_LEFT else y, z, max(10, min(100, speed)))
        return True

    def turn(self, deg):
        if abs(deg) < 3:
            return False
        with self._lock:
            self.world.turn_rel(max(-360.0, min(360.0, float(deg))))
        return True

    def stop_move(self):
        with self._lock:
            self.world.stop_move()

    @property
    def sdk_ok(self):
        return getattr(self.world, "sdk_ok", 0)

    @property
    def sdk_fail(self):
        return getattr(self.world, "sdk_fail", 0)

    def emergency(self):
        with self._lock:
            self.world.emergency()
        self.log("EMERGENCY: motors cut (sim)")

    def swap_battery(self):
        """Simulator: fresh battery (landed only)."""
        with self._lock:
            return self.world.swap_battery()

    def reset_sim(self):
        """Simulator: TRUE RESET - back on the pad, motors off, battery 100 %, nothing crashed."""
        with self._lock:
            ok = self.world.reset_drone()
            self._frame = None                         # next frame is drawn from the new pose
        return ok

    def close(self):
        self._stop.set()
        if self._cap is not None:
            self._cap.release()


def _sdk_timeout(cmd):
    """Seconds to wait for an SDK command's 'ok' (it comes when the move is done): distance / speed + slack."""
    p = cmd.split()
    try:
        if p[0] == "go" and len(p) >= 5:
            d = (float(p[1]) ** 2 + float(p[2]) ** 2 + float(p[3]) ** 2) ** 0.5
            return d / max(10.0, float(p[4])) + 6.0
        if p[0] in ("cw", "ccw"):
            return float(p[1]) / 60.0 + 5.0
    except (ValueError, IndexError):
        pass
    return 20.0


def _go_axes(fwd, right, up):
    """Body-frame cm -> the SDK's 'go x y z' integers (x forward, y = LEFT when TELLO_GO_Y_LEFT, z up), capped at 500.
    The SDK refuses a move only when EVERY axis is inside +-20 cm, so small sideways / height corrections ride along
    with a bigger move (SDK 2.0 guide; dropping them left the commit up to 19 cm low / off the centre).
    (None, None, None) if the whole move is under 20 cm."""
    def ax(v):
        return int(round(max(-500.0, min(500.0, float(v)))))
    x, r, z = ax(fwd), ax(right), ax(up)
    if max(abs(x), abs(r), abs(z)) < 20:
        return None, None, None
    return x, (-r if config.TELLO_GO_Y_LEFT else r), z


def make_drone(args, world=None, log=print):
    """Pick a drone from parsed CLI args (--sim / --webcam-cam)."""
    if getattr(args, "sim", False) or getattr(args, "webcam_cam", None) is not None:
        from . import sim
        if world is None and config.SIM_COURSE:                 # a course from the simulator course library
            from . import courselib
            world = sim.SimWorld([], seed=args.seed)
            courselib.install(world, config.SIM_COURSE, seed=args.seed, log=log)
            from .detection import apply_gate_profile     # the vision sizes its gates to the course's own
            log(f"[gates] profile -> {apply_gate_profile(courselib.profile_for(config.SIM_COURSE))}, "
                f"race fence {courselib.fit_fence(world) / 100:.0f} m")
            return SimDrone(world, realtime=True, camera="render" if getattr(args, "webcam_cam", None) is None
                            else args.webcam_cam, log=log)
        if world is None and config.SIM_SCENE == "race":
            rng = np.random.default_rng(args.seed)
            world = sim.SimWorld(sim.scene_race_demo(rng), seed=args.seed)
            world.pads = [(1, 0.0, 0.0)]
            log("SIM: race course - 5 gates hanging at different heights, unknown to the drone")
        if world is None:
            world = sim.SimWorld(sim.scene_playground(np.random.default_rng(args.seed)), seed=args.seed)
            world.pads = [(1, 0.0, 0.0), (2, 250.0, 0.0), (3, 250.0, 250.0), (4, 0.0, 250.0)]   # mission pads
        if config.SIM_BRANDING:
            sim.add_branding(world)                    # HORUS SKYWORKS billboards, gate tags, logo start pad
        cam = "render" if getattr(args, "webcam_cam", None) is None else args.webcam_cam
        return SimDrone(world, realtime=True, camera=cam, log=log)
    return RealDrone(log=log)
