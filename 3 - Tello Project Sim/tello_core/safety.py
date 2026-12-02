"""Automatic safety checks applied every tick, on top of the operator's keys.

Returns warnings for the OSD, an optional forced action (land), and whether
autonomy must pause (hover). Edge-triggered: each forced action fires once.
"""

from . import config, units


class SafetyMonitor:
    def __init__(self, log=print):
        self.log = log
        self.reset()

    def reset(self):
        self._fired = set()
        self._geo_out = False

    def _once(self, key, msg):
        if key in self._fired:
            return False
        self._fired.add(key)
        self.log(f"[SAFETY] {msg}")
        return True

    def evaluate(self, state, odom, flying, video_age, autonomous, geofence_cm=None):
        geofence_cm = geofence_cm or config.GEOFENCE_RADIUS_CM
        warns, action, pause = [], None, False
        if state.link_age > config.LINK_LOST_S and (flying or not config.RELINK):
            warns.append(f"LINK LOST {state.link_age:.1f}s")     # (on the ground: the corner says RECONNECTING)
            if flying:
                pause = True
        if not flying:
            if state.battery and state.battery < config.MIN_TAKEOFF_BATTERY:
                warns.append(f"BATTERY {state.battery}% - CHARGE")
            if state.temph >= config.TEMP_LAND_C:
                # (HOT below this is shown in the corner status pill, not as a banner mid-screen)
                warns.append(f"TOO HOT {units.temp(state.temph)} - power off a few minutes to cool")
            return warns, None, False

        if state.battery <= config.CRITICAL_BATTERY_LAND:
            warns.append(f"CRITICAL BATTERY {state.battery}% - LANDING")
            if self._once("bat", f"battery {state.battery}% -> auto land"):
                action = "land"
        elif state.battery <= config.LOW_BATTERY_WARN:
            warns.append(f"LOW BATTERY {state.battery}%")

        if state.temph >= config.TEMP_LAND_C:
            warns.append(f"OVERHEAT {units.temp(state.temph)} - LANDING")
            if self._once("temp", "overheat -> auto land"):
                action = "land"                              # (HOT below this: the corner pill turns red)

        if state.flight_time >= config.MAX_FLIGHT_TIME_S:
            warns.append("MAX FLIGHT TIME - LANDING")
            if self._once("time", "max flight time -> auto land"):
                action = "land"

        if state.height >= config.MAX_ALTITUDE_CM:
            warns.append(f"ALTITUDE LIMIT {config.MAX_ALTITUDE_CM}cm")

        if autonomous and video_age > config.VIDEO_STALL_S:
            warns.append(f"VIDEO STALL {video_age:.1f}s - HOVER")
            pause = True

        out = odom.distance > geofence_cm
        if out:
            warns.append(f"GEOFENCE {odom.distance / 100:.1f}m - press R to return")
            # (already landing - e.g. a long course's finish, whose race fence ends with the race - is the right answer:
            # no alarming "paused (hover)" line then)
            if not self._geo_out and getattr(state, "busy", "") != "land":
                self.log("[SAFETY] geofence crossed -> autonomy paused (hover)")
            if autonomous:
                pause = True
        self._geo_out = out
        return warns, action, pause

    @staticmethod
    def limit_rc(rc, state):
        lr, fb, ud, yaw = rc
        if state.height >= config.MAX_ALTITUDE_CM and ud > 0:
            ud = -15
        return (lr, fb, ud, yaw)
