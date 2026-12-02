"""SHOWCASE (hands-free demo): a race lands, the result card stays up, then the next course loads with its own gate
profile and the next countdown starts - with nobody touching anything."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_simulations as rs  # noqa: E402
from tello_core import config, courselib  # noqa: E402
from tello_core.controllers import GateBrain, ManualBrain  # noqa: E402
from tello_core.detection import apply_gate_profile  # noqa: E402


def test_showcase_moves_on_to_the_next_course():
    saved = (config.SHOWCASE, config.SHOWCASE_PAUSE_S, config.GATE_GEOFENCE_CM)
    try:
        config.SHOWCASE, config.SHOWCASE_PAUSE_S = ["oval", "aigp chicane"], 2.0
        gb = GateBrain()
        ep = rs.Episode([], {"MANUAL": ManualBrain(), "GATE-RUN": gb}, "GATE-RUN", 1, gates=True)
        courselib.install(ep.world, "oval", 1, log=lambda m: None)
        ep.core.director.path = os.path.join(config.LOG_DIR, "sim_race_results.jsonl")
        ep.op.cmd("race:go", 1.0)
        ep.run(300, stop=lambda e: e.world.course_name == "aigp chicane"
               and e.core.director.phase in ("COUNTDOWN", "TAKEOFF", "RACING"))
        assert ep.world.course_name == "aigp chicane", ep.core.director.phase
        assert ep.core.director.phase in ("COUNTDOWN", "TAKEOFF", "RACING")
        assert config.GATE_PROFILE == "aigp" and config.GATE_OPENING_CM == 150
        ep.close()
    finally:
        config.SHOWCASE, config.SHOWCASE_PAUSE_S, config.GATE_GEOFENCE_CM = saved
        apply_gate_profile("small")
