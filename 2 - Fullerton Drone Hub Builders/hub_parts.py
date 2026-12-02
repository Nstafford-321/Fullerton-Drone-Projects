"""Parts catalog for Fullerton Drone Hub Builders. All data, no game logic.

To add a part, add one part(...) line to the right list. It shows up in the
shop automatically for the drone sizes listed in its "cls".

Sizes: "whoop" = Tiny Whoop, "3in", "5in", "7in"
"bonus" gives extra score points when the part suits the flight style.

Author: Nicholas Stafford (built with Claude Code)
"""

W, T, F, S = "whoop", "3in", "5in", "7in"
ALL, BIG, MID = (W, T, F, S), (T, F, S), (F, S)


def part(name, price, grams, cls, desc="", bonus=None, **stats):
    item = {"name": name, "price": price, "g": grams, "cls": cls, "desc": desc, "bonus": bonus or {}}
    item.update(stats)
    return item


DRONE_SIZES = {
    W: {"name": "Tiny Whoop (65/75mm)", "budget": 250, "watts_per_gram": 0.20, "target_g": 30,
        "lr_minutes": 5, "speed": 15, "lap_base": 14},
    T: {"name": '3" Micro', "budget": 450, "watts_per_gram": 0.22, "target_g": 200,
        "lr_minutes": 10, "speed": 35, "lap_base": 22},
    F: {"name": '5" Standard', "budget": 600, "watts_per_gram": 0.20, "target_g": 550,
        "lr_minutes": 12, "speed": 50, "lap_base": 26},
    S: {"name": '7" Long Range', "budget": 750, "watts_per_gram": 0.14, "target_g": 900,
        "lr_minutes": 25, "speed": 60, "lap_base": 32},
}

FLIGHT_STYLES = {
    "race": {"name": "Race", "power": 2.8, "min_time": 2.5},
    "freestyle": {"name": "Freestyle", "power": 2.2, "min_time": 3.5},
    "longrange": {"name": "Long Range", "power": 1.1, "min_time": 8},
}

FRAMES = [
    part("65mm whoop frame + canopy", 8, 5, (W,), "Tight and quick indoors. Takes 31mm props.", {"race": 6}, prop=31, dur=2),
    part("75mm whoop frame + canopy", 10, 6, (W,), "More thrust and float. Takes 40mm props.", {"freestyle": 5}, prop=40, dur=3),
    part("75mm reinforced-duct whoop frame", 14, 8, (W,), "Survives wall hits. Takes 40mm props.", {"freestyle": 6, "longrange": 3}, prop=40, dur=4),
    part('3" toothpick frame (open props)', 30, 25, (T,), "Featherweight race micro. Fragile.", {"race": 10}, prop=3, dur=2),
    part('3" freestyle frame, 4mm arms', 45, 45, (T,), "Tough little park ripper.", {"freestyle": 10}, prop=3, dur=4),
    part('3" cruiser frame, long body', 40, 38, (T,), "Room for GPS and a bigger pack.", {"longrange": 8}, prop=3, dur=3),
    part('5" race frame, 4mm X arms', 70, 85, (F,), "Low profile, slices through gates.", {"race": 10}, prop=5, dur=3),
    part('5" freestyle frame, 6mm arms', 85, 125, (F,), "Built to take bando concrete.", {"freestyle": 10}, prop=5, dur=5),
    part('5" deadcat cruiser frame', 75, 115, (F,), "Props out of the camera view.", {"longrange": 10}, prop=5, dur=4),
    part('7" long range frame, 5mm arms', 110, 175, (S,), "Stretched for big packs.", {"longrange": 10}, prop=7, dur=4),
    part('7" basher freestyle frame, 6mm arms', 120, 210, (S,), "Heavy and nearly unbreakable.", {"freestyle": 10}, prop=7, dur=5),
]

PROPS = [
    part("31mm tri-blade props", 4, 1.0, (W,), "Fits 65mm frames ONLY.", size=31, thrust=1.0, eff=1.0),
    part("40mm quad-blade props", 4, 1.4, (W,), "Grippy. Fits 75mm frames ONLY.", {"freestyle": 3}, size=40, thrust=1.15, eff=1.05),
    part("40mm tri-blade efficient props", 4, 1.2, (W,), "Longer flights. 75mm frames ONLY.", {"longrange": 5}, size=40, thrust=1.05, eff=0.92),
    part('3" tri-blade props (3018)', 5, 4, (T,), "Balanced grip and speed.", size=3, thrust=1.0, eff=1.0),
    part('3" bi-blade props (3020)', 5, 3, (T,), "Less grip, more flight time.", {"longrange": 5}, size=3, thrust=0.88, eff=0.85),
    part('5" tri-blade 5x4.3 (freestyle)', 5, 16, (F,), "Smooth and predictable.", {"freestyle": 4}, size=5, thrust=1.0, eff=1.0),
    part('5" tri-blade 5.1x5 (race)', 5, 17, (F,), "Max speed, eats batteries.", {"race": 6}, size=5, thrust=1.08, eff=1.15),
    part('5" bi-blade 5x3 (cruiser)', 5, 13, (F,), "Efficient and quiet.", {"longrange": 6}, size=5, thrust=0.85, eff=0.85),
    part('7" bi-blade 7x3.5 (long range)', 8, 26, (S,), "The long range standard.", {"longrange": 6}, size=7, thrust=0.95, eff=0.85),
    part('7" tri-blade 7x4', 8, 30, (S,), "More grip for big freestyle.", {"freestyle": 4}, size=7, thrust=1.05, eff=1.05),
]

# grams = ONE motor (you buy a set of 4). thrust = grams of thrust per motor at its rated cells.
MOTORS = [
    part("0702 27000KV motors (1S)", 38, 1.9, (W,), "Light and zippy.", {"race": 5}, thrust=30, cells=1, amps=4),
    part("0802 19000KV motors (1S)", 42, 2.4, (W,), "More torque for bigger props.", {"freestyle": 5}, thrust=36, cells=1, amps=5),
    part("1002 15000KV motors (2S)", 50, 3.0, (W,), "Rated for 2S. Weak on 1S.", {"freestyle": 4, "race": 4}, thrust=62, cells=2, amps=6),
    part("1404 4600KV motors (4S)", 60, 9, (T,), "Classic 4S micro motor.", {"race": 5}, thrust=380, cells=4, amps=15),
    part("1504 3100KV motors (6S)", 68, 11, (T,), "6S punch for 3-inch.", {"freestyle": 5}, thrust=520, cells=6, amps=14),
    part("2306 2450KV motors (4S)", 80, 31, (F,), "Old-school 4S. Do NOT feed it 6S.", thrust=1350, cells=4, amps=40),
    part("2207 1950KV motors (6S freestyle)", 95, 33, (F,), "Smooth and torquey.", {"freestyle": 5}, thrust=1550, cells=6, amps=45),
    part("2306.5 1800KV motors (6S race)", 100, 30, (F,), "Light bell, ferocious punch.", {"race": 8}, thrust=1600, cells=6, amps=50),
    part("2207 1700KV motors (6S cruiser)", 90, 32, (F,), "Lower KV sips the battery.", {"longrange": 6}, thrust=1400, cells=6, amps=38),
    part("2806.5 1300KV motors (6S)", 110, 50, (S,), "Strong 7-inch all-rounder.", {"freestyle": 5}, thrust=2000, cells=6, amps=45),
    part("2807 1100KV motors (6S efficiency)", 105, 52, (S,), "Built for long cruising.", {"longrange": 8}, thrust=1800, cells=6, amps=38),
]

STACKS = [
    part("1S AIO flight controller (ELRS rx + analog VTX)", 45, 3.5, (W,), "All-in-one whoop brain. 1S ONLY.", max_cells=1, amps=5, has_rx=True, has_vtx=True),
    part("1-2S AIO flight controller (ELRS rx, NO VTX)", 55, 3.8, (W,), "For digital whoops.", max_cells=2, amps=12, has_rx=True, has_vtx=False),
    part("1-2S AIO flight controller (ELRS rx + analog VTX)", 65, 4.2, (W,), "Does it all, 1S or 2S.", max_cells=2, amps=12, has_rx=True, has_vtx=True),
    part("20x20 AIO FC/ESC 25A with onboard ELRS (2-4S)", 60, 7, (T,), "Built-in receiver. 4S max.", max_cells=4, amps=25, has_rx=True, has_vtx=False),
    part("20x20 AIO FC/ESC 35A (2-6S)", 70, 8, (T,), "Handles 6S. Needs a receiver.", max_cells=6, amps=35, has_rx=False, has_vtx=False),
    part("30x30 budget stack 40A (2-4S)", 70, 16, MID, "Cheap... but 4S max.", max_cells=4, amps=40, has_rx=False, has_vtx=False),
    part("20x20 light stack 45A (3-6S)", 95, 13, MID, "Saves grams for racing.", {"race": 3}, max_cells=6, amps=45, has_rx=False, has_vtx=False),
    part("30x30 stack 55A (3-6S)", 110, 18, MID, "The safe all-rounder.", max_cells=6, amps=55, has_rx=False, has_vtx=False),
    part("30x30 heavy duty stack 65A (3-8S)", 135, 22, MID, "Basically unkillable.", {"freestyle": 3}, max_cells=8, amps=65, has_rx=False, has_vtx=False),
]

RECEIVERS = [
    part("Use the flight controller's onboard ELRS", 0, 0, ALL, "Free, IF your board has one.", range=6, onboard=True),
    part("ELRS 2.4GHz nano receiver", 15, 0.6, ALL, "Tiny, fast link.", {"race": 2}, range=7, onboard=False),
    part("ELRS 900MHz receiver", 25, 1.5, BIG, "Punches through trees.", {"longrange": 5}, range=9, onboard=False),
    part("TBS Crossfire Nano receiver", 30, 2.0, BIG, "The OG long range link.", {"longrange": 5}, range=9, onboard=False),
]

# img and range are scored 1-10. lat = video latency in milliseconds.
VIDEO = [
    part("ANALOG: tiny whoop camera (uses the AIO's VTX)", 15, 2, (W,), "Needs an AIO board WITH a VTX!", kind="analog", lat=5, img=3, range=4, needs_vtx=True),
    part("DIGITAL: HDZero Whoop Lite", 95, 5, (W,), "Digital with analog-like latency.", {"race": 4}, kind="digital", lat=4, img=6, range=5, needs_vtx=False),
    part("DIGITAL: DJI O4 Lite", 110, 9, (W, T), "Gorgeous HD, more latency.", {"freestyle": 4}, kind="digital", lat=25, img=8, range=7, needs_vtx=False),
    part("ANALOG: micro camera + 600mW VTX", 45, 6, (T,), "Light, cheap, instant.", kind="analog", lat=5, img=3, range=6, needs_vtx=False),
    part("DIGITAL: HDZero race camera + 1W VTX", 160, 12, (T, F), "Racer's digital. Super low latency.", {"race": 4}, kind="digital", lat=4, img=6, range=7, needs_vtx=False),
    part("ANALOG: mini camera + 800mW VTX", 60, 10, MID, "Old reliable. Fuzzy but instant.", kind="analog", lat=5, img=3, range=7, needs_vtx=False),
    part("DIGITAL: Walksnail Avatar HD Pro", 170, 25, MID, "Crisp HD, solid range.", kind="digital", lat=22, img=8, range=8, needs_vtx=False),
    part("DIGITAL: DJI O4 Pro (4K)", 230, 32, BIG, "Best picture and range. Pricey.", {"freestyle": 5, "longrange": 3}, kind="digital", lat=25, img=10, range=9, needs_vtx=False),
]

# grams are calculated from cells x mAh. c = how many amps the pack can push before it sags.
BATTERIES = [
    part("1S 300mAh LiHV", 7, 0, (W,), "Light. About 3 minutes.", cells=1, mah=300, chem="LiPo", c=30),
    part("1S 450mAh LiHV", 9, 0, (W,), "Longer flights, heavier.", cells=1, mah=450, chem="LiPo", c=30),
    part("2S 380mAh LiPo", 12, 0, (W,), "Double voltage. Needs 2S parts.", cells=2, mah=380, chem="LiPo", c=60),
    part("4S 650mAh LiPo", 22, 0, (T,), "Light 4S pack.", cells=4, mah=650, chem="LiPo", c=95),
    part("4S 850mAh LiPo", 26, 0, (T,), "More time, more grams.", cells=4, mah=850, chem="LiPo", c=95),
    part("6S 550mAh LiPo", 28, 0, (T,), "6S punch in a small pack.", cells=6, mah=550, chem="LiPo", c=95),
    part("4S 1500mAh LiPo", 30, 0, (F,), "Classic 4S pack.", cells=4, mah=1500, chem="LiPo", c=120),
    part("6S 1100mAh LiPo", 32, 0, (F,), "Light 6S for racing.", cells=6, mah=1100, chem="LiPo", c=120),
    part("6S 1300mAh LiPo", 38, 0, (F,), "The 5-inch standard.", cells=6, mah=1300, chem="LiPo", c=120),
    part("6S 1800mAh LiPo", 48, 0, (F, S), "Longer flights, real weight.", cells=6, mah=1800, chem="LiPo", c=120),
    part("6S 2200mAh LiPo", 58, 0, (S,), "Big LiPo for big props.", cells=6, mah=2200, chem="LiPo", c=100),
    part("6S 4000mAh Li-ion (21700)", 70, 0, (F, S), "Huge range. Sags if you rip.", {"longrange": 5}, cells=6, mah=4000, chem="Li-ion", c=10),
    part("6S 5000mAh Li-ion (21700)", 85, 0, (S,), "Maximum endurance.", {"longrange": 6}, cells=6, mah=5000, chem="Li-ion", c=9),
]

EXTRAS = [
    part("Self-powered buzzer", 5, 2, ALL, "Screams when your quad is lost in tall grass.", {"longrange": 2, "freestyle": 1}, key="buzzer"),
    part("GPS module (rescue mode)", 22, 8, BIG, "Flies home if the link drops.", {"longrange": 3}, key="gps"),
    part("TPU armor kit", 12, 10, BIG, "+1 durability, protects antennas.", {"freestyle": 2}, key="tpu", dur=1),
    part("Low-ESR capacitor (1000uF 35V)", 3, 4, BIG, "Soaks up voltage spikes that kill ESCs.", key="cap"),
    part("Action camera on top", 90, 28, MID, "Buttery 4K footage. Real weight.", {"freestyle": 8}, key="actioncam", img=10),
]

CATALOG = {"frame": FRAMES, "props": PROPS, "motors": MOTORS, "stack": STACKS,
           "rx": RECEIVERS, "video": VIDEO, "battery": BATTERIES, "extras": EXTRAS}
SLOT_NAMES = {"frame": "Frame", "props": "Props", "motors": "Motors (x4)", "stack": "Flight Controller / ESC",
              "rx": "Receiver", "video": "Video System", "battery": "Battery", "extras": "Extras"}
REQUIRED_SLOTS = ["frame", "props", "motors", "stack", "rx", "video", "battery"]
WHOOP_PROP_MM = {65: 31, 75: 40}  # whoop frame size -> prop size that fits it
