"""The teaching content for Fullerton Drone Hub Builders. All text, no game logic.

ROOM_LESSONS     shown the first time you walk into a room (and by the tip command)
SIZE_CHOICES     what each drone size is for
STYLE_CHOICES    what each flight style is about and what it scores
BENCH_QUESTIONS  the solder bench quiz, with the reason behind every answer
GLOSSARY         every term in the game, for "what is kv"

To add a bench question, add a dict to BENCH_QUESTIONS. To add a glossary word,
add one entry to GLOSSARY.

Author: Nicholas Stafford (built with Claude Code)
"""
from hub_parts import ALL, BIG, F, S, T, W

ROOM_LESSONS = {
    "front_desk": "Every build starts with two choices. Size sets how big the props are, and that decides "
                  "almost every other part. Flight style decides what the drone is good at.",
    "parts_wall": "The frame is the skeleton and it sets the prop size. Props MUST match the frame. Race frames "
                  "are thin and light, freestyle frames have thick arms to survive crashes, and long range "
                  "frames leave room for GPS and big batteries.",
    "motor_shelf": "A motor's size is its stator: 2207 means 22mm wide and 7mm tall. KV means RPM per volt, so "
                   "high KV is for low voltage and low KV is for high voltage. Too many battery cells and the "
                   "motor spins too fast and overheats.",
    "electronics_bench": "The flight controller (FC) is the brain and the ESC drives the motors. Check two numbers: "
                         "max cells must cover your battery, and amps must cover your motors. The receiver hears "
                         "your radio. ELRS 2.4GHz is fast, 900MHz and Crossfire reach farther.",
    "video_lab": "This is what you see in your goggles. ANALOG is cheap, light and nearly instant, but fuzzy. "
                 "DIGITAL looks far better and records HD, but costs more and weighs more. Latency is the delay "
                 "between the camera and your eyes, and racers care about it most.",
    "battery_cage": "Cells (S) are voltage and mAh is the fuel tank. More mAh flies longer but weighs more, so "
                    "it's always a trade. LiPo gives big bursts of power. Li-ion stores more energy but sags "
                    "if you fly hard, so it's for long range.",
    "solder_station": "Good soldering is what separates a drone that flies from one that falls. Hot iron, flux, "
                      "quick joints. Have the Mentor inspect first, because a part swap is cheaper now.",
    "test_field": "Thrust-to-weight (TWR) tells you how the drone will feel. 2:1 barely flies, 4:1 is gentle, "
                  "and racers and freestylers like 8:1 to 12:1.",
}

SIZE_CHOICES = {
    W: "Indoor ducted micro. Bounces off walls, safe to fly in the Hub lobby.",
    T: "Small and nimble. A light park quad.",
    F: "The classic FPV size. Does race, freestyle and cruising well.",
    S: "Big props and big batteries, made for distance.",
}

# style: (what it's about, what scores points)
STYLE_CHOICES = {
    "race": ("Gates and laps.",
             "high thrust-to-weight, low weight, low video latency"),
    "freestyle": ("Flips, dives and power loops.",
                  "thrust-to-weight of 6 to 14, a tough frame, good footage"),
    "longrange": ("Fly far and come home.",
                  "long flight time, long video and radio range, GPS"),
}

# Each answer is (text, "good"/"ok"/"bad", hidden risk if bad). A risk is (chance it strikes, what happens).
# "why" is shown after every answer, right or wrong.
BENCH_QUESTIONS = [
    {"cls": BIG, "q": "You're tinning the big XT60 battery pads. Iron temperature?",
     "why": "Big pads pull heat away fast. A hot iron with a big tip melts solder quickly, so the joint flows "
            "and the pad isn't cooked. Too cool makes a weak 'cold joint'.",
     "a": [("~420C with a big chisel tip", "good", None),
           ("~300C and take your time", "bad", (0.3, "The cold XT60 joint lets go on a punch-out. Instant power loss!")),
           ("~250C and press really hard", "bad", (0.35, "You lifted a pad. Power flickers and the quad drops!"))]},
    {"cls": (W,), "q": "Soldering the whoop's tiny battery pigtail. Best move?",
     "why": "Tiny pads burn off easily. A fine tip and flux let the solder flow in a second or two, "
            "before the heat damages the board.",
     "a": [("Fine tip, ~350C, flux, quick touch", "good", None),
           ("Big chisel tip at 450C, hold it there", "bad", (0.35, "You cooked a pad. Power flickers mid-flight!")),
           ("No flux, just pile on more solder", "bad", (0.2, "The blobby joint cracks. Brownout mid-flight!"))]},
    {"cls": ALL, "q": "Two motors spin the wrong way. Fastest fix without re-soldering?",
     "why": "Modern ESCs can reverse a motor in software. Swapping two motor wires also works but means more "
            "soldering. Flipping a prop makes it push down instead of up.",
     "a": [("Reverse them in the ESC configurator / Betaflight", "good", None),
           ("Swap any two motor wires", "ok", None),
           ("Flip those props upside down", "bad", (0.9, "Wrong thrust direction. It flips over the instant you arm!"))]},
    {"cls": ALL, "q": "First time plugging in a battery. What do you do?",
     "why": "A smoke stopper limits the current. If there's a short, it trips instead of burning up your "
            "electronics. Always keep props off on the bench too.",
     "a": [("Use a smoke stopper", "good", None),
           ("Just plug it in, YOLO", "bad", (0.25, "A solder bridge you missed lets out the magic smoke!")),
           ("Plug in with props on to see if it works", "bad", (0.25, "It lurched on the bench and bent a motor shaft. It shakes apart!"))]},
    {"cls": ALL, "q": "The arrow printed on the flight controller should point...",
     "why": "The gyro has to know which way is forward. Point the arrow forward, or tell Betaflight how the "
            "board is rotated. If they disagree, the drone corrects the wrong way.",
     "a": [("Forward, toward the camera", "good", None),
           ("Backward, then set board alignment 180 in Betaflight", "ok", None),
           ("Doesn't matter, it figures it out", "bad", (0.8, "Gyro orientation is wrong. It flips out on takeoff!"))]},
    {"cls": ALL, "q": "How do you bind ELRS to your radio?",
     "why": "ELRS uses a binding phrase. Radio and receiver with the same phrase find each other, and that "
            "keeps your drone from listening to anyone else's radio.",
     "a": [("Same binding phrase on radio and receiver", "good", None),
           ("It auto-binds to any radio nearby", "bad", (0.4, "It was never actually bound. No control link!")),
           ("Type your WiFi password into the receiver", "bad", (0.4, "That's not how any of this works. No control link!"))]},
    {"cls": BIG, "q": "Where does the receiver antenna go?",
     "why": "Carbon fiber blocks radio signals, so keep antennas up and away from it. Antenna length is tuned "
            "to the frequency, so never cut one.",
     "a": [("Up and away from carbon, in a TPU mount", "good", None),
           ("Taped flat against the carbon frame", "bad", (0.35, "Carbon blocks the signal. FAILSAFE! It drops!")),
           ("Snip it shorter to save weight", "bad", (0.5, "The antenna is detuned now. Link drops at 200m!"))]},
    {"cls": (W,), "q": "Where does the whoop's receiver antenna go?",
     "why": "On a whoop the props are right there. Route the antenna where it can't reach them, "
            "or the first flight cuts it off.",
     "a": [("Routed up out the back, away from the props", "good", None),
           ("Let it dangle under the frame", "bad", (0.4, "The props chop the antenna. FAILSAFE! It drops!"))]},
    {"cls": ALL, "q": "Powering the VTX on the bench. Antenna?",
     "why": "A video transmitter pushes its power out through the antenna. With no antenna, "
            "that power turns to heat and can burn out the VTX in seconds.",
     "a": [("Always screw the antenna on first", "good", None),
           ("A few seconds without one is fine", "bad", (0.4, "The VTX cooked itself. Video cuts out mid-flight!"))]},
    {"cls": BIG, "q": "Which capacitor goes on the battery leads?",
     "why": "Motors braking send voltage spikes back into the power lines. A low-ESR capacitor soaks them up. "
            "Its voltage rating must beat a full battery: 6S is 25.2V, so a 16V cap fails.",
     "a": [("Low-ESR 1000uF, 35V or higher", "good", None),
           ("A 16V cap, it fit better", "bad", (0.35, "On a full pack the cap bursts. Smoke and a dead ESC!")),
           ("Skip it", "ok", None)]},
    {"cls": ALL, "q": "First flight tune?",
     "why": "PID values control how hard the drone corrects itself. Too high makes it shake and overheat its "
            "motors. Presets are made for your size of drone, so they're a safe start.",
     "a": [("Load the Betaflight preset for your size", "good", None),
           ("Crank every PID to max for a 'locked in' feel", "bad", (0.5, "Violent oscillation! Motors land too hot to touch.")),
           ("Copy a random tune from a forum post", "bad", (0.25, "Wrong tune for this quad. It wobbles into a tree!"))]},
    {"cls": ALL, "q": "Failsafe setup before the maiden flight?",
     "why": "Failsafe decides what the drone does when it loses your radio signal. Test it on the bench with "
            "props off, so you know it won't fly away.",
     "a": [("Set it, then test it: props off, turn the radio off", "good", None),
           ("Skip it, I never lose signal", "bad", (0.2, "Signal hiccup with no failsafe. It flies off into the trees!"))]},
    {"cls": BIG, "q": "Motor screws?",
     "why": "A screw that's too long touches the motor's copper windings and shorts it. "
            "Threadlocker stops vibration from backing the screws out.",
     "a": [("Correct length, dab of blue threadlocker", "good", None),
           ("The longest screws in the bin", "bad", (0.6, "The screws touch the windings. A motor shorts out!")),
           ("Correct length, no threadlocker", "ok", None)]},
]

# (every name for the term): explanation
GLOSSARY = {
    ("kv",): "RPM per volt, with no load. 1950KV on a 22.2V battery spins about 43,000 RPM. "
             "High KV suits low voltage, low KV suits high voltage.",
    ("stator", "motor size"): "The part of the motor that holds the copper windings. 2207 means 22mm wide and "
                              "7mm tall. Wider and taller makes more torque but weighs more.",
    ("cells", "cell", "s", "1s", "2s", "4s", "6s", "voltage", "volts"): "A LiPo cell is about 3.7V, and S counts "
        "the cells in a battery. 6S is 22.2V. More voltage means more power, if your motors and ESC are rated for it.",
    ("mah", "capacity", "fuel"): "Milliamp-hours: how much charge a battery holds. Think of it as the fuel tank. "
                                 "More mAh flies longer, but adds weight.",
    ("wh", "watt hours", "energy"): "Watt-hours are the real energy in a battery: volts x amp-hours. "
                                    "Flight time is about usable Wh divided by the watts you're flying at.",
    ("c rating", "c"): "How fast a battery can safely give up its charge. 1300mAh at 120C can burst about 156 amps. "
                       "Too low a rating and the voltage sags.",
    ("twr", "thrust to weight", "thrust-to-weight", "thrust"): "Total motor thrust divided by the drone's weight. "
        "2:1 barely flies, 4:1 is gentle, and race or freestyle quads like 8:1 to 12:1.",
    ("esc", "speed controller"): "Electronic Speed Controller. Turns flight controller commands into power for the "
                                 "motors. Its amp rating must cover what the motors pull.",
    ("fc", "flight controller"): "The brain. Its gyro senses movement hundreds of times a second and it adjusts "
                                 "the motors to keep the drone doing what your sticks say.",
    ("stack", "aio", "all in one", "4 in 1"): "A stack is a flight controller on top of an ESC board. An AIO (all-in-one) "
                                              "puts them on one board, and whoops use these to save weight.",
    ("vtx", "video transmitter"): "Sends the camera picture from the drone to your goggles. "
                                  "Never power one without its antenna attached.",
    ("analog",): "Video sent like old TV. Cheap, light and nearly instant, but fuzzy, with static as the signal weakens.",
    ("digital", "hd"): "Video sent as data. Sharp HD picture with recording, but it costs more and weighs more. "
                       "Instead of static, a weak signal goes blocky and then freezes.",
    ("latency", "lag", "delay"): "The delay between what the camera sees and what your goggles show. "
                                 "At race speed, even 20 milliseconds means reacting late.",
    ("hdzero",): "A digital video system built for racing: very low, steady latency and a clearer picture than analog.",
    ("dji", "o4", "walksnail"): "Digital video systems known for great picture and long range. "
                                "They add a little more latency than analog or HDZero.",
    ("receiver", "rx"): "The small radio on the drone that hears your sticks. It has to match your radio's system.",
    ("elrs", "expresslrs"): "ExpressLRS, a popular open source control link. Fast and long range, "
                            "bound with a shared binding phrase.",
    ("crossfire", "900mhz", "900"): "Long range control links. Lower frequencies like 900MHz bend around "
                                    "trees and terrain better than 2.4GHz.",
    ("lipo", "lithium polymer"): "The standard FPV battery. Gives huge bursts of power. Handle with care, "
                                 "and keep it at storage charge when you're not flying.",
    ("lihv",): "A LiPo that charges slightly higher (4.35V a cell), common on tiny whoops for a little extra power.",
    ("li-ion", "li ion", "liion", "21700"): "Holds more energy for its weight than a LiPo, but can't deliver big bursts. "
                                            "Great for long range cruising, bad for racing.",
    ("sag", "voltage sag"): "When you demand more current than a battery can give, its voltage drops and the "
                            "drone loses power right when you need it.",
    ("capacitor", "cap", "low-esr", "esr"): "Soaks up voltage spikes from the motors braking, protecting the ESC "
                                            "and cleaning up your video. Must be rated above full battery voltage.",
    ("smoke stopper",): "A current limiter you plug in before the battery. If there's a short, it trips instead of "
                        "letting your electronics burn.",
    ("failsafe",): "What the drone does when it loses your radio signal. Usually drop or disarm, or fly home with GPS.",
    ("gps rescue", "gps"): "Uses GPS to fly the drone home if the control link is lost. It can't help with a power "
                           "failure, because a dead drone can't fly anywhere.",
    ("betaflight",): "The most popular open source firmware for FPV flight controllers. "
                     "You set it up from a computer with Betaflight Configurator.",
    ("pid", "pids", "tune"): "The three numbers that control how hard the drone corrects itself. "
                             "Too high makes it shake and overheats the motors.",
    ("whoop", "tiny whoop"): "A very small drone with ducts around its props, safe enough to fly indoors.",
    ("props", "prop", "propeller", "pitch", "blades"): "5x4.3x3 means 5 inch diameter, 4.3 inch pitch, 3 blades. More "
        "pitch or blades means more grip and speed, but pulls more amps.",
    ("toothpick",): "An ultra-light open-prop frame. Very fast and efficient, but fragile.",
    ("desync",): "When the ESC loses track of where a motor is. The motor stutters or stops, usually mid-punch-out.",
    ("punch-out", "punch out", "punch"): "Slamming the throttle to full. This is when your motors, ESC and battery "
                                         "are under the most stress.",
    ("bando",): "An abandoned building, a favorite place to fly freestyle. Short for 'bandoned'.",
    ("freestyle",): "Flying for style: flips, rolls and dives through gaps. Needs punch and a tough frame.",
    ("xt60", "xt30"): "The battery connector. XT60 is common on 5 inch and bigger, XT30 on smaller quads.",
    ("flux",): "Paste that helps solder flow and stick. It's the easiest way to make a clean joint.",
    ("tinning", "tin"): "Putting a little solder on a pad or wire first, so joining them later takes just a touch.",
    ("cold joint",): "A dull, weak solder joint from too little heat. It can crack in flight and cut power.",
    ("threadlocker", "loctite"): "A drop on a screw stops vibration from slowly unscrewing it.",
    ("tpu",): "Tough flexible plastic, usually 3D printed, used for antenna mounts and arm guards.",
    ("maiden", "maiden flight"): "A drone's very first flight. Do it somewhere open with a full battery.",
}


def lookup_term(text):
    """Finds a glossary entry for what was typed. Returns (names, explanation) or None."""
    text = text.strip().lower()
    for names, explanation in GLOSSARY.items():
        if text in names or (text.endswith("s") and text[:-1] in names):
            return names, explanation
    return None


def glossary_terms():
    """The first name of every glossary entry, sorted, for the learn list."""
    return sorted(names[0] for names in GLOSSARY)


def all_glossary_names():
    return [name for names in GLOSSARY for name in names]
