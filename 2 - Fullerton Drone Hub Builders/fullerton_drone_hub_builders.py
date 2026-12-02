"""Fullerton Drone Hub Builders - a word-based game that teaches FPV drone building.

Walk the Hub, pick a drone size (Tiny Whoop, 3", 5", 7") and a flight style (race,
freestyle, long range), buy every part, solder it up, and fly the maiden flight.
The game explains each part as you buy it, warns you about parts that don't match
and why, and tells you how to score higher. Finished builds are saved as JSON in
Documents\\Fullerton Drone Hub Builds so a future Webots simulator phase can fly them
(see ROADMAP.md).

The code is split into four files:
    fullerton_drone_hub_builders.py   the game (this file)
    hub_parts.py                      every part and its numbers
    hub_lessons.py                    room lessons, bench quiz, glossary
    hub_commands.py                   understands what the player types

Author: Nicholas Stafford (built with Claude Code)
Run in a terminal:  python fullerton_drone_hub_builders.py          (add --fast to skip delays)
Run as an app:      double-click "Hub Builders.pyw" or "Start Game.bat"
"""
import json
import random
import re
import sys
import textwrap
import time
from collections import namedtuple
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True  # keeps __pycache__ out of the folder, so it's clean to share

from hub_commands import (BUY_WORDS, DIRECTION_WORDS, FILLER_WORDS, ROOM_NICKNAMES, SELL_SLOT_LABELS, SELL_SLOT_WORDS,
                          SHOP_FILLER, clean_words, normalize_command, parse_answer, parse_size, parse_style,
                          suggest_command, suggest_term, word_in)
from hub_lessons import BENCH_QUESTIONS, ROOM_LESSONS, SIZE_CHOICES, STYLE_CHOICES, glossary_terms, lookup_term
from hub_parts import CATALOG, DRONE_SIZES, F, FLIGHT_STYLES, REQUIRED_SLOTS, S, SLOT_NAMES, T, W, WHOOP_PROP_MM

AUTHOR = "Nicholas Stafford"
VERSION = "1.1"
BUILD_DIR = Path.home() / "Documents" / "Fullerton Drone Hub Builds"
RULE = "=" * 70

# What the Hub Mentor finds. level is FATAL (won't fly), RISK (might crash) or WARN (flies, but worse).
# why teaches the reason and the fix. story is what happens at the field, chance is how often it strikes.
Problem = namedtuple("Problem", "level message why story chance")

SLOT_PLAIN = {"frame": "a frame", "props": "props", "motors": "motors", "stack": "a flight controller",
              "rx": "a receiver", "video": "a video system", "battery": "a battery"}
SCORE_GRADES = [(90, "S", "Hub legend material."), (80, "A", "Dialed. People want your parts list."),
                (65, "B", "Solid build. A few tweaks from greatness."), (50, "C", "It flies. It could fly better."),
                (25, "D", "Back to the bench with this one."), (0, "F", "Every builder has a pile of these. Rebuild!")]
REFLY_BELOW_SCORE = 80  # offer "fix it and fly again" under this score


def time_delay(seconds, skip=False):
    for _ in range(seconds):
        if not skip:
            time.sleep(0.5)
        print(".", end="", flush=True)


def said_yes(prompt):
    return input(prompt).strip().lower().startswith("y")


class DroneHubGame:
    # Color Constants for displaying text
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    RESET = "\033[0m"

    def __init__(self):
        # Game State Variables
        self.builder_name = ""
        self.current_room = "front_desk"
        self.visited = set()
        self.drone_size = None
        self.whoop_frame = None  # 65 or 75 when the player picks a whoop frame size up front
        self.flight_style = None
        self.budget = 0
        self.parts = {}
        self.extras = []
        self.soldered = False
        self.bench_risks = []  # (chance, story, why) for each bad bench answer
        self.bench_score = 0
        self.last_score = None  # set after a flight
        self.game_running = True
        # Skip delays when input is piped in (testing). The desktop app has no stdin at all.
        self.fast_mode = sys.stdin is not None and not sys.stdin.isatty()

        # Room Definitions & Exits. "shelves" = which part types are sold in that room.
        self.rooms = {
            "front_desk": {
                "name": "Fullerton Drone Hub Front Desk",
                "desc": "Neon FPV posters cover the walls and a whoop buzzes laps around the ceiling fan. "
                        "A work order clipboard sits on the counter.",
                "exits": {"east": "parts_wall"},
                "shelves": []
            },
            "parts_wall": {
                "name": "The Parts Wall",
                "desc": "A floor-to-ceiling pegboard of carbon fiber frames and bins of props in every color.",
                "exits": {"west": "front_desk", "north": "motor_shelf", "east": "electronics_bench"},
                "shelves": ["frame", "props"]
            },
            "motor_shelf": {
                "name": "Motor Shelf",
                "desc": "Rows of shiny brushless motors. A sign reads: 'CHECK YOUR KV. 6S ON A 4S MOTOR = SMOKE.'",
                "exits": {"south": "parts_wall"},
                "shelves": ["motors"]
            },
            "electronics_bench": {
                "name": "Electronics Bench",
                "desc": "Flight controllers, ESC stacks and receivers sit in anti-static bags under a magnifier lamp.",
                "exits": {"west": "parts_wall", "north": "video_lab", "east": "battery_cage"},
                "shelves": ["stack", "rx"]
            },
            "video_lab": {
                "name": "FPV Video Lab",
                "desc": "Two pairs of goggles on a test stand: one fuzzy ANALOG feed, one crisp DIGITAL feed.",
                "exits": {"south": "electronics_bench"},
                "shelves": ["video"]
            },
            "battery_cage": {
                "name": "LiPo Battery Cage",
                "desc": "A fireproof steel cage full of LiPo and Li-ion packs. Extras hang on hooks by the door.",
                "exits": {"west": "electronics_bench", "north": "solder_station"},
                "shelves": ["battery", "extras"]
            },
            "solder_station": {
                "name": "Solder Station",
                "desc": "The iron is hot and the fume extractor hums. The Hub Mentor leans on the bench.",
                "exits": {"south": "battery_cage", "east": "test_field"},
                "shelves": []
            },
            "test_field": {
                "name": "Hub Test Field",
                "desc": "Open grass behind the Hub with a gate course, a bando, and a long stretch of open sky.",
                "exits": {"west": "solder_station"},
                "shelves": []
            }
        }

    def say(self, text, seconds=0.0):
        """Prints a line, pausing afterwards unless fast mode is on."""
        print(text)
        if not self.fast_mode and seconds:
            time.sleep(seconds)

    def learn_line(self, text):
        print(f"    {self.CYAN}Learn: {text}{self.RESET}")

    # ------------------------------------------------------------------
    # INTRO
    # ------------------------------------------------------------------

    def login(self):
        print("Enter Builder Name: ")
        self.builder_name = input().strip()
        while not self.builder_name:
            print(f"{self.RED}The Hub needs a name for the work order. Type any name.{self.RESET}")
            self.builder_name = input().strip()
        print("Checking Hub membership card...", end=".")
        time_delay(2, self.fast_mode)
        print(f"\n{self.GREEN}Welcome to the Hub, {self.builder_name}!{self.RESET}")

    def print_briefing(self):
        briefing = [
            RULE,
            "                FULLERTON DRONE HUB  -  NEW WORK ORDER",
            RULE,
            "",
            f"Hey {self.builder_name}, grab a bench.",
            "",
            "Your job: build an FPV drone from a pile of parts to a finished, flying quad.",
            "The game walks you through it, so you don't need to know anything yet.",
            "",
            "  * Everything is typed. Plain words work: 5, race, east, 2, digital, sell.",
            "  * Type next any time and the game tells you what to do now.",
            "  * Type what is kv (or any word you don't know) and it explains it.",
            "  * Type help to see every command.",
            "",
            "Mistakes are fine. They're how you learn, and you can fix them and fly again.",
            RULE,
        ]
        for line in briefing:
            self.say(line, 0.2)
        print("\n[!] Press Enter to clock in.")
        input()

    # ------------------------------------------------------------------
    # BUILD MATH
    # ------------------------------------------------------------------

    def battery_grams(self, battery):
        grams_per = 0.019 if battery["chem"] == "Li-ion" else 0.027
        return round(battery["cells"] * battery["mah"] * grams_per, 1)

    def has_extra(self, key):
        return any(extra["key"] == key for extra in self.extras)

    def all_parts(self):
        return list(self.parts.values()) + self.extras

    def money_spent(self):
        return sum(p["price"] for p in self.all_parts())

    def has_every_part(self):
        return all(slot in self.parts for slot in REQUIRED_SLOTS)

    def voltage_scale(self, battery, motors):
        """Motors on fewer cells than they're rated for lose thrust."""
        return min(1.0, battery["cells"] / motors["cells"]) ** 1.5

    def calculate_stats(self):
        """Works out weight, thrust, thrust-to-weight and flight time from the parts."""
        size = DRONE_SIZES[self.drone_size]
        style = FLIGHT_STYLES[self.flight_style]
        motors, props, battery = self.parts["motors"], self.parts["props"], self.parts["battery"]
        cells = battery["cells"]

        weight = self.battery_grams(battery) + motors["g"] * 4
        weight += sum(p["g"] for slot, p in self.parts.items() if slot not in ("battery", "motors"))
        weight += sum(e["g"] for e in self.extras)

        thrust = 4 * motors["thrust"] * props["thrust"] * self.voltage_scale(battery, motors)
        flying_watts = weight * size["watts_per_gram"] * props["eff"] * style["power"]
        usable_wh = cells * 3.7 * battery["mah"] / 1000 * (0.85 if battery["chem"] == "Li-ion" else 0.75)
        peak_amps = flying_watts * 2.5 / (cells * 3.7)

        return {
            "weight": weight,
            "thrust": thrust,
            "twr": thrust / weight,
            "minutes": usable_wh / flying_watts * 60,
            "durability": self.parts["frame"]["dur"] + sum(e.get("dur", 0) for e in self.extras),
            "sag": peak_amps > battery["mah"] / 1000 * battery["c"],
            "image": max([self.parts["video"]["img"]] + [e.get("img", 0) for e in self.extras]),
        }

    def compatibility_problems(self):
        """Parts that don't match each other. Works on an unfinished build, so it can warn you as you shop."""
        parts = self.parts
        frame, props, motors = parts.get("frame"), parts.get("props"), parts.get("motors")
        stack, video, rx, battery = parts.get("stack"), parts.get("video"), parts.get("rx"), parts.get("battery")
        problems = []

        if battery and motors:
            cells, rated = battery["cells"], motors["cells"]
            if cells > rated:
                problems.append(Problem(
                    "FATAL", f"{cells}S battery on {rated}S-rated motors.",
                    f"KV x volts = RPM, so {cells}S spins these motors far faster than they were made for and "
                    f"they overheat. Fix: a {rated}S battery, or motors rated for {cells}S.",
                    "On the first punch-out the motors scream, smoke, and one stops dead.", 1))
            elif cells < rated:
                problems.append(Problem(
                    "WARN", f"{cells}S battery on {rated}S motors gives only "
                            f"{self.voltage_scale(battery, motors) * 100:.0f}% thrust.",
                    f"These motors need {rated}S to reach full speed. It flies, but feels weak. "
                    f"Fix: a {rated}S battery, if your flight controller can take it.", "", 0))
        if battery and stack and battery["cells"] > stack["max_cells"]:
            problems.append(Problem(
                "FATAL", f"{battery['cells']}S battery but the flight controller only handles {stack['max_cells']}S.",
                "Too much voltage destroys the ESC the moment you plug in. "
                f"Fix: a {stack['max_cells']}S battery, or a flight controller rated for {battery['cells']}S.",
                "You plug in the battery. POP. Magic smoke rises from the ESC.", 1))
        if props and frame and props["size"] != frame["prop"]:
            problems.append(Problem(
                "FATAL", f"Props are {self.prop_label(props['size'])} but the frame takes "
                         f"{self.prop_label(frame['prop'])} props.",
                f"The frame sets the prop size. Fix: buy {self.prop_label(frame['prop'])} props at the Parts Wall.",
                "The props grind into the frame on arm. It shudders and never lifts off.", 1))
        if video and stack and video["needs_vtx"] and not stack["has_vtx"]:
            problems.append(Problem(
                "FATAL", "Analog camera, but your flight controller has no VTX to transmit the video.",
                "A camera only makes the picture. A VTX sends it to your goggles. "
                "Fix: a flight controller with a VTX, or a digital system (it has its own).",
                "You put on your goggles... static. You can't fly what you can't see.", 1))
        if rx and stack and rx["onboard"] and not stack["has_rx"]:
            problems.append(Problem(
                "FATAL", "You're using the onboard receiver, but this flight controller doesn't have one.",
                "Without a receiver the drone can't hear your radio. "
                "Fix: buy a separate receiver, or a flight controller with one built in.",
                "The radio never connects. The quad just sits there blinking.", 1))
        if motors and stack and motors["amps"] > stack["amps"]:
            problems.append(Problem(
                "RISK", f"Motors pull ~{motors['amps']}A each but the ESC is rated for {stack['amps']}A.",
                "Asking an ESC for more amps than its rating overheats it at full throttle. "
                f"Fix: an ESC rated for {motors['amps']}A or more.",
                "Mid punch-out an ESC burns. The quad tumbles out of the sky!", 0.4))
        if battery and self.drone_size != W and battery["cells"] >= 5 and not self.has_extra("cap"):
            problems.append(Problem(
                "RISK", "6S with no low-ESR capacitor.",
                "Motors braking send voltage spikes through the power lines, and at 6S they can kill the ESC. "
                "Fix: add the $3 capacitor from the Battery Cage.",
                "A voltage spike fries the ESC mid-flight. Down she goes!", 0.15))
        return problems

    def find_problems(self, stats):
        """The Hub Mentor's full checklist: mismatched parts, plus how the finished build will perform."""
        style = FLIGHT_STYLES[self.flight_style]
        battery = self.parts["battery"]
        problems = self.compatibility_problems()

        if stats["twr"] < 1.5:
            problems.append(Problem(
                "FATAL", f"Thrust-to-weight is only {stats['twr']:.1f}:1. It can barely hover.",
                "The motors can't lift the weight with anything to spare. "
                "Fix: stronger motors, a lighter battery, or the right battery voltage.",
                "Full throttle... it lifts a few inches, wobbles, and sinks back to the grass.", 1))
        elif stats["twr"] < 3:
            problems.append(Problem(
                "WARN", f"Thrust-to-weight {stats['twr']:.1f}:1 is mushy.",
                "FPV quads want 4:1 or more to feel responsive. Fix: lose weight or get stronger motors.", "", 0))
        if stats["sag"]:
            problems.append(Problem(
                "WARN", f"That {battery['chem']} pack can't push enough amps for {style['name']}.",
                "When a battery can't supply the current, its voltage sags and you lose power. "
                "Fix: a LiPo with more mAh.", "", 0))
        if self.flight_style == "longrange" and self.drone_size != W and not self.has_extra("gps"):
            problems.append(Problem(
                "WARN", "Long range without GPS.",
                "If the radio link drops far away, GPS Rescue can fly it home. Fix: add the GPS module.", "", 0))
        if self.flight_style == "longrange" and self.drone_size == W:
            problems.append(Problem(
                "WARN", "A whoop for long range? It'll be 'long range'... across the parking lot.",
                "Tiny batteries and tiny radios don't go far. It's allowed, but a 7 inch is built for this.", "", 0))
        if stats["minutes"] < style["min_time"]:
            problems.append(Problem(
                "WARN", f"Only ~{stats['minutes']:.1f} min of flight time. {style['name']} wants "
                        f"{style['min_time']}+ min.",
                "Fix: a battery with more mAh, lighter parts, or more efficient props.", "", 0))
        return problems

    def print_problem(self, problem):
        color = {"FATAL": self.RED, "RISK": self.YELLOW, "WARN": self.CYAN}[problem.level]
        print(f"  {color}[{problem.level}]{self.RESET} {problem.message}")
        print(f"          Why: {problem.why}")

    # ------------------------------------------------------------------
    # DISPLAYS
    # ------------------------------------------------------------------

    def size_label(self):
        if self.drone_size == W and self.whoop_frame:
            return f"Tiny Whoop ({self.whoop_frame}mm)"
        return DRONE_SIZES[self.drone_size]["name"] if self.drone_size else "-"

    def prop_label(self, size):
        return f"{size}mm" if self.drone_size == W else f'{size}"'

    def print_room(self):
        room = self.rooms[self.current_room]
        print(f"\n--- {room['name']} ---")
        print(room["desc"])

    def arrive(self):
        """Everything you need when you walk into a room: what it is, a first-visit lesson, and the shelf."""
        self.print_room()
        if self.current_room not in self.visited:
            self.visited.add(self.current_room)
            self.learn_line(ROOM_LESSONS[self.current_room])
        if self.current_room == "front_desk" or self.rooms[self.current_room]["shelves"]:
            self.print_shelf()
        self.print_next_step()

    def next_step(self):
        """Works out the very next thing the player should do."""
        if not self.drone_size:
            return "type a drone size: 65mm, 75mm, 3, 5 or 7"
        if not self.flight_style:
            return "type a flight style: race, freestyle or long range"
        missing = [slot for slot in REQUIRED_SLOTS if slot not in self.parts]
        if missing:
            room_key = self.shop_for_slot(missing[0])
            if room_key == self.current_room:
                return f"buy {SLOT_PLAIN[missing[0]]}. Type a number from the shelf"
            return f"you still need {SLOT_PLAIN[missing[0]]}. Type: go {ROOM_NICKNAMES[room_key][0]}"
        if not self.soldered:
            if self.current_room == "solder_station":
                return "type inspect to have the Mentor check it, then type solder"
            return "you have every part! Type: go solder station"
        if self.current_room != "test_field":
            return "it's built! Type: go test field"
        return "type fly"

    def print_next_step(self):
        print(f"    {self.GREEN}Next: {self.next_step()}{self.RESET}")

    def print_build(self):
        """Prints the build sheet: parts, budget and flight numbers."""
        print("\n===================== BUILD SHEET =====================")
        if not self.drone_size:
            print(" No work order yet. Type a size at the Front Desk.")
            print("=======================================================")
            return
        print(f" DRONE SIZE   : {self.size_label()}")
        print(f" FLIGHT STYLE : {FLIGHT_STYLES[self.flight_style]['name'] if self.flight_style else '(not picked)'}")
        print(f" BUDGET LEFT  : ${self.budget}  (spent ${self.money_spent()})")
        print("-------------------------------------------------------")
        for slot in REQUIRED_SLOTS:
            name = f"{self.parts[slot]['name']}  (${self.parts[slot]['price']})" if slot in self.parts \
                else f"{self.RED}--- missing ---{self.RESET}"
            print(f" {SLOT_NAMES[slot]:<24}: {name}")
        extras = ", ".join(f"{e['name']}  (${e['price']})" for e in self.extras)
        print(f" {'Extras':<24}: {extras or 'none'}")
        if self.owned_parts():
            print(" Need money back? Type sell to see what you can return.")
        print("-------------------------------------------------------")
        if self.has_every_part() and self.flight_style:
            stats = self.calculate_stats()
            print(f" ALL-UP WEIGHT : {stats['weight']:.0f}g")
            print(f" TOTAL THRUST  : {stats['thrust']:.0f}g   (thrust-to-weight {stats['twr']:.1f}:1)")
            print(f" FLIGHT TIME   : ~{stats['minutes']:.1f} min of {FLIGHT_STYLES[self.flight_style]['name']} flying")
            print(f" DURABILITY    : {stats['durability']}/6")
            print(f" VIDEO         : {self.parts['video']['kind'].upper()}")
            print(f" SOLDERED      : {'YES' if self.soldered else 'NO'}")
        else:
            print(" Buy every part to see weight, thrust and flight time.")
        if self.flight_style:
            print(f" SCORED ON     : {STYLE_CHOICES[self.flight_style][1]}")
        print("=======================================================")

    def print_doors(self):
        print(f"\n[+] Doorways from the {self.rooms[self.current_room]['name']}:")
        for direction, room_key in self.rooms[self.current_room]["exits"].items():
            print(f"  [{direction.upper():<5}] --> {self.rooms[room_key]['name']}")

    def shelf_items(self):
        """Returns a numbered list of (slot, part) sold in this room that fit the drone size."""
        items = []
        for slot in self.rooms[self.current_room]["shelves"]:
            for p in CATALOG[slot]:
                if self.drone_size not in p["cls"]:
                    continue
                # A whoop with a chosen frame size only sees the frames and props that fit it
                if self.whoop_frame:
                    prop_mm = WHOOP_PROP_MM[self.whoop_frame]
                    if (slot == "frame" and p["prop"] != prop_mm) or (slot == "props" and p["size"] != prop_mm):
                        continue
                items.append((slot, p))
        return items

    def print_work_order_choices(self):
        print("\n[+] The work order asks for two things:")
        print("  DRONE SIZE (type one):")
        print(f"    65mm or 75mm  Tiny Whoop, ${DRONE_SIZES[W]['budget']} budget. {SIZE_CHOICES[W]}")
        for word, size in (("3", T), ("5", F), ("7", S)):
            print(f"    {word:<13} {DRONE_SIZES[size]['name']}, ${DRONE_SIZES[size]['budget']} budget. {SIZE_CHOICES[size]}")
        print("  FLIGHT STYLE (type one):")
        for word, key in (("race", "race"), ("freestyle", "freestyle"), ("long range", "longrange")):
            print(f"    {word:<13} {STYLE_CHOICES[key][0]} Scored on: {STYLE_CHOICES[key][1]}.")

    def print_shelf(self):
        if self.current_room == "front_desk":
            self.print_work_order_choices()
            return
        if not self.rooms[self.current_room]["shelves"]:
            print("\n[-] Nothing for sale in this room. Type map to find the shops.")
            return
        print(f"\n[+] Parts that fit a {self.size_label()}   (budget left: ${self.budget})")
        style_name = FLIGHT_STYLES[self.flight_style]["name"]
        last_slot = None
        for number, (slot, p) in enumerate(self.shelf_items(), 1):
            if slot != last_slot:
                print(f"  --- {SLOT_NAMES[slot].upper()} ---")
                last_slot = slot
            grams = self.battery_grams(p) if slot == "battery" else p["g"] * (4 if slot == "motors" else 1)
            owned = p in self.extras or self.parts.get(slot) is p
            tag = f" {self.GREEN}<- in your build{self.RESET}" if owned else ""
            good_for = f"  {self.YELLOW}(good for {style_name}){self.RESET}" if p["bonus"].get(self.flight_style) else ""
            print(f"  [{number:>2}] {p['name']}  ${p['price']}  {grams:g}g{good_for}{tag}")
            print(f"        {p['desc']}")
        print(f"\n  {self.CYAN}To buy: type the part's number (example: 1), or a word from its name.{self.RESET}")

    def print_tip(self):
        print(f"\n[TIP] {ROOM_LESSONS[self.current_room]}")

    def print_map(self):
        labels = {"motor_shelf": "MOTOR SHELF", "video_lab": "VIDEO LAB", "solder_station": "SOLDER STATION",
                  "test_field": "TEST FIELD", "front_desk": "FRONT DESK", "parts_wall": "PARTS WALL",
                  "electronics_bench": "ELECTRONICS", "battery_cage": "BATTERY CAGE"}
        lines = [
            "                MOTOR SHELF      VIDEO LAB    SOLDER STATION --- TEST FIELD",
            "                     |               |               |",
            "  FRONT DESK --- PARTS WALL --- ELECTRONICS --- BATTERY CAGE",
        ]
        here = labels[self.current_room]
        print("\n======================= HUB MAP =======================")
        for line in lines:
            print(line.replace(here, f"{self.GREEN}{here}{self.RESET}"))
        print("=======================================================")
        print(f" You are here: {self.GREEN}{self.rooms[self.current_room]['name']}{self.RESET}")
        print(" Walk with: east / west / north / south, or go <room name> (example: go solder station)")

    def print_help(self):
        print("\n========================= COMMANDS =========================")
        print(" Stuck?      : next  -  what to do right now")
        print(" Learning    : what is kv  -  explains any word (type learn for the list)")
        print("               tip  -  the lesson for this room")
        print(" Walking     : east, west, north, south  (or e / w / n / s)")
        print("               go <room>  -  example: go battery cage")
        print("               map, doors")
        print(" Work order  : at the Front Desk type a size (65mm, 75mm, 3, 5, 7)")
        print("               and a style (race, freestyle, long range)")
        print(" Shopping    : look  -  see the shelf in this room")
        print("               2  or  digital  or  buy reinforced frame  -  buy a part")
        print("               sell  -  list your parts and get your money back")
        print("               sell frame  /  sell video  -  put a part back")
        print("               build  -  your parts, weight, thrust and flight time")
        print(" Bench       : inspect  -  the Mentor checks your build")
        print("               solder  -  answer the bench questions")
        print(" Field       : fly  -  maiden flight and score")
        print("               quit")
        print("============================================================")

    # ------------------------------------------------------------------
    # LEARNING
    # ------------------------------------------------------------------

    def part_lesson(self, slot, p):
        """One line explaining what the part you just bought really means."""
        if slot == "frame":
            return f"This frame takes {self.prop_label(p['prop'])} props and rates {p['dur']}/5 for toughness."
        if slot == "props":
            if p["thrust"] == 1.0 and p["eff"] == 1.0:
                return "The standard choice for this size: balanced thrust and power draw."
            return (f"Compared to a standard prop: {(p['thrust'] - 1) * 100:+.0f}% thrust, "
                    f"{(p['eff'] - 1) * 100:+.0f}% power draw. More grip costs flight time.")
        if slot == "motors":
            size = re.match(r"(\d{2})(\d{2}(?:\.\d)?)", p["name"])
            kv = int(re.search(r"(\d+)KV", p["name"]).group(1))
            volts = p["cells"] * 3.7
            return (f"{size.group(0)} means a stator {int(size.group(1))}mm wide and {float(size.group(2)):g}mm tall. "
                    f"{kv}KV x {volts:.1f}V ({p['cells']}S) = about {kv * volts:,.0f} RPM with no load. "
                    f"Each motor pushes up to {p['thrust']}g, so four make {p['thrust'] * 4}g.")
        if slot == "stack":
            built_in = [word for word, has in (("an ELRS receiver", p["has_rx"]), ("an analog VTX", p["has_vtx"])) if has]
            extra = f" Built in: {' and '.join(built_in)}." if built_in else ""
            return f"Handles batteries up to {p['max_cells']}S and {p['amps']}A per motor.{extra}"
        if slot == "rx":
            if p["onboard"]:
                return "Uses the receiver on the flight controller, so it adds no weight or cost."
            return f"Control link range {p['range']}/9. Your radio has to use the same system."
        if slot == "video":
            return f"Latency {p['lat']}ms, picture {p['img']}/10, range {p['range']}/10. Lower latency feels more connected."
        if slot == "battery":
            volts = p["cells"] * 3.7
            note = " Li-ion stores lots of energy but sags under hard flying." if p["chem"] == "Li-ion" else ""
            return (f"{p['cells']}S = {volts:.1f}V. {volts:.1f}V x {p['mah'] / 1000:g}Ah = {volts * p['mah'] / 1000:.1f}Wh "
                    f"of energy, weighing {self.battery_grams(p):g}g.{note}")
        return p["desc"]

    def learn(self, term):
        """Explains a word, or lists every word the glossary knows."""
        if not term:
            print("\n[+] Type what is and any of these words:")
            print(textwrap.fill(", ".join(glossary_terms()), width=70, initial_indent="    ", subsequent_indent="    "))
            return
        found = lookup_term(term)
        if not found:
            guess = suggest_term(term)
            found = lookup_term(guess) if guess else None
        if found:
            print(f"\n[LEARN] {found[0][0].upper()}: {found[1]}")
        else:
            print(f"\n[-] '{term}' isn't in the Hub's glossary yet. Type learn to see the words it knows.")

    # ------------------------------------------------------------------
    # WORK ORDER
    # ------------------------------------------------------------------

    def pick_size(self, choice):
        if self.current_room != "front_desk":
            print("\n[-] The work order is at the Front Desk. Type: go front desk")
            return
        picked = parse_size(choice)
        if not picked:
            print("\n[-] Pick one: 65mm, 75mm (Tiny Whoops), 3, 5 or 7")
            return
        if picked == (self.drone_size, self.whoop_frame):
            print(f"\n[-] Your work order already says {self.size_label()}.")
            return
        if self.parts or self.extras:
            if not said_yes("\nChanging size puts all your parts back on the shelf. Are you sure? (y/n) "):
                return
        self.drone_size, self.whoop_frame = picked
        self.parts = {}
        self.extras = []
        self.soldered = False
        self.budget = DRONE_SIZES[self.drone_size]["budget"]
        print(f"\n[+] Work order: {self.size_label()}. The Hub gives you a ${self.budget} parts budget.")
        if self.drone_size == W and not self.whoop_frame:
            print("    Whoops come in 65mm (tight, quick) or 75mm (more thrust). Type 65mm or 75mm now,")
            print("    or choose when you buy a frame at the Parts Wall.")
        self.print_next_step()

    def pick_style(self, choice):
        if self.current_room != "front_desk":
            print("\n[-] The work order is at the Front Desk. Type: go front desk")
            return
        style = parse_style(choice)
        if not style:
            print("\n[-] Pick one: race, freestyle or long range")
            return
        self.flight_style = style
        about, scored_on = STYLE_CHOICES[style]
        print(f"\n[+] Flight style: {FLIGHT_STYLES[style]['name']}. {about}")
        self.learn_line(f"This style scores {scored_on}. Parts that suit it say so on the shelf.")
        self.print_next_step()

    # ------------------------------------------------------------------
    # SHOPPING
    # ------------------------------------------------------------------

    def match_shelf(self, text):
        """Every shelf part whose name contains all the typed words: 'digital', 'dji', '6s 1300', 'crossfire'.
        Returns [(shelf number, slot, part)]. A typed full part name wins over partial matches."""
        if not (self.drone_size and self.rooms[self.current_room]["shelves"]):
            return []
        words = [w for w in clean_words(text).split() if w not in FILLER_WORDS | BUY_WORDS | SHOP_FILLER]
        if not words:
            return []
        matches = []
        for n, (slot, p) in enumerate(self.shelf_items(), 1):
            haystack = clean_words(p["name"] + " " + SLOT_NAMES[slot])
            if all(word_in(w, haystack) for w in words):
                matches.append((n, slot, p))
        exact = [m for m in matches if clean_words(m[2]["name"]) == " ".join(words)]
        return exact if len(exact) == 1 else matches

    def find_shelf_item(self, text):
        """Finds a part on this room's shelf by its number ("2") or by words in its name ("reinforced frame")."""
        if not self.rooms[self.current_room]["shelves"]:
            print("\n[-] Nothing is sold in this room. Type map to find the shops.")
            return None
        if not self.drone_size:
            print("\n[-] The clerk says: 'Pick a drone size at the Front Desk first so I know what fits.'")
            return None
        items = self.shelf_items()
        if not text:
            print("\n[-] Which part? Type its number from the shelf (type look to see it).")
            return None
        number = re.fullmatch(r"(?:part|item|number|no|num)?\s*(\d+)", text)
        if number and 1 <= int(number.group(1)) <= len(items):
            return items[int(number.group(1)) - 1]
        # A big number like "0802" may be part of a name, so only complain if nothing matches by name
        if number and not any(number.group(1) in p["name"] for _, p in items):
            print(f"\n[-] Pick a number from 1 to {len(items)}. Type look to see the shelf.")
            return None
        matches = self.match_shelf(text)
        if len(matches) == 1:
            return matches[0][1], matches[0][2]
        if matches:
            print(f"\n[?] More than one part matches '{text}'. Type the number you want:")
            for n, slot, p in matches:
                print(f"  [{n:>2}] {p['name']}  ${p['price']}")
            return None
        print(f"\n[-] No part like '{text}' on this shelf. Type look to see what's here.")
        return None

    def buy(self, text):
        found = self.find_shelf_item(text)
        if not found:
            return
        slot, p = found
        known_problems = {problem.message for problem in self.compatibility_problems()}

        if slot == "extras":
            if p in self.extras:
                self.remove_part(slot, p)
                return
            if p["price"] > self.budget:
                self.cant_afford(p["price"], self.budget)
                return
            self.extras.append(p)
            self.budget -= p["price"]
        else:
            if self.parts.get(slot) is p:
                print("\n[-] That one's already in your build.")
                return
            refund = self.parts[slot]["price"] if slot in self.parts else 0
            if p["price"] > self.budget + refund:
                self.cant_afford(p["price"], self.budget + refund)
                return
            if refund:
                print(f"[~] Returned {self.parts[slot]['name']} (+${refund}).")
            self.parts[slot] = p
            self.budget += refund - p["price"]

        self.mark_changed()
        print(f"\n[+] Added to your build: {p['name']} (-${p['price']}). Budget left: ${self.budget}")
        self.learn_line(self.part_lesson(slot, p))
        # Warn right away if this part doesn't match what you already have
        for problem in self.compatibility_problems():
            if problem.message not in known_problems:
                self.print_problem(problem)
        still_needed = self.cheapest_parts_left()
        if still_needed > self.budget:
            print(f"{self.YELLOW}[!] Heads up: the parts you still need cost at least ${still_needed}, and you have "
                  f"${self.budget}. Type sell to see what you can return.{self.RESET}")
        self.print_next_step()

    def mark_changed(self):
        if self.soldered:
            print("[!] You changed a part, so you'll need to solder the build again.")
            self.soldered = False

    def owned_parts(self):
        """Everything in the build as [(slot, part)], most expensive first."""
        owned = list(self.parts.items()) + [("extras", e) for e in self.extras]
        return sorted(owned, key=lambda item: -item[1]["price"])

    def sell_word(self, slot, p):
        """The shortest thing the player can type to sell this part."""
        return p["name"].split("(")[0].strip().lower() if slot == "extras" else SELL_SLOT_LABELS[slot]

    def print_parts_for_sale(self):
        print(f"    You get every dollar back. Budget left: ${self.budget}")
        for slot, p in self.owned_parts():
            print(f"      ${p['price']:<4} {p['name']:<52} type: sell {self.sell_word(slot, p)}")

    def cheapest_parts_left(self):
        """What the missing required parts would cost at the very least."""
        total = 0
        for slot in REQUIRED_SLOTS:
            if slot in self.parts:
                continue
            fits = [p for p in CATALOG[slot] if self.drone_size in p["cls"]]
            if slot == "rx" and "stack" in self.parts and not self.parts["stack"]["has_rx"]:
                fits = [p for p in fits if not p["onboard"]]
            total += min(p["price"] for p in fits)
        return total

    def cant_afford(self, price, money):
        print(f"\n[X] Can't afford it. It costs ${price} and you have ${money}, so you're ${price - money} short.")
        if self.owned_parts():
            print("    Sell a part to get the money back:")
            self.print_parts_for_sale()

    def sell(self, text):
        """Returns a part to the shelf: 'sell frame', 'return battery', 'sell 3', 'sell action camera'."""
        owned = self.owned_parts()
        if not owned:
            print("\n[-] Nothing to sell yet. Your build is empty.")
            return
        if not text:
            print("\n[+] Parts you can return to the shelf:")
            self.print_parts_for_sale()
            return

        matches = []
        words = [w for w in clean_words(text).split() if w not in FILLER_WORDS | SHOP_FILLER]
        if text.isdigit() and len(text) <= 2:
            # A number means that part's number on this room's shelf
            shelf = self.shelf_items() if self.drone_size and self.rooms[self.current_room]["shelves"] else []
            if 1 <= int(text) <= len(shelf):
                matches = [item for item in owned if item[1] is shelf[int(text) - 1][1]]
        elif words:
            # Words from the part's own name come first, so "sell action camera" can't return the video system
            matches = [item for item in owned if all(word_in(w, clean_words(item[1]["name"])) for w in words)]
            exact = [item for item in matches if clean_words(item[1]["name"]) == clean_words(text)]
            matches = exact or matches
        if len(matches) != 1 and not text.isdigit():
            by_slot = [item for item in owned for word, slot in SELL_SLOT_WORDS.items()
                       if item[0] == slot and re.search(rf"\b{word}\b", text)]
            matches = by_slot or matches

        if len(matches) > 1:
            print(f"\n[?] More than one part in your build matches '{text}'. Which one?")
            self.print_parts_for_sale()
        elif not matches:
            print(f"\n[-] '{text}' isn't in your build. Parts you can return:")
            self.print_parts_for_sale()
        else:
            self.remove_part(*matches[0])

    def remove_part(self, slot, part):
        if slot == "extras":
            self.extras.remove(part)
        else:
            del self.parts[slot]
        self.budget += part["price"]
        print(f"\n[-] Returned to the shelf: {part['name']} (+${part['price']}). Budget left: ${self.budget}")
        self.mark_changed()
        self.print_next_step()

    def shop_for_slot(self, slot):
        return next(key for key, room in self.rooms.items() if slot in room["shelves"])

    # ------------------------------------------------------------------
    # WALKING
    # ------------------------------------------------------------------

    def find_room(self, text):
        """Matches a typed place ('solder station', 'battery', 'the field') to a room."""
        text = " ".join(w for w in text.split() if w not in FILLER_WORDS)
        if not text:
            return None
        for room_key, names in ROOM_NICKNAMES.items():
            if text == self.rooms[room_key]["name"].lower() or text in names:
                return room_key
        for room_key, names in ROOM_NICKNAMES.items():
            if any(name in text for name in names):
                return room_key
        return None

    def route_to(self, target):
        """Shortest list of directions from here to the target room (breadth-first search)."""
        paths = {self.current_room: []}
        queue = [self.current_room]
        while queue:
            room_key = queue.pop(0)
            for direction, next_room in self.rooms[room_key]["exits"].items():
                if next_room not in paths:
                    paths[next_room] = paths[room_key] + [direction]
                    queue.append(next_room)
        return paths.get(target)

    def move(self, direction):
        """Walks one doorway. Returns False if something blocks the way."""
        room = self.rooms[self.current_room]
        if direction not in room["exits"]:
            print(f"\n[-] There's no doorway leading '{direction}' from here. Type doors to see them, or map.")
            return False
        next_room = room["exits"][direction]

        if self.current_room == "front_desk" and not (self.drone_size and self.flight_style):
            print(f"\n[X] The clerk stops you: 'Fill out the work order first!'")
            self.print_next_step()
            return False

        if next_room == "test_field" and not self.soldered:
            print("\n[X] You can't fly a box of parts! Solder your build first.")
            self.print_next_step()
            return False

        self.current_room = next_room
        print(f"\n[>] Walking {direction.upper()} to {self.rooms[self.current_room]['name']}.")
        return True

    def go(self, target):
        """Moves by direction ('east') or walks the whole way to a room by name ('solder station')."""
        if not target:
            print("\n[-] Go where? Try: east, north, or a room name like go battery cage.")
            return
        start = self.current_room
        if target in DIRECTION_WORDS.values():
            self.move(target)
        else:
            room_key = self.find_room(target)
            if not room_key and self.match_shelf(target):
                self.buy(target)  # "go digital" in the Video Lab means "I'll go with digital"
                return
            if not room_key:
                print(f"\n[-] I don't know a place called '{target}'. Type map to see the Hub.")
                return
            if room_key == self.current_room:
                print(f"\n[-] You're already at the {self.rooms[room_key]['name']}.")
                return
            for direction in self.route_to(room_key):
                if not self.move(direction):
                    break
        if self.current_room != start:
            self.arrive()

    # ------------------------------------------------------------------
    # THE BENCH
    # ------------------------------------------------------------------

    def inspect(self):
        if self.current_room != "solder_station":
            self.print_build()
            print("[i] For the Hub Mentor's full inspection, type: go solder station")
            return
        missing = [SLOT_NAMES[s] for s in REQUIRED_SLOTS if s not in self.parts]
        if missing:
            print(f"\n[-] Mentor: \"You're still missing: {', '.join(missing)}.\"")
            self.print_next_step()
            return
        problems = self.find_problems(self.calculate_stats())
        print("\n[+] The Hub Mentor picks up your parts and turns them over slowly", end="")
        time_delay(4, self.fast_mode)
        print()
        if not problems:
            print(f"{self.GREEN}Mentor: \"Clean build. Nothing I'd change. Go heat up the iron.\"{self.RESET}")
            return
        for problem in problems:
            self.print_problem(problem)
        if any(problem.level == "FATAL" for problem in problems):
            print(f"{self.RED}Mentor: \"Those FATAL ones will end your day before it starts. "
                  f"Type sell to swap parts.\"{self.RESET}")
        else:
            print("Mentor: \"It'll fly. Whether it flies WELL is up to you.\"")

    def solder(self):
        if self.current_room != "solder_station":
            print("\n[-] You need the Solder Station for that. Type: go solder station")
            return
        missing = [SLOT_NAMES[s] for s in REQUIRED_SLOTS if s not in self.parts]
        if missing:
            print(f"\n[-] You can't solder yet. Missing: {', '.join(missing)}.")
            self.print_next_step()
            return
        if self.soldered and not self.bench_risks:
            print("\n[-] It's already soldered, and clean.")
            self.print_next_step()
            return

        print("\n[+] Heating the iron", end="")
        time_delay(4, self.fast_mode)
        print("\n[+] Answer each bench step. Type a number, a letter, or words from the answer.")
        pool = [q for q in BENCH_QUESTIONS if self.drone_size in q["cls"]]
        self.bench_risks = []
        self.bench_score = 0
        for step, question in enumerate(random.sample(pool, 5), 1):
            self.ask_bench_question(step, question)
        self.soldered = True
        print(f"\n[+!!] BUILD COMPLETE. Clean bench steps: {self.bench_score:g}/5.")
        if self.bench_risks:
            print(f"{self.YELLOW}[!] {len(self.bench_risks)} shaky step(s) are now hidden in your build and could "
                  f"strike in flight. Type solder to redo the bench, or fly and risk it.{self.RESET}")
        self.print_next_step()

    def ask_bench_question(self, step, question):
        answers = question["a"][:]
        random.shuffle(answers)
        print(f"\nBENCH STEP {step}: {question['q']}")
        for number, (text, _, _) in enumerate(answers, 1):
            print(f"  [{number}] {text}")
        choice = parse_answer(input("[Solder-Bench] Answer > "), answers)
        while choice is None:
            print(f"  Type the number of your answer (1-{len(answers)}), or a word from it.")
            choice = parse_answer(input("[Solder-Bench] Answer > "), answers)
        _, verdict, risk = answers[choice - 1]
        best = next(text for text, grade, _ in question["a"] if grade == "good")
        if verdict == "good":
            self.bench_score += 1
            print(f"{self.GREEN}  Right. That's how the pros do it.{self.RESET}")
        elif verdict == "ok":
            self.bench_score += 0.5
            print(f"{self.YELLOW}  That works, but the best way is: {best}{self.RESET}")
        else:
            print(f"{self.RED}  Not quite. The best way is: {best}{self.RESET}")
            self.bench_risks.append((risk[0], risk[1], question["why"]))
        self.learn_line(question["why"])

    # ------------------------------------------------------------------
    # THE MAIDEN FLIGHT
    # ------------------------------------------------------------------

    def fly(self):
        if self.current_room != "test_field":
            print("\n[-] No flying inside the Hub! Type: go test field")
            return
        if not self.soldered:
            print("\n[X] You changed a part, so it needs soldering first.")
            self.print_next_step()
            return
        stats = self.calculate_stats()
        problems = self.find_problems(stats)
        places = {"race": "the gate course", "freestyle": "the old parking structure bando",
                  "longrange": "the open fields east of Fullerton"}
        if self.drone_size == W:
            places = {"race": "the whoop track in the Hub lobby", "freestyle": "the Hub's obstacle room",
                      "longrange": "the Hub's back lot"}

        print(f"\n{RULE}")
        print(f"            MAIDEN FLIGHT  -  {FLIGHT_STYLES[self.flight_style]['name'].upper()}")
        print(RULE)
        self.say(f"You carry your quad out to {places[self.flight_style]}.", 1.0)
        print("Goggles on. Battery strapped. You flip the arm switch", end="")
        time_delay(5, self.fast_mode)
        print()

        fatal = [problem for problem in problems if problem.level == "FATAL"]
        if fatal:
            self.say(f"\n[X] {self.RED}{fatal[0].story}{self.RESET}", 1.0)
            self.say("[X] The Hub crew winces. DID NOT FLY.", 1.0)
            for problem in fatal:
                self.print_problem(problem)
            self.show_score(stats, "dnf")
            return

        # Roll the dice on each risk in the build: a mismatched part or a shaky bench step
        risks = [(p.chance, p.story, p.why) for p in problems if p.level == "RISK"] + self.bench_risks
        random.shuffle(risks)
        incident = next(((story, why) for chance, story, why in risks if random.random() < chance), None)

        self.say(f"{self.GREEN}[+] Motors spin up. It lifts off clean!{self.RESET}", 1.0)
        broken_arm = False
        if self.flight_style == "race":
            self.fly_race(stats, incident)
        elif self.flight_style == "freestyle":
            broken_arm = self.fly_freestyle(stats, incident)
        else:
            incident = self.fly_long_range(stats, incident)

        if incident:
            self.learn_line(f"Why that happened: {incident[1]}")
            if self.has_extra("buzzer"):
                self.say("The buzzer screams. You find it in the grass in 2 minutes.", 1.0)
            self.show_score(stats, "incident", broken_arm)
        else:
            self.say(f"{self.GREEN}[+!!] Landed. Maiden flight complete!{self.RESET}", 1.0)
            self.show_score(stats, "clean", broken_arm)

    def fly_race(self, stats, incident):
        size = DRONE_SIZES[self.drone_size]
        lap_time = size["lap_base"] * (8 / max(stats["twr"], 1)) ** 0.3 * (1 + self.parts["video"]["lat"] / 200)
        if stats["sag"]:
            lap_time *= 1.12
        for lap in range(1, 4):
            if incident and lap == 2:
                self.say(f"Lap {lap}: {self.RED}{incident[0]}{self.RESET}", 1.0)
                return
            this_lap = lap_time * random.uniform(0.96, 1.04)
            clean = "  - clean through every gate!" if this_lap < lap_time else ""
            self.say(f"Lap {lap}: {this_lap:.2f} seconds{clean}", 1.0)

    def fly_freestyle(self, stats, incident):
        """Returns True if a crash broke an arm."""
        tricks = ["a smooth split-S", "a power loop over the light pole", "a matty flip",
                  "an inverted yaw spin", "a dive down the stairwell", "a gap through the railing"]
        if stats["twr"] < 4:
            tricks = tricks[:2]
            self.say("It feels sluggish. You stick to the easy tricks.", 1.0)
        random.shuffle(tricks)
        for number, trick in enumerate(tricks[:4]):
            if incident and number == 2:
                self.say(f"Going for {trick}... {self.RED}{incident[0]}{self.RESET}", 1.0)
                return False
            self.say(f"You throw {trick}.", 1.0)
        broken_arm = False
        if not incident and random.random() < 0.35:
            self.say("You clip a pillar and tumble!", 1.0)
            if stats["durability"] >= 4:
                self.say("The frame holds. Flip-over mode, back in the air.", 1.0)
            else:
                self.say(f"{self.YELLOW}Cracked arm. Session over early.{self.RESET}", 1.0)
                broken_arm = True
        hub_post = "  - straight to the Hub Instagram!" if stats["image"] >= 8 else ""
        self.say(f"Footage quality: {stats['image']}/10{hub_post}", 1.0)
        return broken_arm

    def fly_long_range(self, stats, incident):
        """Returns the incident, or None if GPS Rescue saved the flight."""
        size = DRONE_SIZES[self.drone_size]
        link_km = min(self.parts["video"]["range"] * 0.6, self.parts["rx"]["range"] * 0.7)
        if self.drone_size == W:
            link_km = min(link_km, 0.15)
        battery_km = size["speed"] * (stats["minutes"] / 60) / 2 * 0.8
        self.say(f"You cruise out at about {size['speed']} km/h...", 1.0)
        if incident:
            self.say(f"{self.RED}{incident[0]}{self.RESET}", 1.0)
            # GPS Rescue can only save a lost radio link, not a hardware failure
            link_problem = any(word in incident[0].lower() for word in ["failsafe", "link", "signal"])
            if not (self.has_extra("gps") and link_problem):
                return incident
            self.say(f"{self.GREEN}GPS Rescue kicks in and flies it home!{self.RESET}", 1.0)
        if link_km < battery_km:
            self.say(f"At {link_km:.1f} km your video starts breaking up. You turn back.", 1.0)
        else:
            self.say(f"At {battery_km:.1f} km the battery hits half. Time to head home.", 1.0)
        self.say("You land with a smile and a warm pack.", 1.0)
        return None

    # ------------------------------------------------------------------
    # SCORING
    # ------------------------------------------------------------------

    def score_rows(self, stats, broken_arm):
        """Returns [(label, points, most points possible, tip on how to get more)]."""
        size = DRONE_SIZES[self.drone_size]
        video, rx = self.parts["video"], self.parts["rx"]
        more_time = "A battery with more mAh, lighter parts or efficient props add flight time."
        if self.flight_style == "race":
            rows = [("Thrust-to-weight", min(stats["twr"] / 12, 1) * 30, 30, "Lighter parts or stronger motors raise TWR."),
                    ("Lightness", min(size["target_g"] / stats["weight"], 1.15) / 1.15 * 15, 15,
                     "Shed grams: a race frame, a smaller battery, no action cam."),
                    ("Video latency", 15 if video["lat"] <= 6 else 7, 15, "Analog and HDZero have the lowest latency."),
                    ("Flight time", min(stats["minutes"] / 2.5, 1) * 15, 15, more_time)]
        elif self.flight_style == "freestyle":
            twr = stats["twr"]
            rows = [("Punch (6-14 TWR ideal)", 25 if 6 <= twr <= 14 else 20 if twr > 14 else twr / 6 * 25, 25,
                     "Aim for a thrust-to-weight between 6:1 and 14:1."),
                    ("Durability", min(stats["durability"] / 6, 1) * 15, 15,
                     "A freestyle frame with thick arms or a TPU armor kit survives crashes."),
                    ("Footage", stats["image"] / 10 * 20, 20, "Digital video or an action camera makes better footage."),
                    ("Flight time", min(stats["minutes"] / 3.5, 1) * 15, 15, more_time)]
        else:
            rows = [("Flight time", min(stats["minutes"] / size["lr_minutes"], 1) * 30, 30,
                     "Long range lives on flight time: try a Li-ion pack and efficient props."),
                    ("Video range", video["range"] / 9 * 15, 15, "DJI O4 Pro has the longest video range."),
                    ("Control link range", rx["range"] / 9 * 15, 15, "ELRS 900MHz or Crossfire reach farthest."),
                    ("GPS", 8 if self.has_extra("gps") else 0, 8, "A GPS module can fly it home if the link drops."),
                    ("Thrust reserve", 5 if stats["twr"] >= 3 else -10, 5, "Keep thrust-to-weight at 3:1 or more.")]
        if stats["sag"]:
            rows.append(("Battery sag", -15, 0, "This battery can't deliver the amps. Try a LiPo with more mAh."))
        fit = min(15, sum(p["bonus"].get(self.flight_style, 0) for p in self.all_parts()))
        rows.append(("Parts that fit the style", fit, 15, "Buy parts the shelf marks as good for your flight style."))
        rows.append(("Leftover budget", min(10, self.budget // 10), 10, "Money you don't spend scores points too."))
        rows.append(("Clean bench work", self.bench_score, 5, "Every right bench answer counts. Type solder to redo them."))
        if broken_arm:
            rows.append(("Broken arm", -5, 0, "A tougher frame survives that crash."))
        return rows

    def show_score(self, stats, outcome, broken_arm=False):
        rows = self.score_rows(stats, broken_arm)
        score = max(0, min(100, sum(row[1] for row in rows)))
        display = [(label, points) for label, points, _, _ in rows]
        if outcome == "incident":
            display.append(("Crash on the maiden (half)", -score / 2))
            score /= 2
        elif outcome == "dnf":
            display.append(("Did not fly", -(score - min(score, 5))))
            score = min(score, 5)
        score = round(score)
        letter, comment = next((grade, line) for cutoff, grade, line in SCORE_GRADES if score >= cutoff)

        print(f"\n{RULE}")
        print("                         HUB SCORECARD")
        print(RULE)
        for label, points in display:
            color = self.GREEN if points > 0 else self.RED if points < 0 else ""
            print(f"  {label:<30}{color}{points:+.0f}{self.RESET}")
        print("-" * 70)
        print(f"  Your build score is: {score}/100   GRADE: {letter}")
        print(f"  {comment}")

        # The three biggest places to gain points
        gaps = sorted(rows, key=lambda row: row[1] - row[2])[:3]
        gaps = [row for row in gaps if row[2] - row[1] >= 1]
        if gaps or outcome != "clean":
            print("\n  HOW TO SCORE HIGHER:")
            if outcome == "dnf":
                print(f"    {self.CYAN}First fix the FATAL problem above. It scores 5 at most until it flies.{self.RESET}")
            elif outcome == "incident":
                print(f"    {self.CYAN}Fix what caused the crash. A crash cuts your score in half.{self.RESET}")
            for label, points, most, tip in gaps:
                print(f"    {self.CYAN}{label} (+{most - points:.0f} possible): {tip}{self.RESET}")

        path = self.save_build(stats, score, letter, outcome)
        print(f"\n[+] Build file saved for the future simulator: {path}")
        self.last_score = score
        self.game_running = False

    def save_build(self, stats, score, grade, outcome):
        """Saves the finished build as JSON. Phase 2 of ROADMAP.md turns this into a Webots drone."""
        motors, props, battery = self.parts["motors"], self.parts["props"], self.parts["battery"]
        kv = re.search(r"(\d+)KV", motors["name"])
        prop_inches = props["size"] / 25.4 if self.drone_size == W else props["size"]
        build = {
            "game": "Fullerton Drone Hub Builders", "version": VERSION, "author": AUTHOR,
            "saved": datetime.now().isoformat(timespec="seconds"), "builder": self.builder_name,
            "drone_size": self.drone_size, "whoop_frame_mm": self.whoop_frame, "flight_style": self.flight_style,
            "parts": {slot: p["name"] for slot, p in self.parts.items()},
            "extras": [e["name"] for e in self.extras],
            "result": {"score": score, "grade": grade, "maiden_flight": outcome},
            "sim": {
                "mass_kg": round(stats["weight"] / 1000, 4),
                "motor_count": 4,
                "motor_kv": int(kv.group(1)) if kv else None,
                "motor_rated_cells": motors["cells"],
                "max_thrust_per_motor_n": round(stats["thrust"] / 4 * 0.00981, 3),
                "prop_diameter_in": round(prop_inches, 2),
                "battery_cells": battery["cells"],
                "battery_mah": battery["mah"],
                "battery_chemistry": battery["chem"],
                "esc_amps": self.parts["stack"]["amps"],
                "flight_stack": self.parts["stack"]["name"],
                "video": self.parts["video"]["kind"],
                "video_latency_ms": self.parts["video"]["lat"],
                "receiver_range_score": self.parts["rx"]["range"],
                "gps": self.has_extra("gps"),
                "thrust_to_weight": round(stats["twr"], 2),
                "est_flight_min": round(stats["minutes"], 1),
            },
        }
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        path = BUILD_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{self.drone_size}_{self.flight_style}.json"
        path.write_text(json.dumps(build, indent=2), encoding="utf-8")
        return path

    def back_to_the_bench(self):
        """After a rough flight, keep the parts and head back to fix them."""
        self.game_running = True
        self.last_score = None
        self.soldered = False
        self.bench_risks = []
        self.bench_score = 0
        self.current_room = "solder_station"
        print("\n[+] You carry the quad back inside. Parts are still yours. Swap what you need with sell.")
        self.arrive()

    # ------------------------------------------------------------------
    # MAIN LOOP
    # ------------------------------------------------------------------

    def print_title(self):
        print(f"\n{RULE}")
        print(f"            {self.CYAN}F U L L E R T O N   D R O N E   H U B   B U I L D E R S{self.RESET}")
        print(f"                       by {AUTHOR}  -  v{VERSION}")
        print(RULE)
        print("""
                 ~~~~~~           ~~~~~~
                     \\\\\\         ///
                       \\\\\\ [o] ///
                        |=======|
                       /// \\_/ \\\\\\
                     ///         \\\\\\
                 ~~~~~~           ~~~~~~
        """)

    def run_game(self):
        self.print_title()
        self.login()
        self.print_briefing()
        self.arrive()

        while True:
            while self.game_running:
                room = self.rooms[self.current_room]
                # normalize_command() turns whatever the player types ("e", "walk east", "[2]",
                # "get the 75mm frame", "check my build") into one of the game's commands
                action = normalize_command(input(f"\n[{room['name']}] Command > "), bool(room["shelves"]))
                if action:
                    self.handle_command(action)
            if self.last_score is None or self.last_score >= REFLY_BELOW_SCORE:
                break
            if not said_yes("\nFix this build and fly it again? (y/n) "):
                break
            self.back_to_the_bench()

        print("=== GAME OVER ===")

    def handle_command(self, action):
        """Runs one (already normalized) command. Kept separate from the loop so tests can drive it."""
        if action == "help":
            self.print_help()

        elif action == "next":
            self.print_next_step()

        elif action == "look":
            self.print_room()
            self.print_shelf()

        elif action == "buy" or action.startswith("buy "):
            self.buy(action[3:].strip())

        elif action == "sell" or action.startswith("sell "):
            self.sell(action[4:].strip())

        elif action == "build":
            self.print_build()

        elif action == "doors":
            self.print_doors()

        elif action == "map":
            self.print_map()

        elif action == "tip":
            self.print_tip()

        elif action == "learn" or action.startswith("learn "):
            self.learn(action[5:].strip())

        elif action.startswith("pick size"):
            self.pick_size(action[len("pick size"):].strip())

        elif action.startswith("pick style"):
            self.pick_style(action[len("pick style"):].strip())

        elif action == "inspect":
            self.inspect()

        elif action == "solder":
            self.solder()

        elif action == "fly":
            self.fly()

        elif action == "quit":
            if said_yes("\nQuit this build? Your parts go back on the shelf. (y/n) "):
                print("\nProps off, batteries to storage charge. See you at the Hub!")
                self.game_running = False

        # --- NAVIGATION AND MOVEMENT HANDLING ---
        elif action == "go" or action.startswith("go "):
            self.go(action[2:].strip())

        # At the Front Desk, plain answers like "75mm", "5" or "race" fill out the work order
        elif self.current_room == "front_desk" and parse_size(action):
            self.pick_size(action)

        elif self.current_room == "front_desk" and parse_style(action):
            self.pick_style(action)

        # In a shop, typing words from a part's name ("digital", "dji o4 pro", "6s 1300") buys it
        elif self.match_shelf(action):
            self.buy(action)

        elif parse_size(action) or parse_style(action):
            print("\n[-] Sizes and styles go on the work order at the Front Desk. Type: go front desk")

        # Any word from the glossary explains itself: "twr", "failsafe"
        elif lookup_term(action):
            self.learn(action)

        else:
            print(f"\n[?] I don't know the command '{action}'.")
            guess = suggest_command(action)
            if guess:
                print(f"    Did you mean: {guess}")
            print("    Type next to see what to do now, or help to see every command.")


if __name__ == "__main__":
    fast = "--fast" in sys.argv
    while True:
        game = DroneHubGame()
        game.fast_mode = game.fast_mode or fast
        game.run_game()
        if not said_yes("\nBuild another drone? (y/n) "):
            break
