"""Automated tests for Fullerton Drone Hub Builders.

Checks that every kind of build works: every combination of parts for every
drone size and flight style, every part can be bought by typing, every word
in a part's name is understood, and complete typed games finish with a score.

Run:  python test_game.py

Author: Nicholas Stafford (built with Claude Code)
"""
import sys

sys.dont_write_bytecode = True  # keeps __pycache__ out of the folder

import builtins
import io
import itertools
import math
import random
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import fullerton_drone_hub_builders as hub
import hub_commands as commands
import hub_lessons as lessons
import hub_parts as catalog

# (drone size, whoop frame mm) - plain "whoop" means the frame size isn't picked up front
SIZES = [("whoop", None), ("whoop", 65), ("whoop", 75), ("3in", None), ("5in", None), ("7in", None)]
SIZE_WORDS = {("whoop", None): ["tiny whoop", "whoop"], ("whoop", 65): ["65mm", "sixty five mm", "65"],
              ("whoop", 75): ["75mm", "seventy five mm", "75 mm"], ("3in", None): ["3", "3 inch", "three"],
              ("5in", None): ["5", "five inch", "5in"], ("7in", None): ["7", "seven inch", "7 inch"]}
STYLE_WORDS = {"race": ["race", "racing"], "freestyle": ["freestyle", "free style"],
               "longrange": ["long range", "longrange", "lr"]}
SHOPS = [("parts_wall", ["frame", "props"]), ("motor_shelf", ["motors"]),
         ("electronics_bench", ["stack", "rx"]), ("video_lab", ["video"]), ("battery_cage", ["battery", "extras"])]
ROOM_WORDS = {"parts_wall": ["go parts wall", "walk to the parts wall", "go frames"],
              "motor_shelf": ["go motor shelf", "go to motors"], "electronics_bench": ["go electronics", "go to the electronics bench"],
              "video_lab": ["go video lab", "go to video"], "battery_cage": ["go battery cage", "walk to batteries"],
              "solder_station": ["go solder station", "go to the mentor"], "test_field": ["go test field", "go field"]}


def new_game(size, whoop_frame, style):
    game = hub.DroneHubGame()
    game.fast_mode = True
    game.drone_size, game.whoop_frame, game.flight_style = size, whoop_frame, style
    game.budget = catalog.DRONE_SIZES[size]["budget"]
    game.save_build = lambda *args: Path("test.json")  # don't write build files during tests
    return game


def parts_for(size, slot):
    return [p for p in catalog.CATALOG[slot] if size in p["cls"]]


def quiet(func, *args):
    """Runs func with its printing captured. Returns the printed text."""
    out = io.StringIO()
    with redirect_stdout(out):
        func(*args)
    return out.getvalue()


def type_command(game, typed):
    """Sends one typed command through the real command reader + dispatcher."""
    room = game.rooms[game.current_room]
    action = commands.normalize_command(typed, bool(room["shelves"]))
    return quiet(game.handle_command, action) if action else ""


class TestEveryBuild(unittest.TestCase):

    def test_every_part_combination(self):
        """Every combination of required parts (with and without extras), for every size and style."""
        total = 0
        for size in catalog.DRONE_SIZES:
            for style in catalog.FLIGHT_STYLES:
                game = new_game(size, None, style)
                choices = [parts_for(size, slot) for slot in catalog.REQUIRED_SLOTS]
                for combo in itertools.product(*choices):
                    for extras in ([], parts_for(size, "extras")):
                        game.parts = dict(zip(catalog.REQUIRED_SLOTS, combo))
                        game.extras = list(extras)
                        stats = game.calculate_stats()
                        for key in ("weight", "thrust", "twr", "minutes"):
                            self.assertTrue(math.isfinite(stats[key]) and stats[key] > 0,
                                            f"{size} {style} {key}={stats[key]} for {[p['name'] for p in combo]}")
                        for problem in game.find_problems(stats):
                            self.assertIn(problem.level, ("FATAL", "RISK", "WARN"))
                            self.assertTrue(problem.message and problem.why)
                            self.assertTrue(0 <= problem.chance <= 1)
                        total += 1
        print(f"\n  checked {total:,} part combinations")
        self.assertGreater(total, 50000)

    def test_every_build_can_fly_and_score(self):
        """Random builds of every size and style fly the maiden flight and get a 0-100 score."""
        rng = random.Random(7)
        flights = 0
        for size, whoop_frame in SIZES:
            for style in catalog.FLIGHT_STYLES:
                for _ in range(60):
                    game = new_game(size, whoop_frame, style)
                    game.parts = {slot: rng.choice(parts_for(size, slot)) for slot in catalog.REQUIRED_SLOTS}
                    game.extras = [e for e in parts_for(size, "extras") if rng.random() < 0.4]
                    game.bench_score = rng.choice([0, 2.5, 5])
                    game.bench_risks = [(*q["a"][-1][2], q["why"]) for q in lessons.BENCH_QUESTIONS
                                        if q["a"][-1][2] and size in q["cls"] and rng.random() < 0.3]
                    game.soldered, game.current_room = True, "test_field"
                    text = quiet(game.fly)
                    score = re.search(r"Your build score is: (\d+)/100", text)
                    self.assertIsNotNone(score, f"no scorecard for {size} {style}:\n{text[-800:]}")
                    self.assertTrue(0 <= int(score.group(1)) <= 100)
                    self.assertFalse(game.game_running)
                    flights += 1
        print(f"\n  flew {flights} random builds")


class TestTyping(unittest.TestCase):

    def test_buy_every_part_by_number_and_name(self):
        """Every part on every shelf can be bought by its number, [number], 'buy n' or its full name."""
        checked = 0
        for size, whoop_frame in SIZES:
            for room_key, _ in SHOPS:
                game = new_game(size, whoop_frame, "race")
                game.current_room = room_key
                for n, (slot, p) in enumerate(game.shelf_items(), 1):
                    for typed in (str(n), f"[{n}]", f"buy {n}", f"#{n}", p["name"], p["name"].upper(),
                                  f"get the {p['name']}", f"i want the {p['name']}"):
                        game.parts, game.extras, game.budget = {}, [], 10_000
                        out = type_command(game, typed)
                        owned = p in game.extras if slot == "extras" else game.parts.get(slot) is p
                        self.assertTrue(owned, f"'{typed}' in {room_key} ({size}) didn't buy {p['name']}:\n{out}")
                        checked += 1
        print(f"\n  bought parts {checked} different ways")

    def test_every_word_in_a_part_name_is_understood(self):
        """Typing any single word from a part's name in its shop never says 'Unknown command'."""
        checked = 0
        for size, whoop_frame in SIZES:
            for room_key, _ in SHOPS:
                game = new_game(size, whoop_frame, "freestyle")
                game.current_room = room_key
                words = {w for _, p in game.shelf_items() for w in commands.clean_words(p["name"]).split()
                         if w not in commands.FILLER_WORDS | commands.SHOP_FILLER}
                words |= {"digital", "analog"} if room_key == "video_lab" else set()
                for word in sorted(words):
                    game.parts, game.extras, game.budget = {}, [], 10_000
                    out = type_command(game, word)
                    self.assertNotIn("don't know the command", out, f"'{word}' in {room_key} ({size})")
                    checked += 1
        print(f"\n  typed {checked} part-name words")

    def test_digital_and_analog_in_video_lab(self):
        """'digital' and 'analog' always work in the Video Lab: buy it, or list the choices."""
        for size, whoop_frame in SIZES:
            for word in ("digital", "analog", "i want digital", "the analog one", "go digital"):
                game = new_game(size, whoop_frame, "race")
                game.current_room = "video_lab"
                out = type_command(game, word)
                kind = "digital" if "digital" in word else "analog"
                bought = "video" in game.parts and game.parts["video"]["kind"] == kind
                listed = "More than one part matches" in out
                self.assertTrue(bought or listed, f"'{word}' for {size}:\n{out}")

    def test_common_commands(self):
        cases = {"e": "go east", "walk east": "go east", "go to the parts wall": "go parts wall",
                 "[look]": "look", "l": "look", "?": "help", "inventory": "build", "check my build": "inspect",
                 "solder it": "solder", "take off": "fly", "launch": "fly", "size 5": "pick size 5",
                 "style long range": "pick style long range", "sell frame": "sell frame",
                 "return 2": "sell 2", "get the reinforced frame": "buy reinforced frame",
                 "i want digital": "buy digital", "can you show map": "map",
                 "what is kv?": "learn kv", "what does twr mean": "learn twr", "explain the esc": "learn esc",
                 "what now": "next", "im stuck": "next", "glossary": "learn"}
        for typed, expected in cases.items():
            self.assertEqual(commands.normalize_command(typed, True), expected, typed)
        self.assertEqual(commands.normalize_command("2", True), "buy 2")
        answers = [("Use a smoke stopper", "good", None), ("Just plug it in", "bad", None), ("Props on", "bad", None)]
        for typed, expected in {"2": 2, "[1]": 1, "b": 2, "two": 2, "smoke stopper": 1}.items():
            self.assertEqual(commands.parse_answer(typed, answers), expected, typed)


class TestSelling(unittest.TestCase):

    def full_build(self, size):
        game = new_game(size, None, "freestyle")
        game.current_room = "motor_shelf"
        game.parts = {slot: parts_for(size, slot)[-1] for slot in catalog.REQUIRED_SLOTS}
        game.extras = parts_for(size, "extras")
        game.budget = 0
        return game

    def test_sell_every_part_by_name_and_by_listed_word(self):
        """Every part of every size sells by its full name and by the word the sell list shows."""
        checked = 0
        for size in catalog.DRONE_SIZES:
            for slot in catalog.REQUIRED_SLOTS + ["extras"]:
                for p in parts_for(size, slot):
                    for typed in (f"sell {p['name']}", f"return the {p['name']}", "listed"):
                        game = self.full_build(size)
                        if slot == "extras":
                            game.extras = [e for e in game.extras if e is not p] + [p]
                        else:
                            game.parts[slot] = p
                        if typed == "listed":
                            typed = f"sell {game.sell_word(slot, p)}"
                        out = type_command(game, typed)
                        owned = p in game.extras if slot == "extras" else slot in game.parts
                        self.assertFalse(owned, f"'{typed}' ({size}) kept {p['name']}:\n{out}")
                        self.assertEqual(game.budget, p["price"], f"'{typed}' ({size}) refund:\n{out}")
                        checked += 1
        print(f"\n  sold parts {checked} different ways")

    def test_action_camera_is_not_the_video_system(self):
        game = self.full_build("5in")
        video = next(p for p in parts_for("5in", "video") if "DJI" in p["name"])
        game.parts["video"] = video
        type_command(game, "sell action camera")
        self.assertIs(game.parts["video"], video)
        self.assertFalse(game.has_extra("actioncam"))

    def test_sell_alone_lists_parts_and_tells_you_what_to_type(self):
        for typed in ("sell", "money", "i ran out of money", "sell parts", "[sell]"):
            game = self.full_build("5in")
            out = type_command(game, typed)
            self.assertIn("type: sell video", out, typed)
            self.assertEqual(game.budget, 0, typed)

    def test_sell_with_nothing_or_the_wrong_thing_changes_nothing(self):
        game = new_game("5in", None, "race")
        self.assertIn("Nothing to sell", type_command(game, "sell frame"))
        game = self.full_build("5in")
        before = dict(game.parts)
        self.assertIn("isn't in your build", type_command(game, "sell banana"))
        self.assertEqual(game.parts, before)
        self.assertEqual(game.budget, 0)

    def test_selling_a_soldered_part_needs_soldering_again(self):
        game = self.full_build("5in")
        game.soldered = True
        out = type_command(game, "sell frame")
        self.assertFalse(game.soldered)
        self.assertIn("solder", out)

    def test_out_of_money_recovery(self):
        """The real case: 5 inch build with $27 left can't buy motors, gets told how, sells, then buys."""
        game = new_game("5in", None, "freestyle")
        game.current_room = "motor_shelf"
        for slot, words in {"frame": "race frame", "props": "cruiser", "stack": "55a", "rx": "crossfire",
                            "video": "dji", "battery": "1300"}.items():
            game.parts[slot] = next(p for p in parts_for("5in", slot) if words in p["name"].lower())
        game.extras = [e for e in parts_for("5in", "extras") if e["key"] == "actioncam"]
        game.budget = 600 - game.money_spent()
        self.assertEqual(game.budget, 27)
        out = type_command(game, "2")
        self.assertNotIn("motors", game.parts)
        self.assertIn("type: sell action camera", out)
        type_command(game, "sell action camera")
        self.assertEqual(game.budget, 117)
        type_command(game, "2")
        self.assertIn("motors", game.parts)

    def test_warning_when_money_wont_cover_remaining_parts(self):
        game = new_game("5in", None, "race")
        game.current_room = "video_lab"
        game.budget = 240
        self.assertIn("Heads up", type_command(game, "dji o4 pro"))
        game = new_game("5in", None, "race")
        game.current_room = "video_lab"
        self.assertNotIn("Heads up", type_command(game, "dji o4 pro"))


class TestLearning(unittest.TestCase):

    def test_every_part_explains_itself_when_bought(self):
        for size, whoop_frame in SIZES:
            for room_key, _ in SHOPS:
                game = new_game(size, whoop_frame, "race")
                game.current_room = room_key
                for n, (slot, p) in enumerate(game.shelf_items(), 1):
                    game.parts, game.extras, game.budget = {}, [], 10_000
                    out = type_command(game, str(n))
                    self.assertIn("Learn:", out, p["name"])
                    self.assertIn("Next:", out, p["name"])

    def test_bad_part_match_is_explained_right_when_you_buy_it(self):
        game = new_game("5in", None, "race")
        game.parts["motors"] = next(p for p in catalog.MOTORS if "2450KV" in p["name"])
        game.current_room = "battery_cage"
        out = type_command(game, "6s 1300")
        self.assertIn("[FATAL]", out)
        self.assertIn("Why:", out)
        self.assertIn("Fix:", out)

    def test_every_glossary_word_can_be_asked_about(self):
        game = new_game("5in", None, "race")
        for names in lessons.GLOSSARY:
            for name in names:
                for typed in (f"what is {name}", f"explain {name}", f"what is {name}?"):
                    self.assertIn("[LEARN]", type_command(game, typed), typed)
        self.assertIn("kv", type_command(game, "learn"))
        self.assertIn("isn't in the Hub's glossary", type_command(game, "what is zzzzzz"))

    def test_every_bench_question_teaches(self):
        for question in lessons.BENCH_QUESTIONS:
            self.assertTrue(question["why"], question["q"])
            self.assertEqual(sum(grade == "good" for _, grade, _ in question["a"]), 1, question["q"])
            for _, grade, risk in question["a"]:
                self.assertEqual(grade == "bad", risk is not None, question["q"])

    def test_every_room_has_a_lesson_shown_once(self):
        game = hub.DroneHubGame()
        self.assertEqual(set(game.rooms), set(lessons.ROOM_LESSONS))
        game.fast_mode, game.drone_size, game.flight_style, game.budget = True, "5in", "race", 600
        self.assertIn("Learn:", type_command(game, "east"))
        type_command(game, "west")
        self.assertNotIn("Learn:", type_command(game, "east"))

    def test_next_always_leads_to_the_end(self):
        """Following only what 'next' says takes you from the Front Desk to the flight."""
        game = new_game("5in", None, "race")
        steps = [(lambda: None, "you still need a frame"), (lambda: type_command(game, "go parts wall"), "buy a frame"),
                 (lambda: type_command(game, "1"), "buy props"), (lambda: type_command(game, "4"), "you still need motors")]
        for act, expected in steps:
            act()
            self.assertIn(expected, game.next_step())
        game.parts = {slot: parts_for("5in", slot)[-1] for slot in catalog.REQUIRED_SLOTS}
        self.assertIn("go solder station", game.next_step())
        game.current_room = "solder_station"
        self.assertIn("inspect", game.next_step())
        game.soldered = True
        self.assertIn("go test field", game.next_step())
        game.current_room = "test_field"
        self.assertIn("fly", game.next_step())

    def test_scorecard_says_how_to_score_higher(self):
        game = new_game("5in", None, "longrange")
        game.parts = {slot: parts_for("5in", slot)[0] for slot in catalog.REQUIRED_SLOTS}
        game.soldered, game.current_room = True, "test_field"
        self.assertIn("HOW TO SCORE HIGHER", quiet(game.fly))


class TestEasyToPlay(unittest.TestCase):

    def test_unknown_commands_cost_nothing_and_offer_help(self):
        game = new_game("5in", None, "race")
        out = type_command(game, "dance")
        self.assertEqual(game.budget, 600)
        self.assertIn("next", out)

    def test_flying_after_selling_a_part_explains_instead_of_crashing(self):
        game = new_game("5in", None, "race")
        game.parts = {slot: parts_for("5in", slot)[0] for slot in catalog.REQUIRED_SLOTS}
        game.soldered, game.current_room = True, "test_field"
        type_command(game, "sell frame")
        out = type_command(game, "fly")
        self.assertIn("soldering", out)
        self.assertTrue(game.game_running)

    def test_retyping_the_size_keeps_your_parts(self):
        game = new_game("5in", None, "race")
        game.parts = {"frame": parts_for("5in", "frame")[0]}
        self.assertIn("already", type_command(game, "5"))
        self.assertIn("frame", game.parts)

    def test_changing_the_size_asks_first(self):
        real_input = builtins.input
        for answer, size, kept in (("n", "5in", True), ("y", "3in", False)):
            game = new_game("5in", None, "race")
            game.parts = {"frame": parts_for("5in", "frame")[0]}
            builtins.input = lambda prompt="": answer
            try:
                type_command(game, "3")
            finally:
                builtins.input = real_input
            self.assertEqual(game.drone_size, size)
            self.assertEqual("frame" in game.parts, kept)

    def test_fix_a_failed_build_and_fly_again(self):
        """6S on 4S motors won't fly. Swap the battery at the bench, solder again, and it flies."""
        game = hub.DroneHubGame()
        game.fast_mode = True
        game.save_build = lambda *args: Path("test.json")

        def player():
            for typed in ("Test Pilot", "", "5", "race", "go parts wall", "race frame", "tri-blade 5x4",
                          "go motors", "2450kv", "go electronics", "55a", "elrs 2.4ghz", "go video", "analog",
                          "go battery", "6s 1300", "go solder station", "solder"):
                yield typed
            for _ in range(5):
                yield "1"
            yield "go field"
            yield "fly"
            yield "y"  # fix it and fly again
            self.assertEqual(game.current_room, "solder_station")
            self.assertIn("motors", game.parts)
            for typed in ("sell battery", "go battery", "4s 1500", "go solder station", "solder"):
                yield typed
            for _ in range(5):
                yield "1"
            yield "go field"
            yield "fly"
            yield "n"

        script = player()
        real_input = builtins.input
        builtins.input = lambda prompt="": next(script)
        try:
            text = quiet(game.run_game)
        finally:
            builtins.input = real_input
        self.assertIn("DID NOT FLY", text)
        self.assertEqual(text.count("HUB SCORECARD"), 2)
        self.assertEqual(text.count("DID NOT FLY"), 1)


class TestFullTypedGames(unittest.TestCase):

    def play(self, size, whoop_frame, style, seed):
        """Plays a whole game through run_game(), typing like a real player would."""
        rng = random.Random(seed)
        game = hub.DroneHubGame()
        game.fast_mode = True
        game.save_build = lambda *args: Path("test.json")

        def player():
            yield "Test Pilot"
            yield ""
            yield rng.choice(SIZE_WORDS[(size, whoop_frame)])
            yield rng.choice(STYLE_WORDS[style])
            required_left = [s for _, slots in SHOPS for s in slots if s != "extras"]
            for room_key, slots in SHOPS:
                yield rng.choice(ROOM_WORDS[room_key])
                assert game.current_room == room_key, f"expected {room_key}, at {game.current_room}"
                yield "look"
                for slot in slots:
                    shelf = [(n, p) for n, (s, p) in enumerate(game.shelf_items(), 1) if s == slot]
                    if slot == "extras":
                        for n, p in shelf:
                            if rng.random() < 0.35 and p["price"] <= game.budget:
                                yield rng.choice([str(n), p["name"], f"buy {n}"])
                        continue
                    required_left.remove(slot)
                    reserve = sum(min(p["price"] for p in parts_for(size, s)) for s in required_left)
                    affordable = [(n, p) for n, p in shelf if p["price"] <= game.budget - reserve]
                    n, p = rng.choice(affordable)
                    yield rng.choice([str(n), f"[{n}]", f"buy {n}", f"#{n}", p["name"], f"get the {p['name']}",
                                      f"i want the {p['name']}"])
                    assert game.parts.get(slot) is p, f"didn't buy {p['name']}"
            yield rng.choice(["build", "my build", "inventory"])
            yield rng.choice(["map", "where am i"])
            yield rng.choice(ROOM_WORDS["solder_station"])
            yield rng.choice(["inspect", "check my build", "ask mentor"])
            yield rng.choice(["solder", "solder it", "assemble"])
            for _ in range(5):
                yield rng.choice(["1", "a", "[1]", "2", "b"])
            assert game.soldered, "the bench should be done after 5 answers"
            yield rng.choice(ROOM_WORDS["test_field"])
            yield rng.choice(["fly", "launch", "take off"])
            yield "n"  # "Fix this build and fly it again?" (only asked for a low score)
            raise AssertionError("game kept asking for input after the maiden flight")

        script = player()
        real_input = builtins.input
        builtins.input = lambda prompt="": (print(prompt, end=""), next(script))[1]
        try:
            text = quiet(game.run_game)
        finally:
            builtins.input = real_input
        self.assertIn("HUB SCORECARD", text, f"{size} {whoop_frame} {style} seed {seed}")
        self.assertNotIn("don't know the command", text, f"{size} {whoop_frame} {style} seed {seed}")

    def test_typed_game_for_every_size_and_style(self):
        games = 0
        for size, whoop_frame in SIZES:
            for style in catalog.FLIGHT_STYLES:
                for seed in range(8):
                    with self.subTest(size=size, frame=whoop_frame, style=style, seed=seed):
                        self.play(size, whoop_frame, style, seed)
                    games += 1
        print(f"\n  played {games} complete typed games")


if __name__ == "__main__":
    unittest.main(verbosity=2)
