"""The typed-command reader for Fullerton Drone Hub Builders.

Everything in the game is typed, so this file accepts the many ways people
naturally say the same thing. normalize_command() is the main entry point:

    "e"                         -> "go east"
    "[2]"                       -> "buy 2"
    "get the reinforced frame"  -> "buy reinforced frame"
    "what is kv?"               -> "learn kv"

To add a word for a command, add it to COMMAND_ALIASES.

Author: Nicholas Stafford (built with Claude Code)
"""
import difflib
import re

from hub_lessons import all_glossary_names
from hub_parts import F, S, T, W, WHOOP_PROP_MM

COMMAND_ALIASES = {
    "help": ["help", "commands", "command", "h", "menu", "what can i do", "how do i play", "instructions"],
    "next": ["next", "next step", "what now", "what next", "whats next", "what's next", "now what",
             "what do i do", "what should i do", "what do i do next", "stuck", "im stuck", "i'm stuck"],
    "look": ["look", "l", "shelf", "shelves", "parts", "shop", "list", "look around", "browse", "show parts",
             "see parts", "items", "what's here", "whats here", "store", "catalog"],
    "build": ["build", "status", "b", "i", "inv", "inventory", "my build", "build sheet", "sheet", "parts list",
              "my parts", "stats", "show build", "check parts", "cart"],
    "doors": ["doors", "visual", "exits", "doorways", "where", "where am i", "directions", "ways out"],
    "map": ["map", "m", "hub map", "show map", "view map"],
    "tip": ["tip", "tips", "hint", "hints", "advice", "help me"],
    "learn": ["learn", "glossary", "dictionary", "terms", "words", "teach me"],
    "inspect": ["inspect", "check", "mentor", "ask mentor", "check build", "inspect build", "review",
                "ask the mentor", "check my build", "talk to mentor"],
    "solder": ["solder", "solder it", "assemble", "build it", "put it together", "start soldering",
               "solder build", "solder my build", "assemble it", "resolder", "solder again"],
    "fly": ["fly", "fly it", "launch", "take off", "takeoff", "maiden", "maiden flight", "arm", "test flight",
            "go fly", "fly drone", "fly my drone", "fly again"],
    "quit": ["quit", "exit", "q", "quit game", "leave game"],
    "sell": ["sell", "money", "cash", "need money", "need more money", "out of money", "ran out of money",
             "no money", "broke", "get money back", "sell parts", "sell something", "what can i sell"],
}
ALIAS_LOOKUP = {alias: command for command, aliases in COMMAND_ALIASES.items() for alias in aliases}

DIRECTION_WORDS = {"n": "north", "north": "north", "up": "north", "s": "south", "south": "south", "down": "south",
                   "e": "east", "east": "east", "right": "east", "w": "west", "west": "west", "left": "west"}
MOVE_WORDS = {"go", "walk", "move", "head", "run", "travel", "goto", "enter", "visit"}
BUY_WORDS = {"buy", "get", "grab", "take", "add", "purchase", "choose", "select", "want", "order",
             "swap", "switch", "change"}
SELL_WORDS = {"sell", "return", "remove", "drop", "unbuy", "refund"}
FILLER_WORDS = {"the", "a", "an", "to", "please", "some", "my", "me", "i", "one"}
SHOP_FILLER = {"part", "one", "option", "system", "kind", "type", "set", "pack", "it", "that", "this", "with",
               "for", "of", "use", "using", "go", "want", "need", "like", "would", "id", "i'd", "pls"}
LEADING_FILLER = {"i", "id", "i'd", "lets", "let's", "can", "could", "you", "please", "ok", "okay", "um", "uh",
                  "now", "then", "and", "will", "ill", "i'll", "we", "should"}
LEARN_PREFIXES = ("what is", "what's", "whats", "what are", "what does", "what do", "explain", "define",
                  "learn about", "learn", "teach me about", "tell me about", "meaning of", "how does")
LEARN_TRAILING = {"mean", "means", "do", "does", "work", "works"}
NUMBER_WORDS = {"sixty five": "65", "sixty-five": "65", "seventy five": "75", "seventy-five": "75",
                "three": "3", "five": "5", "seven": "7", "two": "2", "four": "4",
                "six": "6", "eight": "8", "nine": "9", "ten": "10"}

ROOM_NICKNAMES = {  # the first name is what the game tells players to type
    "front_desk": ["front desk", "desk", "front", "counter", "lobby", "clipboard", "work order"],
    "parts_wall": ["parts wall", "wall", "frames", "frame", "props", "prop"],
    "motor_shelf": ["motor shelf", "motors", "motor"],
    "electronics_bench": ["electronics bench", "electronics", "fc", "flight controller", "receiver", "esc", "stack"],
    "video_lab": ["video lab", "video", "lab", "camera", "goggles", "vtx"],
    "battery_cage": ["battery cage", "battery", "batteries", "cage", "lipo", "extras"],
    "solder_station": ["solder station", "solder", "station", "soldering", "mentor", "bench"],
    "test_field": ["test field", "field", "test", "outside", "flying field"],
}

# Words that mean a whole slot of the build, for "sell video" or "return battery"
SELL_SLOT_LABELS = {"frame": "frame", "props": "props", "motors": "motors", "stack": "stack",
                    "rx": "receiver", "video": "video", "battery": "battery"}
SELL_SLOT_WORDS = {"frame": "frame", "prop": "props", "props": "props", "motor": "motors", "motors": "motors",
                   "fc": "stack", "flight controller": "stack", "esc": "stack", "stack": "stack", "aio": "stack",
                   "receiver": "rx", "rx": "rx", "video": "video", "camera": "video", "vtx": "video",
                   "battery": "battery", "lipo": "battery", "pack": "battery"}


def clean_words(text):
    """Lowercase, swap number words for digits, and strip brackets/punctuation."""
    text = text.lower().strip()
    for word, digit in NUMBER_WORDS.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    text = re.sub(r"[\[\]#()!?.,:;\"]", " ", text)
    return " ".join(text.split())


def word_in(word, text):
    """True if a typed word is in the text, allowing simple plurals (props/prop, batteries/battery)."""
    if word in text:
        return True
    if word.endswith("ies") and word[:-3] + "y" in text:
        return True
    return word.endswith("s") and len(word) > 2 and word[:-1] in text


def parse_size(text):
    """Reads a drone size from things like 'whoop', '75mm', 'tiny whoop 65', '5', '5 inch'.
    Returns (size, whoop_frame_mm) or None."""
    numbers = [int(n) for n in re.findall(r"\d+", clean_words(text))]
    for mm in WHOOP_PROP_MM:
        if mm in numbers:
            return W, mm
    if "whoop" in text:
        return W, None
    for inches, size in ((3, T), (5, F), (7, S)):
        if inches in numbers:
            return size, None
    return None


def parse_style(text):
    """Reads a flight style from things like 'race', 'freestyle', 'long range', 'lr'."""
    if "rac" in text:
        return "race"
    if "free" in text:
        return "freestyle"
    if "long" in text or text.strip() == "lr":
        return "longrange"
    return None


def parse_answer(text, answers):
    """Reads a bench answer: '2', '[2]', 'b', 'two', or words from the answer itself."""
    text = clean_words(text)
    digits = re.findall(r"\d+", text)
    if digits and 1 <= int(digits[0]) <= len(answers):
        return int(digits[0])
    if len(text) == 1 and "a" <= text <= chr(ord("a") + len(answers) - 1):
        return ord(text) - ord("a") + 1
    words = [w for w in text.split() if w not in FILLER_WORDS and len(w) > 2]
    if words:
        scores = [sum(w in answer[0].lower() for w in words) for answer in answers]
        if max(scores) > 0 and scores.count(max(scores)) == 1:
            return scores.index(max(scores)) + 1
    return None


def learn_command(text):
    """'what is kv' / 'explain the esc' / 'what does twr mean' -> 'learn kv'. None if it isn't a question."""
    for prefix in LEARN_PREFIXES:
        if text.startswith(prefix + " "):
            words = [w for w in text[len(prefix):].split() if w not in FILLER_WORDS]
            while words and words[-1] in LEARN_TRAILING:
                words.pop()
            return "learn " + " ".join(words)
    return None


def normalize_command(raw, in_shop=False):
    """Turns what the player typed into one of the game's commands."""
    if raw.strip() == "?":
        return "help"
    text = clean_words(raw)
    if not text:
        return ""
    # "i want the digital one" / "can you show map" -> drop the polite lead-in words
    words = text.split()
    while len(words) > 1 and words[0] in LEADING_FILLER:
        words.pop(0)
    text = " ".join(words)
    if text in ALIAS_LOOKUP:
        return ALIAS_LOOKUP[text]
    if text in DIRECTION_WORDS:
        return "go " + DIRECTION_WORDS[text]
    question = learn_command(text)
    if question:
        return question

    first, rest = words[0], " ".join(w for w in words[1:] if w not in FILLER_WORDS)
    if text.isdigit():
        return "buy " + text if in_shop else text
    if first in MOVE_WORDS:
        return "go " + DIRECTION_WORDS.get(rest, rest)
    if "size" in words or "style" in words:
        key = "size" if "size" in words else "style"
        before, after = (piece.strip() for piece in text.split(key, 1))
        # "size 5" -> "5", and "free style" / "5 inch size" -> the words before it
        value = after or " ".join(w for w in before.split() if w not in ("pick", "set", "choose", "drone", "flight"))
        return f"pick {key} {value}".strip()
    if first == "pick":
        if parse_size(rest) and not in_shop:
            return "pick size " + rest
        if parse_style(rest):
            return "pick style " + rest
        return "buy " + rest
    if first in BUY_WORDS:
        return "buy " + rest
    if first in SELL_WORDS:
        return "sell " + rest
    if text.startswith("put back"):
        return "sell " + " ".join(w for w in words[2:] if w not in FILLER_WORDS)
    if first in ("inspect", "check") and ("build" in words or "drone" in words or "parts" in words):
        return "inspect"
    if first in ALIAS_LOOKUP and first not in ("i", "b", "l", "m", "h", "q"):
        return ALIAS_LOOKUP[first]
    return text


def suggest_command(text):
    """Finds the closest real command for a typo, like 'lok' -> 'look'."""
    first = text.split()[0] if text else ""
    choices = list(ALIAS_LOOKUP) + list(MOVE_WORDS) + list(BUY_WORDS) + list(SELL_WORDS) \
        + ["north", "south", "east", "west"]
    match = difflib.get_close_matches(first, choices, n=1, cutoff=0.6)
    if not match:
        return None
    word = match[0]
    if word in DIRECTION_WORDS:
        return "go " + DIRECTION_WORDS[word]
    if word in MOVE_WORDS:
        return "go <direction or room name>"
    if word in BUY_WORDS:
        return "buy <number or part name>"
    if word in SELL_WORDS:
        return "sell <part>"
    return ALIAS_LOOKUP[word]


def suggest_term(text):
    """Finds the closest glossary word for a typo, like 'kvv' -> 'kv'."""
    match = difflib.get_close_matches(text, all_glossary_names(), n=1, cutoff=0.7)
    return match[0] if match else None
