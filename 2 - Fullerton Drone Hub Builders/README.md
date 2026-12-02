# Fullerton Drone Hub Builders

**Author:** Nicholas Stafford (built with Claude Code)

A word-based game that teaches you how to build an FPV drone, with no experience needed. You **type** everything. Pick a drone size (65mm or 75mm Tiny Whoop, 3", 5" or 7") and a flight style (Race, Freestyle or Long Range). Then walk the Hub, buy every part (frame, props, motors, flight controller, receiver, analog or digital video, battery), solder it up, and take it out for its maiden flight.

The game teaches as you play. Each room has a short lesson, each part explains itself when you buy it, mismatched parts are flagged right away with the reason and the fix, and the scorecard tells you how to score higher. If a flight goes badly, you can fix the build and fly again.

## Play
- **Any Windows PC:** double-click **`Start Game.bat`** in this folder.
- **Terminal (any OS):** `python fullerton_drone_hub_builders.py` (add `--fast` to skip text delays)

Needs Python 3.10+ only (no extra packages).

## Typing commands
Type `next` any time to see what to do now. The game understands plain typing, so there's more than one way to say each thing:

| To do this | Type any of these |
|---|---|
| What do I do now? | `next`, `what now`, `im stuck` |
| Learn a word | `what is kv`, `explain esc`, `what does twr mean`. Type `learn` for the full list |
| See all commands | `help`, `?`, `commands` |
| Fill out the work order (Front Desk) | `75mm`, `65mm`, `5`, `pick size 7`, `size three` · `race`, `freestyle`, `long range` |
| Walk | `east`, `e`, `go east`, `walk north`, or straight to a room: `go solder station`, `go battery cage` |
| See where you are | `map`, `doors`, `where am i` |
| See the shelf | `look`, `l`, `shop`, `parts` |
| Buy a part | `2`, `[2]`, `#2`, `buy 2`, `get the reinforced frame`, or just words from its name: `digital`, `analog`, `dji o4 pro`, `6s 1300`, `crossfire` |
| Get money back | `sell` lists your parts with what to type, then `sell frame`, `sell video`, `return battery`, `sell action camera`. Parts refund in full |
| See your build | `build`, `my build`, `inventory`, `i` |
| Lesson for this room | `tip`, `hint` |
| Mentor inspection (Solder Station) | `inspect`, `check my build`, `ask mentor` |
| Solder it | `solder`, `assemble`. Type it again to redo a shaky bench |
| Bench answers | the number (`2`), a letter (`b`), or words from the answer (`smoke stopper`) |
| Maiden flight (Test Field) | `fly`, `launch`, `take off` |

Typos get a suggestion ("Did you mean: look") and cost nothing.

## The code
| File | What it is |
|---|---|
| `fullerton_drone_hub_builders.py` | The game: rooms, build math, Mentor checks, flight and scoring. Start reading here |
| `hub_parts.py` | Every part and its numbers (data only) |
| `hub_lessons.py` | Room lessons, solder bench quiz and glossary (text only) |
| `hub_commands.py` | Understands what the player types |
| `Hub Builders.pyw` | Desktop window (Tkinter) that runs the game, with shortcut buttons and a build status panel |
| `test_game.py` | Automated tests: every part combination, every way of typing a purchase, 144 full typed games (`python test_game.py`) |
| `Start Game.bat` | One-click launcher |
| `assets/hub_builders.ico` | App icon |
| `ROADMAP.md` | Phase plan: Webots simulator + flight-stack controllers |
| `READ ME FIRST.txt` | Plain-text overview + code guide (opens in Notepad) |

Finished builds are saved as JSON in `Documents\Fullerton Drone Hub Builds`, which keeps this folder clean. The simulator phases will use those files to fly your build in Webots. See [ROADMAP.md](ROADMAP.md).
