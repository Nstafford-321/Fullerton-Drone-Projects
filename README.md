# Nicholas Stafford — Drone Projects

**Author: Nicholas Stafford** · built with Claude Code (Anthropic's AI coding assistant)
© 2026 Nicholas Stafford. All rights reserved: shared for academic review — you may read the code and run the
programs; copying, changing or redistributing the code needs Nicholas Stafford's written permission ([LICENSE.txt](LICENSE.txt)).

Four projects, each in its own folder with its own guide. Windows 10/11.

| Folder | What it is | Run it |
|---|---|---|
| [1 - AI Grand Prix Practice](1%20-%20AI%20Grand%20Prix%20Practice) | Autonomous drone-racing simulator (Webots): a race drone flies an unknown 15-gate course on its own — no GPS, no map — finds and maps the gates with its camera on lap 1, then races faster every lap | Webots R2025a + Python 3, then `Start Race.bat` |
| [2 - Fullerton Drone Hub Builders](2%20-%20Fullerton%20Drone%20Hub%20Builders) | FPV drone-building teaching game: pick parts room by room, learn what each does, solder, fly, get scored | Python 3, then `Start Game.bat` |
| [3 - Tello Project Sim](3%20-%20Tello%20Project%20Sim) | DJI Tello EDU control station, autonomous gate racer and simulator (computer vision, PnP gate pose, SDK precise moves, virtual gates in the room) | see below |
| [4 - Air65 AI Pilot](4%20-%20Air65%20AI%20Pilot) | An AI that flies a real BetaFPV Air65 tiny-whoop through its analog FPV video (laptop → Arduino → radio), plus a Webots simulator of it | Webots R2025a, then `1 - Watch the AI fly (simulator).bat` |

**Tello Project Sim:** this folder is the source code (start at `CODE_GUIDE.md`). The one-click version — with its own
Python and AI models bundled, nothing to install — is on the USB drive / zip ("3 - Tello Project Sim\START HORUS
SKYWORKS.bat"). From source: Python 3.12+, `pip install -r requirements.txt`, then `python tello_master.py --sim`.

`READ ME FIRST.txt` is the same guide that comes with the USB copy.
