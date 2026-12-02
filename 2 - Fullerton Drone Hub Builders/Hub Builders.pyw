"""Fullerton Drone Hub Builders - desktop app.

Runs the text game (fullerton_drone_hub_builders.py) inside a window with
quick-command buttons and a live build status panel. Double-click this file
or use the Desktop shortcut to play.

Author: Nicholas Stafford (built with Claude Code)
"""
import builtins
import os
import queue
import re
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True  # keeps __pycache__ out of the folder, so it's clean to share
import fullerton_drone_hub_builders as hub  # noqa: E402

ICON = HERE / "assets" / "hub_builders.ico"
ANSI = re.compile(r"\033\[(\d+)m")
ANSI_TAGS = {"32": "green", "31": "red", "33": "yellow", "36": "cyan"}
RESTART = object()

THEME = {
    "bg": "#0d1117", "panel": "#161b22", "line": "#30363d", "text": "#d0d7de", "dim": "#8b949e",
    "accent": "#f0883e", "cyan": "#39c5cf", "green": "#3fb950", "red": "#f85149",
    "yellow": "#d29922", "input": "#79c0ff", "button": "#21262d", "button_hover": "#30363d",
}


class RestartGame(Exception):
    pass


class ConsoleBridge:
    """Sends the game's print() output to the window and feeds it typed commands."""

    def __init__(self):
        self.out = queue.Queue()
        self.commands = queue.Queue()

    def write(self, text):
        self.out.put(("text", text))

    def flush(self):
        pass

    def input(self, prompt=""):
        if prompt:
            self.write(prompt)
        value = self.commands.get()
        if value is RESTART:
            raise RestartGame
        self.out.put(("echo", value + "\n"))
        return value


class HubBuildersApp:
    def __init__(self, root):
        self.root = root
        self.bridge = ConsoleBridge()
        self.game = None
        self.fast_mode = False
        self.history, self.history_pos = [], 0

        root.title(f"Fullerton Drone Hub Builders  -  by {hub.AUTHOR}")
        # Fit the window to the screen (leaving room for the taskbar) and center it
        width = min(1240, root.winfo_screenwidth() - 60)
        height = min(820, root.winfo_screenheight() - 110)
        x = (root.winfo_screenwidth() - width) // 2
        y = max(0, (root.winfo_screenheight() - height) // 2 - 30)
        root.geometry(f"{width}x{height}+{x}+{y}")
        root.minsize(860, 560)
        root.configure(bg=THEME["bg"])
        try:
            root.iconbitmap(str(ICON))
        except tk.TclError:
            pass

        self.build_menu()
        self.build_header()
        body = tk.Frame(root, bg=THEME["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.build_side_panel(body)
        self.build_console(body)

        sys.stdout = self.bridge
        builtins.input = self.bridge.input
        threading.Thread(target=self.run_games, daemon=True).start()
        self.root.after(30, self.pump_output)
        self.root.after(300, self.refresh_status)

    # ------------------------------------------------------------------
    # LAYOUT
    # ------------------------------------------------------------------

    def build_menu(self):
        menu = tk.Menu(self.root)
        game_menu = tk.Menu(menu, tearoff=0)
        game_menu.add_command(label="New Game", command=self.new_game)
        game_menu.add_command(label="Open Saved Builds Folder", command=lambda: self.open_path(hub.BUILD_DIR))
        game_menu.add_command(label="Open Roadmap", command=lambda: self.open_path(HERE / "ROADMAP.md"))
        game_menu.add_separator()
        game_menu.add_command(label="Quit", command=self.root.destroy)
        menu.add_cascade(label="Game", menu=game_menu)
        help_menu = tk.Menu(menu, tearoff=0)
        help_menu.add_command(label="Commands", command=lambda: self.send("help"))
        help_menu.add_command(label="About", command=self.about)
        menu.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=menu)

    def build_header(self):
        header = tk.Frame(self.root, bg=THEME["bg"])
        header.pack(fill="x", padx=16, pady=(12, 8))
        tk.Label(header, text="FULLERTON DRONE HUB BUILDERS", font=("Segoe UI Black", 18),
                 fg=THEME["accent"], bg=THEME["bg"]).pack(side="left")
        tk.Label(header, text=f"   build it  -  solder it  -  fly it        by {hub.AUTHOR}",
                 font=("Segoe UI", 10), fg=THEME["dim"], bg=THEME["bg"]).pack(side="left", pady=(8, 0))

    def build_console(self, parent):
        frame = tk.Frame(parent, bg=THEME["line"], bd=0)
        frame.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(frame, bg=THEME["bg"])
        inner.pack(fill="both", expand=True, padx=1, pady=1)

        scroll = tk.Scrollbar(inner)
        scroll.pack(side="right", fill="y")
        self.console = tk.Text(inner, bg=THEME["bg"], fg=THEME["text"], insertbackground=THEME["text"],
                               font=("Consolas", 11), wrap="word", bd=0, padx=14, pady=10,
                               yscrollcommand=scroll.set, state="disabled", cursor="arrow")
        self.console.pack(fill="both", expand=True)
        scroll.config(command=self.console.yview)
        for tag in ("green", "red", "yellow", "cyan"):
            self.console.tag_config(tag, foreground=THEME[tag])
        self.console.tag_config("input", foreground=THEME["input"], font=("Consolas", 11, "bold"))

        entry_row = tk.Frame(inner, bg=THEME["panel"])
        entry_row.pack(fill="x", side="bottom")
        tk.Label(entry_row, text=" > ", font=("Consolas", 13, "bold"), fg=THEME["accent"],
                 bg=THEME["panel"]).pack(side="left")
        self.entry = tk.Entry(entry_row, font=("Consolas", 13), bg=THEME["panel"], fg=THEME["text"],
                              insertbackground=THEME["accent"], bd=0, relief="flat")
        self.entry.pack(side="left", fill="x", expand=True, ipady=9)
        self.entry.bind("<Return>", self.on_enter)
        self.entry.bind("<Up>", lambda e: self.recall(-1))
        self.entry.bind("<Down>", lambda e: self.recall(1))
        self.make_button(entry_row, "Send", self.on_enter, accent=True).pack(side="right", padx=6, pady=6)
        self.entry.focus_set()

    def build_side_panel(self, parent):
        side = tk.Frame(parent, bg=THEME["panel"], width=290)
        side.pack(side="right", fill="y", padx=(12, 0))
        side.pack_propagate(False)

        self.section(side, "YOUR BUILD")
        self.status_labels = {}
        for key in ("Room", "Size", "Style", "Budget", "Parts", "Soldered"):
            row = tk.Frame(side, bg=THEME["panel"])
            row.pack(fill="x", padx=14)
            tk.Label(row, text=key, width=9, anchor="w", font=("Segoe UI", 9), fg=THEME["dim"],
                     bg=THEME["panel"]).pack(side="left")
            label = tk.Label(row, text="-", anchor="w", font=("Segoe UI Semibold", 9), fg=THEME["text"],
                             bg=THEME["panel"], wraplength=180, justify="left")
            label.pack(side="left", fill="x")
            self.status_labels[key] = label

        self.section(side, "WALK")
        compass = tk.Frame(side, bg=THEME["panel"])
        compass.pack(pady=(0, 4))
        for text, cmd, r, c in [("North", "go north", 0, 1), ("West", "go west", 1, 0), ("Doors", "visual", 1, 1),
                                ("East", "go east", 1, 2), ("South", "go south", 2, 1)]:
            self.make_button(compass, text, lambda c=cmd: self.send(c), width=7).grid(row=r, column=c, padx=2, pady=2)

        self.section(side, "WORK ORDER  (Front Desk)")
        self.button_row(side, [("65mm", "pick size 65mm"), ("75mm", "pick size 75mm"), ('3"', "pick size 3"),
                               ('5"', "pick size 5"), ('7"', "pick size 7")])
        self.button_row(side, [("Race", "pick style race"), ("Freestyle", "pick style freestyle"),
                               ("Long Range", "pick style long range")])

        self.section(side, "ACTIONS")
        self.button_row(side, [("Look", "look"), ("Build", "build"), ("Map", "map"), ("Tip", "tip")])
        self.button_row(side, [("Inspect", "inspect"), ("Solder", "solder"), ("Fly!", "fly")])
        self.button_row(side, [("Next", "next"), ("Learn", "learn"), ("Sell", "sell"), ("Help", "help"), ("New", None)])

        tk.Label(side, text="Stuck? Type next. New word? Type what is kv.\n"
                            "To buy: type a part's number or name.\nUp arrow = last command.",
                 font=("Segoe UI", 8), fg=THEME["dim"], bg=THEME["panel"], justify="left").pack(
            anchor="w", padx=14, pady=(10, 4))

        self.fast_var = tk.BooleanVar(value=False)
        tk.Checkbutton(side, text="Skip text delays", variable=self.fast_var, command=self.toggle_fast,
                       font=("Segoe UI", 9), fg=THEME["text"], bg=THEME["panel"], selectcolor=THEME["bg"],
                       activebackground=THEME["panel"], activeforeground=THEME["text"]).pack(anchor="w", padx=10)

    def section(self, parent, title):
        tk.Label(parent, text=title, font=("Segoe UI Semibold", 9), fg=THEME["accent"],
                 bg=THEME["panel"]).pack(anchor="w", padx=14, pady=(14, 4))

    def button_row(self, parent, buttons):
        row = tk.Frame(parent, bg=THEME["panel"])
        row.pack(fill="x", padx=12, pady=2)
        for text, cmd in buttons:
            action = self.new_game if cmd is None else (lambda c=cmd: self.send(c))
            self.make_button(row, text, action).pack(side="left", expand=True, fill="x", padx=2)

    def make_button(self, parent, text, command, width=None, accent=False):
        bg = THEME["accent"] if accent else THEME["button"]
        fg = THEME["bg"] if accent else THEME["text"]
        hover = "#ffa657" if accent else THEME["button_hover"]
        button = tk.Label(parent, text=text, font=("Segoe UI Semibold", 9), bg=bg, fg=fg,
                          padx=8, pady=6, cursor="hand2", width=width)
        button.bind("<Button-1>", lambda e: command())
        button.bind("<Enter>", lambda e: button.config(bg=hover))
        button.bind("<Leave>", lambda e: button.config(bg=bg))
        return button

    # ------------------------------------------------------------------
    # GAME I/O
    # ------------------------------------------------------------------

    def run_games(self):
        """Game thread: plays games back to back until the player says no."""
        while True:
            try:
                self.game = hub.DroneHubGame()
                self.game.fast_mode = self.fast_mode
                self.game.run_game()
                if not builtins.input("\nBuild another drone? (y/n) ").strip().lower().startswith("y"):
                    print("\nProps off, batteries to storage charge. See you at the Hub!")
                    self.bridge.out.put(("quit", None))
                    return
                self.bridge.out.put(("clear", None))
            except RestartGame:
                self.bridge.out.put(("clear", None))

    def pump_output(self):
        try:
            while True:
                kind, value = self.bridge.out.get_nowait()
                if kind == "text":
                    self.write(value)
                elif kind == "echo":
                    self.write(value, "input")
                elif kind == "clear":
                    self.console.config(state="normal")
                    self.console.delete("1.0", "end")
                    self.console.config(state="disabled")
                elif kind == "quit":
                    self.root.after(1500, self.root.destroy)
        except queue.Empty:
            pass
        self.root.after(30, self.pump_output)

    def write(self, text, tag=None):
        self.console.config(state="normal")
        if tag:
            self.console.insert("end", text, tag)
        else:
            current = None
            for i, piece in enumerate(ANSI.split(text)):
                if i % 2 == 1:
                    current = ANSI_TAGS.get(piece)
                elif piece:
                    self.console.insert("end", piece, current or ())
        self.console.see("end")
        self.console.config(state="disabled")

    def send(self, command):
        self.bridge.commands.put(command)
        if command and (not self.history or self.history[-1] != command):
            self.history.append(command)
        self.history_pos = len(self.history)
        self.entry.focus_set()

    def on_enter(self, event=None):
        text = self.entry.get().strip()
        self.entry.delete(0, "end")
        self.send(text)

    def recall(self, step):
        if not self.history:
            return
        self.history_pos = max(0, min(len(self.history), self.history_pos + step))
        self.entry.delete(0, "end")
        if self.history_pos < len(self.history):
            self.entry.insert(0, self.history[self.history_pos])

    def new_game(self):
        if not messagebox.askyesno("New Game", "Start over with a new work order?"):
            return
        while not self.bridge.commands.empty():
            self.bridge.commands.get_nowait()
        self.bridge.commands.put(RESTART)

    def toggle_fast(self):
        self.fast_mode = self.fast_var.get()
        if self.game:
            self.game.fast_mode = self.fast_mode

    def refresh_status(self):
        game = self.game
        if game:
            size = game.size_label()
            style = hub.FLIGHT_STYLES[game.flight_style]["name"] if game.flight_style else "-"
            have = sum(1 for slot in hub.REQUIRED_SLOTS if slot in game.parts)
            values = {
                "Room": game.rooms[game.current_room]["name"], "Size": size, "Style": style,
                "Budget": f"${game.budget}" if game.drone_size else "-",
                "Parts": f"{have} / {len(hub.REQUIRED_SLOTS)}" + (f"  +{len(game.extras)} extras" if game.extras else ""),
                "Soldered": "YES" if game.soldered else "no",
            }
            for key, value in values.items():
                self.status_labels[key].config(text=value)
        self.root.after(300, self.refresh_status)

    # ------------------------------------------------------------------
    # MENU HELPERS
    # ------------------------------------------------------------------

    def open_path(self, path):
        path = Path(path)
        if path.suffix == "":
            path.mkdir(parents=True, exist_ok=True)
        if path.exists():
            os.startfile(str(path))

    def about(self):
        messagebox.showinfo("About", f"Fullerton Drone Hub Builders  v{hub.VERSION}\n\n"
                                     f"Author: {hub.AUTHOR}\nBuilt with Claude Code\n\n"
                                     "Learn to build FPV drones: pick parts, solder, fly.\n"
                                     "Coming next: fly your builds in Webots (see Roadmap).")


if __name__ == "__main__":
    root = tk.Tk()
    HubBuildersApp(root)
    root.mainloop()
