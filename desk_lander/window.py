"""python -m desk_lander: 60 landings at once, with sliders. `race` shows three pilots flying the same starts and gusts."""

from dataclasses import fields, replace
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Slider

from .ai import Pilot
from .control import Gains, Lander, LateGains, LateLander, Original
from .flight import DT, START, G, Settings, fly, random_starts

FPS, EVERY, PAUSE = 25, 6, 30  # pictures per second, flight steps per picture, pictures to hold the ending
SHAPE = np.array([(-4.5, 0), (-7, 0), (-4.5, 14), (-4.5, 36), (0, 50), (4.5, 36), (4.5, 14), (7, 0)])  # metres
BLUE, RED = "#6ea8ff", "#ff5a4a"
PILOTS = {"lqr": Lander, "late": LateLander, "ai": Pilot, "original": Original}
NAMES = {"lqr": "First LQR", "late": "Late-braking LQR", "ai": "AI pilot", "original": "desk-rocket's controller"}
TUNABLE = {"lqr": Gains, "late": LateGains}


def knobs(kind) -> list:
    return [f for f in fields(kind) if "low" in f.metadata]


class Sky:
    """One pilot's flights, seen from the side. The first flight is drawn as a rocket."""

    def __init__(self, axes, flights: list, settings: Settings, name: str):
        self.flights, self.name = flights, name
        self.feet = [f.feet for f in flights]
        self.landed = np.array([f.landed for f in flights])
        self.full = max(settings.engine * G, 1e-9)
        axes.clear()
        axes.set(xlim=(-160, 160), ylim=(-12, 330), aspect="equal", xlabel="metres")
        axes.axhline(0, c="#777")
        axes.plot([-10, 10], [0, 0], c="white", lw=5)
        self.paths = [axes.plot([], [], c=BLUE if ok else RED, lw=0.8, alpha=0.6)[0] for ok in self.landed]
        (self.flame,) = axes.plot([], [], c="#ffb347", lw=4)
        (self.ship,) = axes.fill([0], [0], fc="white", ec="black", zorder=5)
        self.title = axes.set_title("")
        self.frames = max(len(f) for f in self.feet) // EVERY + 2

    def draw(self, frame: int) -> int:
        """Returns the first flight's step."""
        i = frame * EVERY
        for path, feet in zip(self.paths, self.feet, strict=True):
            path.set_data(*feet[: i + 1 : 5].T)
        main, j = self.flights[0], min(i, len(self.feet[0]) - 1)
        tilt, foot = main.tilt[j], self.feet[0][j]
        turn = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
        self.ship.set_xy(SHAPE @ turn.T + foot)
        push = tilt + main.nozzle[j]
        reach = 0 if j == len(self.feet[0]) - 1 else 40 * main.thrust[j] / self.full
        self.flame.set_data(*np.array([foot, foot - reach * np.array([np.sin(push), np.cos(push)])]).T)
        down = np.array([len(f) - 1 <= i for f in self.feet])
        good, bad = (down & self.landed).sum(), (down & ~self.landed).sum()
        self.title.set_text(f"{self.name}: {good} landed, {bad} crashed")
        return j


class Window:
    """One pilot with its dials, or several side by side."""

    def __init__(self, settings: Settings, pilots: tuple = ("lqr",), count: int = 60):
        plt.style.use("dark_background")
        self.settings, self.pilots, self.count = settings, pilots, count
        self.gains = TUNABLE[pilots[0]]() if len(pilots) == 1 and pilots[0] in TUNABLE else None
        wide = max(len(pilots), 2)
        self.figure = plt.figure(figsize=(6 * wide, 8), num="Desk-Lander")
        shown = [(settings, f) for f in knobs(Settings)]
        if self.gains:
            shown += [(self.gains, f) for f in knobs(type(self.gains))]
        share = 0.034 * len(shown) + 0.03
        self.sliders = {}
        for i, (values, f) in enumerate(shown):
            m = f.metadata
            axes = self.figure.add_axes([0.42, share - 0.034 * (i + 1), 0.46, 0.02])
            slider = Slider(axes, m["text"], m["low"], m["high"], valinit=getattr(values, f.name))
            slider.on_changed(self._moved)
            self.sliders[f.name] = slider
        places = [[(i + 0.12) / wide, share + 0.07, 0.84 / wide, 0.87 - share] for i in range(wide)]
        self.places = [self.figure.add_axes(place) for place in places]
        self.right = self.places[-1]
        self.figure.canvas.mpl_connect("key_press_event", self._key)
        self.changed = self.paused = False
        self.launch()

    def _moved(self, _value) -> None:
        self.changed = True

    def _key(self, event) -> None:
        if event.key == " ":
            self.paused = not self.paused

    def launch(self) -> None:
        """Fly all of them again with whatever the sliders say now."""
        picked = {name: s.val for name, s in self.sliders.items()}
        self.settings = replace(self.settings, **{f.name: picked[f.name] for f in knobs(Settings)})
        if self.gains:
            self.gains = replace(self.gains, **{f.name: picked[f.name] for f in knobs(type(self.gains))})
        first = START.copy()
        first[4] = np.radians(self.settings.start_tilt)
        starts = np.vstack([first, random_starts(self.settings, self.count - 1, 3)])
        self.skies = []
        for name, axes in zip(self.pilots, self.places, strict=False):
            extra = {"gains": self.gains} if self.gains else {}
            self.skies.append(
                Sky(axes, fly(partial(PILOTS[name], **extra), starts, self.settings, 4), self.settings, NAMES[name])
            )
        self.landed = self.skies[0].landed
        self.frames = max(s.frames for s in self.skies)
        self.frame, self.changed, self.now = 0, False, None
        if len(self.pilots) == 1:
            self._dials()

    def _dials(self) -> None:
        main, full = self.skies[0].flights[0], self.skies[0].full
        seconds = np.arange(len(main.thrust)) * DT
        self.right.clear()
        self.right.plot(seconds, 100 * main.thrust / full, c="#ffb347", label="engine power (%)")
        self.right.plot(seconds, np.degrees(main.nozzle), c="#7be0c3", label="engine tilt (degrees)")
        self.right.plot(seconds, np.degrees(main.tilt), c="white", label="rocket's tilt (degrees)")
        self.now = self.right.axvline(0, c="white", lw=0.8)
        self.right.set(xlabel="seconds", title="What the pilot is doing (white rocket)", ylim=(-95, 105))
        self.right.legend(loc="lower right", fontsize=8)

    def draw(self, frame: int) -> None:
        steps = [s.draw(frame) for s in self.skies]
        if self.now is not None:
            self.now.set_xdata([steps[0] * DT] * 2)

    def tick(self, _=None) -> None:
        if self.changed:
            self.launch()
        self.draw(min(self.frame, self.frames - 1))
        if not self.paused:
            self.frame = (self.frame + 1) % (self.frames + PAUSE)

    def show(self) -> None:
        print("Drag a slider to fly again. Space pauses.")
        self.player = FuncAnimation(self.figure, self.tick, interval=1000 / FPS, cache_frame_data=False)
        plt.show()

    def save(self, path: Path) -> None:
        if path.suffix in (".gif", ".webp"):
            pictures = range(0, self.frames + PAUSE, 2)
            film = FuncAnimation(
                self.figure, lambda n: self.draw(min(n, self.frames - 1)), pictures, init_func=lambda: None
            )
            film.save(path, PillowWriter(FPS / 2), dpi=70)
        else:
            self.draw(self.frames - 1)
            self.figure.savefig(path, dpi=110)
        print(f"saved {path}")
