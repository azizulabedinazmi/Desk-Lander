"""python -m desk_lander: 60 landings at once, with sliders for the world, the rocket and the controller."""

from dataclasses import fields, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Slider

from .control import Gains, Lander, Original
from .flight import DT, START, Settings, fly, random_starts

FPS, EVERY, PAUSE = 25, 6, 30  # pictures per second, flight steps per picture, pictures to hold the ending
SHAPE = np.array([(-4.5, 0), (-7, 0), (-4.5, 14), (-4.5, 36), (0, 50), (4.5, 36), (4.5, 14), (7, 0)])  # metres
BLUE, RED = "#6ea8ff", "#ff5a4a"


def knobs(kind) -> list:
    return [f for f in fields(kind) if "low" in f.metadata]


class Window:
    def __init__(self, settings: Settings, gains: Gains = Gains(), original: bool = False, count: int = 60):
        plt.style.use("dark_background")
        self.settings, self.gains, self.original, self.count = settings, gains, original, count
        self.figure = plt.figure(figsize=(12, 8), num="Desk-Lander")
        shown = [(settings, f) for f in knobs(Settings)] + ([] if original else [(gains, f) for f in knobs(Gains)])
        share = 0.034 * len(shown) + 0.03
        self.sliders = {}
        for i, (values, f) in enumerate(shown):
            axes = self.figure.add_axes([0.42, share - 0.034 * (i + 1), 0.46, 0.02])
            slider = Slider(
                axes, f.metadata["text"], f.metadata["low"], f.metadata["high"], valinit=getattr(values, f.name)
            )
            slider.on_changed(self._moved)
            self.sliders[f.name] = slider
        self.sky = self.figure.add_axes([0.06, share + 0.07, 0.5, 0.87 - share])
        self.dials = self.figure.add_axes([0.63, share + 0.07, 0.34, 0.87 - share])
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
        if self.original:
            controller = Original
        else:
            self.gains = replace(self.gains, **{f.name: picked[f.name] for f in knobs(Gains)})
            controller = lambda settings, states: Lander(settings, states, self.gains)
        first = START.copy()
        first[4] = np.radians(self.settings.start_tilt)
        starts = np.vstack([first, random_starts(self.settings, self.count - 1, 3)])
        self.flights = fly(controller, starts, self.settings, 4)
        self.feet = [f.feet for f in self.flights]
        self.landed = np.array([f.landed for f in self.flights])
        self.frames = max(len(f) for f in self.feet) // EVERY + 2
        self.frame, self.changed = 0, False
        self._set_up()

    def _set_up(self) -> None:
        self.sky.clear()
        self.dials.clear()
        self.sky.set(xlim=(-160, 160), ylim=(-12, 330), aspect="equal", xlabel="metres")
        self.sky.axhline(0, c="#777")
        self.sky.plot([-10, 10], [0, 0], c="white", lw=5)
        self.paths = [self.sky.plot([], [], c=BLUE if ok else RED, lw=0.8, alpha=0.6)[0] for ok in self.landed]
        (self.flame,) = self.sky.plot([], [], c="#ffb347", lw=4)
        (self.ship,) = self.sky.fill([0], [0], fc="white", ec="black", zorder=5)
        self.title = self.sky.set_title("")
        main = self.flights[0]
        self.full = max(self.settings.engine * 9.81, 1e-9)
        seconds = np.arange(len(main.thrust)) * DT
        self.dials.plot(seconds, 100 * main.thrust / self.full, c="#ffb347", label="engine power (%)")
        self.dials.plot(seconds, np.degrees(main.nozzle), c="#7be0c3", label="engine tilt (degrees)")
        self.dials.plot(seconds, np.degrees(main.tilt), c="white", label="rocket's tilt (degrees)")
        self.now = self.dials.axvline(0, c="white", lw=0.8)
        self.dials.set(xlabel="seconds", title="What the controller is doing (white rocket)", ylim=(-95, 105))
        self.dials.legend(loc="lower right", fontsize=8)

    def draw(self, frame: int) -> None:
        i = frame * EVERY
        for path, feet in zip(self.paths, self.feet):
            path.set_data(*feet[: i + 1 : 5].T)
        main, j = self.flights[0], min(i, len(self.feet[0]) - 1)
        tilt, foot = main.tilt[j], self.feet[0][j]
        turn = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
        self.ship.set_xy(SHAPE @ turn.T + foot)
        push = tilt + main.nozzle[j]
        reach = 0 if j == len(self.feet[0]) - 1 else 40 * main.thrust[j] / self.full
        self.flame.set_data(*np.array([foot, foot - reach * np.array([np.sin(push), np.cos(push)])]).T)
        self.now.set_xdata([j * DT] * 2)
        down = np.array([len(f) - 1 <= i for f in self.feet])
        self.title.set_text(
            f"{(down & self.landed).sum()} landed, {(down & ~self.landed).sum()} crashed, of {self.count}"
        )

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
        if path.suffix == ".gif":
            film = FuncAnimation(self.figure, self.tick, frames=self.frames + PAUSE // 2, init_func=lambda: None)
            film.save(path, PillowWriter(FPS), dpi=60)
        else:
            self.draw(self.frames - 1)
            self.figure.savefig(path, dpi=110)
        print(f"saved {path}")
