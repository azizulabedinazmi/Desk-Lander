"""The AI pilot: a small neural network that learned to land by trial and error (see train.py).

It gets no more than the LQR controller gets: the rocket's state, gravity, and what it asked for itself.
"""

from pathlib import Path

import numpy as np

from .flight import ARM, DT, WEAKEST, G, Settings

HOLD = 5  # steps it keeps each command for: 20 decisions a second
WEIGHTS = Path(__file__).with_name("pilot.npz")


def observe(s, gravity, wind, wind_before, last) -> np.ndarray:
    """What the network sees, scaled to about -1 to 1. Things that matter near the ground appear twice, once zoomed in."""
    x, vx, vy, tilt, spin = s[:, 0], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
    feet = x - ARM * np.sin(tilt)
    height = np.maximum(s[:, 1] - ARM * np.cos(tilt), 0)
    near = lambda v, size: np.clip(v / size, -3, 3)
    columns = [x / 50, near(feet, 8), height / 150 - 1, near(height, 20), near(height, 4), np.log1p(height) / 3 - 1]
    columns += [
        vx / 15,
        near(vx, 2),
        vy / 20 + 1,
        near(vy, 4),
        tilt / 0.4,
        near(tilt, 0.08),
        spin / 0.25,
        near(spin, 0.05),
    ]
    columns += [wind / 3, wind_before / 3, np.broadcast_to(gravity / 10, x.shape), last[:, 0], last[:, 1]]
    return np.stack(columns, 1)


def commands(action: np.ndarray, gravity, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """From the network's two numbers to thrust and engine tilt. Zero means hold the weight, engine straight."""
    strongest, furthest = settings.engine * G, np.radians(settings.nozzle)
    thrust = np.clip(gravity + 6 * action[:, 0], min(WEAKEST, strongest), strongest)
    return thrust, np.clip(action[:, 1], -1, 1) * furthest


class Pilot:
    def __init__(self, settings: Settings, states: np.ndarray, weights: Path | dict = WEIGHTS):
        if not isinstance(weights, dict):
            with np.load(weights) as f:
                weights = dict(f)
        self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(len(weights) // 2)]
        self.settings, self.calls = settings, 0
        n = len(states)
        self.last, self.wind, self.wind_before = np.zeros((n, 2)), np.zeros(n), np.zeros(n)
        self.speed = states[:, 2].copy()  # sideways speed at the last decision
        self.own = np.zeros(n)  # what our engine has added to it since

    def think(self, seen: np.ndarray) -> np.ndarray:
        for w, b in self.layers[:-1]:
            seen = np.tanh(seen @ w + b)
        w, b = self.layers[-1]
        return seen @ w + b

    def __call__(self, t: float, s: np.ndarray):
        if self.calls % HOLD == 0:
            if self.calls:
                self.wind_before, self.wind = self.wind, (s[:, 2] - self.speed - self.own) / (HOLD * DT)
            self.speed, self.own = s[:, 2].copy(), np.zeros(len(s))
            action = np.clip(
                self.think(observe(s, self.settings.gravity, self.wind, self.wind_before, self.last)), -3, 3
            )
            self.last = action
            self.thrust, self.nozzle = commands(action, self.settings.gravity, self.settings)
        self.calls += 1
        self.own = self.own + DT * self.thrust * np.sin(s[:, 4] + self.nozzle)
        return self.thrust, self.nozzle
