"""The physics: a rocket falls tilted and off to one side, and a controller tries to land it.

Rigid body in 2D, about the size of a Starship upper stage. The engine can throttle and tilt, but it can't switch off or
burn below 25% of Earth weight. No air drag. The rocket, the starts and the landing rule match desk-rocket.
"""

from dataclasses import dataclass, field

import numpy as np

G = 9.81
LENGTH = 50.0  # m
ARM = 20.0  # m, from the centre of mass down to the engine
INERTIA = LENGTH**2 / 12  # per kg. Mass cancels out everywhere, so forces here are per kg too
WEAKEST = 0.25 * G
DT = 0.01
TIME_LIMIT = 40.0

# feet x, feet height, speed x, speed y, tilt, spin
START = np.array([75.0, 300.0, -8.0, -40.0, np.radians(-28), 0.0])
SPREAD = np.array([9, 6, 2, 2, np.radians(5), 0.02])


def knob(default, low, high, text):
    """A setting with a slider."""
    return field(default=default, metadata={"low": low, "high": high, "text": text})


@dataclass(frozen=True)
class Settings:
    gravity: float = knob(G, 1.0, 25.0, "Gravity (Earth 9.8, Mars 3.7, Moon 1.6)")
    wind: float = knob(0.0, 0.0, 10.0, "Gusts of wind (m/s² of push)")
    engine: float = knob(2.6, 0.8, 4.0, "Engine power (1 = just holds it up on Earth)")
    nozzle: float = knob(15.0, 1.0, 30.0, "How far the engine can tilt (degrees)")
    start_tilt: float = knob(-28.0, -80.0, 80.0, "Tilt at the start (degrees)")


@dataclass(frozen=True)
class Flight:
    """One flight, one row per time step, ending when the feet touch the ground."""

    states: np.ndarray  # centre of mass x, y, speed x, y, tilt, spin
    thrust: np.ndarray  # m/s²
    nozzle: np.ndarray  # radians
    touched: bool

    @property
    def tilt(self) -> np.ndarray:
        return self.states[:, 4]

    @property
    def feet(self) -> np.ndarray:
        return self.states[:, :2] - ARM * np.c_[np.sin(self.tilt), np.cos(self.tilt)]

    @property
    def landed(self) -> bool:
        """Touched down within 10 m of the target, upright and slow."""
        speed = np.hypot(*self.states[-1, 2:4])
        upright = abs(np.degrees(self.tilt[-1])) < 5
        return bool(self.touched and abs(self.feet[-1, 0]) < 10 and upright and speed < 3)


def gusts(count: int, strength: float, seed: int) -> np.ndarray:
    """A sideways push for every step (row) of every flight (column), changing smoothly about once a second."""
    knots = np.random.default_rng(seed).normal(0, strength, (int(TIME_LIMIT) + 2, count))
    at = np.arange(int(TIME_LIMIT / DT) + 1) * DT
    low = at.astype(int)
    part = (at - low)[:, None]
    return knots[low] * (1 - part) + knots[low + 1] * part


def random_starts(settings: Settings, count: int, seed: int) -> np.ndarray:
    first = START.copy()
    first[4] = np.radians(settings.start_tilt)
    return first + np.random.default_rng(seed).normal(0, 1, (count, 6)) * SPREAD


def fly(controller, starts: np.ndarray, settings: Settings = Settings(), seed: int = 0) -> list[Flight]:
    """Fly every start (a row each) at the same time.

    `controller(settings, states)` makes a pilot; `pilot(t, states)` gives thrust and nozzle angle for every rocket.
    """
    starts = np.atleast_2d(starts).astype(float)
    tilt = starts[:, 4:5]
    state = np.hstack([starts[:, :2] + ARM * np.hstack([np.sin(tilt), np.cos(tilt)]), starts[:, 2:]])
    pilot = controller(settings, state.copy())
    wind = gusts(len(starts), settings.wind, seed)
    strongest, furthest = settings.engine * G, np.radians(settings.nozzle)
    end, flying = np.zeros(len(starts), int), np.ones(len(starts), bool)
    history = []
    for step in range(len(wind)):
        thrust, nozzle = pilot(step * DT, state.copy())
        thrust = np.clip(thrust, min(WEAKEST, strongest), strongest)
        nozzle = np.clip(nozzle, -furthest, furthest)
        history.append(np.c_[state, thrust, nozzle])
        flying &= state[:, 1] - ARM * np.cos(state[:, 4]) > 0
        end[flying] = step + 1
        if not flying.any():
            break
        push = state[:, 4] + nozzle
        change = np.c_[
            state[:, 2:4],
            thrust * np.sin(push) + wind[step],
            thrust * np.cos(push) - settings.gravity,
            state[:, 5],
            -ARM * thrust * np.sin(nozzle) / INERTIA,
        ]
        state = np.where(flying[:, None], state + DT * change, state)
    history = np.stack(history)
    flights = []
    for k, last in enumerate(np.minimum(end, len(history) - 1)):
        h = history[: last + 1, k]
        flights.append(Flight(h[:, :6], h[:, 6], h[:, 7], not flying[k]))
    return flights


def possible(settings: Settings) -> bool:
    """Whether the engine is strong enough to stop the average rocket before the ground, even flying straight."""
    braking = START[3] ** 2 / (2 * START[1])
    return settings.engine * G > settings.gravity + braking
