"""The controllers. `Lander` is this project's; `Original` is desk-rocket's logic, for comparison.

A controller only sees time, the rocket's state and what it asked for itself. It never sees the wind.
"""

from dataclasses import dataclass

import numpy as np

from .flight import ARM, DT, INERTIA, START, WEAKEST, G, Settings, knob


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Gains:
    feel_wind: float = knob(1.0, 0.0, 2.0, "Controller: how much it reacts to the wind it feels")
    care: float = knob(0.65, 0.05, 5.0, "Controller: how much it cares about landing exactly right")
    engine_cost: float = knob(1.0, 0.05, 10.0, "Controller: how much it avoids tilting the engine")
    brake_early: float = knob(1.1, 0.9, 1.5, "Controller: how early it brakes (1 = as late as possible)")
    touchdown: float = 1.0  # m/s it aims to land at
    tilt_cost: float = 0.45  # how much it avoids leaning on the way down
    gust_lasts: float = 1.2  # seconds it expects a gust to last


def steering_gains(push: float, furthest: float, seconds: float, gains: Gains) -> np.ndarray:
    """How hard to react to each error, for every moment before landing (row 0 is touchdown).

    This is a finite-horizon LQR. Sideways, a falling rocket is roughly a linear system:

        x' = speed      speed' = push * (tilt + nozzle) + wind      wind' = -wind / gust_lasts
        tilt' = spin    spin' = -(ARM * push / INERTIA) * nozzle

    Say how bad each error is at touchdown, then work backwards in time (the Riccati equation) to find the cheapest
    reaction at every earlier moment. It knows by itself to swing out, swing back and stand up before the ground.
    """
    A = np.zeros((5, 5))  # x, speed, tilt, spin, wind
    A[0, 1] = A[2, 3] = A[1, 4] = 1
    A[1, 2], A[4, 4] = push, -1 / gains.gust_lasts
    B = np.array([[0, push, 0, -ARM * push / INERTIA, 0]]).T
    A, B = np.eye(5) + A * DT, B * DT
    off_by = np.array([5.0, 1.2, np.radians(2.0), np.radians(4.0)])  # errors that are equally bad at touchdown
    P = np.diag(np.r_[gains.care / off_by**2, 0])
    Q = np.diag([0, 0, gains.tilt_cost / 0.35**2, 0, 0]) * DT  # 20 degrees of lean costs 1 per second
    R = gains.engine_cost / furthest**2 * DT  # so does an engine tilted all the way, however far that is
    rows = []
    for _ in range(int(seconds / DT) + 1):
        K = (B.T @ P @ A) / (R + B.T @ P @ B)
        rows.append(K[0])
        P = Q + A.T @ P @ (A - B @ K)
        P = (P + P.T) / 2
    return np.array(rows)


class Lander:
    """Brakes evenly all the way down, feels the wind, and steers with gains worked out backwards from the landing."""

    def __init__(self, settings: Settings, states: np.ndarray, gains: Gains = Gains()):
        self.settings, self.gains = settings, gains
        self.wind = np.zeros(len(states))
        self.expected = None  # sideways speed we'd have now if there were no wind
        braking = START[3] ** 2 / (2 * START[1])
        push = np.clip(settings.gravity + braking, min(WEAKEST, settings.engine * G), settings.engine * G)
        self.table = steering_gains(push, np.radians(settings.nozzle), 25.0, gains)

    def __call__(self, t: float, s: np.ndarray):
        g, gravity = self.gains, self.settings.gravity
        strongest, furthest = self.settings.engine * G, np.radians(self.settings.nozzle)
        weakest = min(WEAKEST, strongest)
        x, vx, vy, tilt, spin = s[:, 0], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
        height = np.maximum(s[:, 1] - ARM * np.cos(tilt), 0.05)

        # 1. Feel the wind: any sideways speed our own engine doesn't explain
        if self.expected is not None:
            self.wind += ((vx - self.expected) / DT - self.wind) * DT / 0.1

        # 2. Brake evenly, so the speed runs out at the ground. This also gives the time left
        fall = np.maximum(-vy, 0.0)
        brake = g.brake_early * (fall**2 - g.touchdown**2) / (2 * height)
        up = gravity + np.clip(brake, -0.5 * gravity, strongest)
        left = 2 * height / (fall + g.touchdown)

        # 3. Steer: look up how hard to react with this much time left
        k = self.table[np.clip((left / DT).astype(int), 0, len(self.table) - 1)]
        errors = np.c_[x, vx, tilt, spin, g.feel_wind * self.wind]
        nozzle = np.clip(-(k * errors).sum(1), -furthest, furthest)
        thrust = np.clip(up / np.maximum(np.cos(tilt + nozzle), 0.3), weakest, strongest)

        self.expected = vx + DT * thrust * np.sin(tilt + nozzle)
        return thrust, nozzle


class Original:
    """desk-rocket's controller: follow one fixed 13-second path, and correct any drift from it.

    Adapted from https://github.com/DylanTombs/desk-rocket (MIT, see NOTICE). Its simulation has no ground and ends at 13 s, so here it
    then sinks at 1 m/s until it touches down.
    """

    DURATION, LEVEL_OUT = 13.0, 2.4

    def __init__(self, settings: Settings, states: np.ndarray):
        self.settings = settings
        self.p0, self.v0 = states[:, :2], states[:, 2:4]

    def _plan(self, t: float):
        T = self.DURATION
        if t > T:
            still = np.zeros_like(self.p0)
            return still + [0, ARM - (t - T)], still + [0, -1.0], still
        s, d, v = t / T, np.array([0.0, ARM]) - self.p0, self.v0 * T
        a3, a4, a5 = 10 * d - 6 * v, -15 * d + 8 * v, 6 * d - 3 * v
        position = self.p0 + v * s + a3 * s**3 + a4 * s**4 + a5 * s**5
        speed = (v + 3 * a3 * s**2 + 4 * a4 * s**3 + 5 * a5 * s**4) / T
        return position, speed, (6 * a3 * s + 12 * a4 * s**2 + 20 * a5 * s**3) / T**2

    def __call__(self, t: float, s: np.ndarray):
        position, speed, acceleration = self._plan(t)
        drift = np.array([0.04, 0.8]) * (position - s[:, :2]) + np.array([0.4, 1.6]) * (speed - s[:, 2:4])
        want = acceleration + [0, self.settings.gravity] + drift
        across, up = want[:, 0], np.maximum(want[:, 1], 3.0)
        level = smooth((t - (self.DURATION - self.LEVEL_OUT)) / (self.LEVEL_OUT - 0.4))
        lean = np.clip(np.arctan2(across, up), -0.45, 0.45) * (1 - level)
        strongest = self.settings.engine * G
        thrust = np.clip(np.hypot(across, up), min(WEAKEST, strongest), strongest)
        turn = 3.0 * (s[:, 4] - lean) + 2.4 * s[:, 5]
        return thrust, turn * INERTIA / (ARM * thrust)
