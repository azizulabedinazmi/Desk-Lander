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


def steering_gains(burn: np.ndarray, furthest: float, gains, spring: np.ndarray | None = None) -> np.ndarray:
    """How hard to react to each error, for every moment before landing (row 0 is touchdown).

    `burn` is how hard the engine will push at each of those moments: it steers better when it pushes harder.

    This is a finite-horizon LQR. Sideways, a falling rocket is roughly a linear system:

        x' = speed      speed' = push * (tilt + nozzle) + wind      wind' = -wind / gust_lasts
        tilt' = spin    spin' = -(ARM * push / INERTIA) * nozzle

    Say how bad each error is at touchdown, then work backwards in time (the Riccati equation) to find the cheapest
    reaction at every earlier moment. It knows by itself to swing out, swing back and stand up before the ground.

    `spring` corrects `push` in the speed equation when the planned path itself leans a lot (its cosine).
    """
    off_by = np.array([5.0, 1.2, np.radians(2.0), np.radians(4.0)])  # errors that are equally bad at touchdown
    P = np.diag(np.r_[gains.care / off_by**2, 0])
    Q = np.diag([0, 0, gains.tilt_cost / 0.35**2, 0, 0]) * DT  # 20 degrees of lean costs 1 per second
    R = gains.engine_cost / furthest**2 * DT  # so does an engine tilted all the way, however far that is
    rows = []
    for push, side in zip(burn, burn if spring is None else burn * spring, strict=True):
        A = np.eye(5)  # x, speed, tilt, spin, wind
        A[0, 1] = A[2, 3] = A[1, 4] = DT
        A[1, 2], A[4, 4] = side * DT, 1 - DT / gains.gust_lasts
        B = np.array([[0, side, 0, -ARM * push / INERTIA, 0]]).T * DT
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
        self.table = steering_gains(np.full(int(25 / DT) + 1, push), np.radians(settings.nozzle), gains)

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


@dataclass(frozen=True)
class LateGains:
    feel_wind: float = knob(1.0, 0.0, 2.0, "Controller: how much it reacts to the wind it feels")
    care: float = knob(0.44, 0.05, 5.0, "Controller: how much it cares about landing exactly right")
    brake: float = knob(12.2, 3.0, 16.0, "Controller: how hard it brakes at the end (m/s²)")
    coast: float = knob(0.35, 0.1, 0.6, "Controller: how hard it burns while still falling (1 = all it has)")
    engine_cost: float = 1.0
    touchdown: float = 1.0  # m/s it aims to land at
    tilt_cost: float = 0.106
    gust_lasts: float = 0.61


class LateLander:
    """Falls fast on a small burn, then brakes late and hard.

    It first plans one path for the average start, with the real physics and the engine's real limits. In flight the LQR
    only corrects what differs from that path.
    """

    KNOTS, STEP = 12, 0.05  # the planned engine tilt is a line through this many points; seconds per planning step

    def __init__(self, settings: Settings, states: np.ndarray, gains: LateGains = LateGains()):
        self.settings, self.gains = settings, gains
        self.wind, self.expected = np.zeros(len(states)), None
        gravity, self.strongest = settings.gravity, settings.engine * G
        self.weakest, self.furthest = min(WEAKEST, self.strongest), np.radians(settings.nozzle)
        # Brake as hard as asked, with 15% of the engine in reserve, but never less than the average start needs
        needed = 1.1 * START[3] ** 2 / (2 * START[1])
        brake = max(min(gains.brake, 0.85 * self.strongest - gravity), needed)
        self.brake = max(min(brake, self.strongest - gravity), 0.1)
        coast = min(gains.coast * self.strongest, gravity + 0.6 * needed)  # never so hard that it stops in mid-air
        self.coast = float(np.clip(coast, self.weakest, self.strongest))
        self.gain = gravity - self.coast  # how fast it speeds up while coasting
        if abs(self.gain) < 0.05:
            self.gain = 0.05
        # Braking late leaves little time to steer. If no path like that can be flown, brake earlier and more gently
        # The plan keeps 30% of the engine's tilt in reserve for corrections, less only as a last resort
        hardest, best, self.wishes = self.brake, None, np.zeros(self.KNOTS)
        steady = 0.98 * START[3] ** 2 / (2 * START[1])  # so gentle that it has to brake all the way down
        for part, self.share in ((1, 0.7), (0.6, 0.7), (0.3, 0.7), (0, 0.7), (0, 0.95)):
            self.brake = max(part * hardest, min(needed, hardest)) if part else min(steady, hardest)
            self._plan()
            if best is None or self.missed < 0.7 * best[0]:
                best = (self.missed, self.brake, self.path, self.table)
            if self.missed < 1:
                break
        self.missed, self.brake, self.path, self.table = best

    def times(self, height, fall):
        """Seconds until it has to brake, and seconds of braking after that."""
        a, b, end = 0.5 / self.gain, 0.5 / self.brake, self.gains.touchdown
        top = np.sqrt(np.maximum((height + a * fall**2 + b * end**2) / (a + b), end**2))  # speed when braking starts
        wait = np.maximum((top - fall) / self.gain, 0)
        return wait, np.where(wait <= 0, 2 * height / (fall + end), (top - end) / self.brake)

    def throttle(self, s, nozzle, wait):
        """A steady small burn, then whatever brings the speed to `touchdown` exactly at the ground."""
        height = np.maximum(s[:, 1] - ARM * np.cos(s[:, 4]), 0.05)
        fall = np.maximum(-s[:, 3], 0.0)
        brake = np.clip(
            (fall**2 - self.gains.touchdown**2) / (2 * height), -0.5 * self.settings.gravity, self.strongest
        )
        hard = (self.settings.gravity + brake) / np.maximum(np.cos(s[:, 4] + nozzle), 0.3)
        return np.clip(np.where(wait > 0, self.coast, hard), self.weakest, self.strongest)

    def left(self, s):
        wait, stop = self.times(np.maximum(s[:, 1] - ARM * np.cos(s[:, 4]), 0.05), np.maximum(-s[:, 3], 0.0))
        return wait, wait + stop

    def _try(self, wishes: np.ndarray, steps: int):
        """Fly the average start without wind, once for each row of planned engine tilts."""
        first = START.copy()
        first[4] = np.radians(self.settings.start_tilt)
        s = np.tile(first, (len(wishes), 1))
        s[:, 0] += ARM * np.sin(first[4])
        s[:, 1] += ARM * np.cos(first[4])
        at = np.linspace(0, self.KNOTS - 1, steps)
        low = np.minimum(at.astype(int), self.KNOTS - 2)
        tilts = self.share * self.furthest * np.tanh(wishes[:, low] * (1 - at + low) + wishes[:, low + 1] * (at - low))
        path = []
        for k in range(steps):
            nozzle = tilts[:, k]
            wait, left = self.left(s)
            thrust = self.throttle(s, nozzle, wait)
            path.append(np.c_[s, nozzle, thrust, left, wait])
            push = s[:, 4] + nozzle
            spin = s[:, 5] - self.STEP * ARM * thrust * np.sin(nozzle) / INERTIA
            speed = s[:, 2:4] + self.STEP * np.c_[thrust * np.sin(push), thrust * np.cos(push) - self.settings.gravity]
            s = np.c_[
                s[:, :2] + self.STEP * (s[:, 2:4] + speed) / 2, speed, s[:, 4] + self.STEP * (s[:, 5] + spin) / 2, spin
            ]
        return s, np.stack(path, 1)

    def _misses(self, wishes: np.ndarray, steps: int) -> np.ndarray:
        """Everything the plan should make small, one row per try."""
        end, path = self._try(wishes, steps)
        burning = path[:, :, 9] <= 0
        lean = 0.6 * path[:, :, 4] / 0.17 * burning / np.sqrt(steps)
        last = np.c_[end[:, 0], end[:, 2] / 0.3, np.degrees(end[:, 4]), np.degrees(end[:, 5]) / 2]
        return np.c_[last, lean, 0.1 * wishes, 0.1 * np.diff(wishes, axis=1)]

    def _plan(self) -> None:
        """Find engine tilts that land the average start (Levenberg-Marquardt), then the LQR around that path."""
        height, fall = np.array([START[1]]), np.array([-START[3]])
        steps = max(int(sum(self.times(height, fall))[0] / self.STEP), 20)
        damping, nudge = 0.1, 1e-4
        starts = np.array([np.zeros(self.KNOTS), self.wishes])
        misses = self._misses(starts, steps)
        best = int(np.argmin((misses**2).sum(1)))
        wishes, now = starts[best], misses[best]
        for _ in range(40):
            slope = (self._misses(wishes + nudge * np.eye(self.KNOTS), steps) - now).T / nudge
            tries = [damping * f for f in (0.1, 1, 10, 100, 1000)]
            square = slope.T @ slope
            moves = [np.linalg.solve(square + d * np.eye(self.KNOTS), -slope.T @ now) for d in tries]
            rows = wishes + np.clip(np.array(moves), -1, 1)
            misses = self._misses(rows, steps)
            best = int(np.argmin((misses**2).sum(1)))
            better = (now**2).sum() - (misses[best] ** 2).sum()
            if better <= 1e-3 * (now**2).sum():
                break
            wishes, now, damping = rows[best], misses[best], float(np.clip(tries[best], 1e-6, 1e3))
        self.missed, self.wishes = float(np.linalg.norm(now[:4])), wishes
        path = self._try(wishes[None], steps)[1][0]
        moments = np.arange(int(max(path[0, 8], 1) / DT) + 2) * DT
        order = np.argsort(path[:, 8])
        look = lambda column: np.interp(moments, path[order, 8], path[order, column])
        self.path = np.stack([look(c) for c in (0, 2, 4, 5, 6)], 1)  # x, speed, tilt, spin, engine tilt
        gains = steering_gains(look(7), self.furthest, self.gains, np.cos(look(4) + look(6)))
        self.table = gains

    def __call__(self, t: float, s: np.ndarray):
        if self.expected is not None:
            self.wind += ((s[:, 2] - self.expected) / DT - self.wind) * DT / 0.1
        wait, left = self.left(s)
        i = np.clip((left / DT).astype(int), 0, len(self.table) - 1)
        off = np.c_[s[:, [0, 2, 4, 5]] - self.path[i, :4], self.gains.feel_wind * self.wind]
        nozzle = np.clip(self.path[i, 4] - (self.table[i] * off).sum(1), -self.furthest, self.furthest)
        thrust = self.throttle(s, nozzle, wait)
        self.expected = s[:, 2] + DT * thrust * np.sin(s[:, 4] + nozzle)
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
