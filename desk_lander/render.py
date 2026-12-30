"""Flies the rocket onto the desk in every frame of the video."""

import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import picture
from .camera import FPS, Cameras, ffmpeg
from .control import Lander
from .desk import Desk
from .flight import DT, Flight, G, Settings, fly, random_starts

STARTS_AT = 125.0  # metres up when the clip begins
HOLD = 1.2  # seconds left after touchdown


@dataclass(frozen=True)
class Shot:
    work: Path
    cameras: Cameras
    flight: Flight
    frames: int
    metre: float  # one real rocket metre on the desk
    across: np.ndarray  # the way the rocket comes in from
    height: float  # of the rocket, on the desk

    @property
    def first(self) -> int:
        return int((self.flight.feet[:, 1] < STARTS_AT).argmax())

    @property
    def landing(self) -> int:
        """The video frame it touches down in."""
        return max(self.frames - 1 - int(HOLD * FPS), 1)

    @property
    def speed_up(self) -> float:
        return (len(self.flight.tilt) - 1 - self.first) * DT / (self.landing / FPS)

    def moment(self, n: int):
        """Feet, tilt, nozzle, exhaust direction, throttle and whether the engine burns, in video frame n."""
        last = len(self.flight.tilt) - 1
        i = int(round(self.first + min(n / self.landing, 1) * (last - self.first)))
        x, y = self.flight.feet[i] * self.metre
        tilt, push = self.flight.tilt[i], self.flight.tilt[i] + self.flight.nozzle[i]
        lean = lambda a: self.across * np.sin(a) + [0, np.cos(a), 0]
        feet = self.across * x + [0, max(y, 0), 0]
        return (
            feet,
            tilt,
            feet + lean(tilt) * 1.9 * self.metre,
            -lean(push),
            self.flight.thrust[i] / G,
            n < self.landing,
        )


def make_smoke(shot: Shot, seed: int = 2) -> list[np.ndarray]:
    """The puffs in every frame: kicked up where the jet hits the desk, thrown outwards, slowed, then fading."""
    rng, puffs, made, dt = np.random.default_rng(seed), np.zeros((0, 12)), [], 1 / FPS
    for n in range(shot.frames):
        _, _, nozzle, way, throttle, burning = shot.moment(n)
        reach = nozzle[1] / max(-way[1], 0.3)
        new = rng.poisson(16 * throttle * np.exp(-((reach / 0.10) ** 2))) if burning else 0
        a, speed = rng.uniform(0, 2 * np.pi, new), rng.uniform(0.15, 0.75, new)
        hit = nozzle + way * reach
        # position, size, thickness, which, turn, speed, age, life
        fresh = np.c_[
            hit[0] + 0.008 * np.cos(a), rng.uniform(0.002, 0.008, new), hit[2] + 0.008 * np.sin(a),
            rng.uniform(0.008, 0.014, new), rng.uniform(0.15, 0.36, new), rng.integers(0, 8, new),
            rng.uniform(0, 6.3, new), speed * np.cos(a), rng.uniform(0.01, 0.09, new), speed * np.sin(a),
            np.zeros(new), rng.uniform(0.7, 1.7, new),
        ]  # fmt: skip
        puffs = np.vstack([puffs, fresh])
        puffs[:, :3] += puffs[:, 7:10] * dt
        puffs[:, [7, 9]] *= np.exp(-5.0 * dt)
        puffs[:, 3] += 0.030 * dt * np.exp(-puffs[:, 10])
        puffs[:, 6] += 0.4 * dt * np.sign(puffs[:, 7])
        puffs[:, 10] += dt
        puffs = puffs[puffs[:, 10] < puffs[:, 11]]
        shown = puffs[:, :7].copy()
        shown[:, 4] *= np.minimum(puffs[:, 10] / 0.08, 1) * (1 - puffs[:, 10] / puffs[:, 11]) ** 1.2
        made.append(shown)
    return made


def draw(shot: Shot, n: int, puffs: np.ndarray) -> np.ndarray:
    frame = cv2.imread(str(shot.work / "full" / f"{n + 1:04d}.jpg"))
    view = picture.Picture.of(frame, shot.cameras, n)
    feet, tilt, nozzle, way, throttle, burning = shot.moment(n)
    rng = np.random.default_rng(n)
    points, faces, colours = picture.rocket(shot.height)
    placed = picture.turned(points, tilt, shot.across) + feet
    power = throttle * rng.uniform(0.85, 1.15) if burning else 0.0
    fire = nozzle + way * 0.02
    fire[1] = max(fire[1], 0.004)

    view.ring(10 * shot.metre)
    view.shadow(placed, faces, feet[1])
    if burning:
        view.glow(fire, power)
    eye, _ = shot.cameras.rays(n, np.zeros(2))
    behind = ((puffs[:, :3] - feet) @ ((eye - feet) * [1, 0, 1])) < 0
    view.smoke(puffs[behind], fire, power)
    if burning:
        view.flame(nozzle, way, throttle, rng)
    view.solid(placed, faces, colours, fire if burning else None, power)
    view.smoke(puffs[~behind], fire, power)
    return view.finished()


def _job(job) -> bytes:
    cv2.setNumThreads(1)
    return draw(*job).tobytes()


def plan(
    work: Path, desk: Desk, settings: Settings, height: float, direction: float, pilot=Lander, seed: int = 3
) -> Shot:
    """The shot, with cameras scaled up to the size of the full pictures."""
    names = list((work / "full").glob("*.jpg"))
    big, small = (cv2.imread(str(work / f / "0001.jpg")).shape[1] for f in ("full", "frames"))
    K = desk.cameras.K * np.array([[big / small], [big / small], [1]])
    flight = fly(pilot, random_starts(settings, 1, seed), settings, seed + 1)[0]
    a = np.radians(direction)
    across = np.array([np.cos(a), 0, np.sin(a)])
    return Shot(work, Cameras(desk.cameras.poses, K), flight, len(names), height / 54, across, height)


def render(shot: Shot, out: Path, workers: int = 6) -> None:
    smoke = make_smoke(shot)
    h, w = cv2.imread(str(shot.work / "full" / "0001.jpg")).shape[:2]
    cmd = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS)]
    cmd += ["-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, shot.frames, workers * 4):  # a few at a time, to keep memory low
            jobs = [(shot, n, smoke[n]) for n in range(start, min(start + workers * 4, shot.frames))]
            for data in pool.map(_job, jobs):
                encoder.stdin.write(data)
            print(f"\rframe {start + len(jobs)} of {shot.frames}", end="", flush=True)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg couldn't write the video")
    print(f"\nsaved {out}")
