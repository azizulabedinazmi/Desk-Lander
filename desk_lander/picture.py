"""Draws the rocket, its shadow, its flame and its smoke into one video frame. Everything is in metres on the desk."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .camera import Cameras

SHARP = 3  # the rocket is drawn this many times bigger, then shrunk, for clean edges
LIGHT = np.array([-0.40, 1.0, 0.15])  # towards the room's light, for the shadow
SIDE = np.array([-0.70, 0.45, 0.55])  # where light reaches the rocket's side from: the lamp and the pale wall
WHITE, DARK, GREY, RED = (0.86, 0.87, 0.89), (0.10, 0.10, 0.12), (0.42, 0.43, 0.46), (0.75, 0.12, 0.10)


def _revolve(profile, colour, sides: int = 56):
    """A round part from (radius, height) pairs."""
    profile, a = np.array(profile, float), np.arange(sides) * 2 * np.pi / sides
    ring = np.stack([np.cos(a), np.zeros(sides), np.sin(a)], 1)
    points = np.concatenate([ring * r + [0, y, 0] for r, y in profile])
    here, there = np.arange(sides), (np.arange(sides) + 1) % sides
    faces = [np.stack([here, there, there + sides, here + sides], 1) + sides * k for k in range(len(profile) - 1)]
    return points, np.concatenate(faces), colour


def _plate(corners, thick: float, angle: float, colour):
    """A flat plate standing out from the body: corners are (out, up) pairs."""
    corners, n = np.array(corners, float), len(corners)
    sides = [np.c_[corners, np.full(n, z)] for z in (-thick / 2, thick / 2)]
    points = np.vstack(sides) @ np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    k = np.arange(n)
    edge = np.stack([k, (k + 1) % n, (k + 1) % n + n, k + n], 1)
    return points, np.vstack([edge, [[0, 1, 2, 3], [4, 5, 6, 7]]]), colour


def rocket(height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Corners, four-sided faces and face colours. Its feet stand at 0 and it's `height` tall."""
    nose = [
        (4.5 * np.sqrt(1 - s**2) * (1 - 0.12 * s) + 0.02, 38 + 16 * s) for s in np.sin(np.linspace(0, np.pi / 2, 18))
    ]
    parts = [
        _revolve([(1.0, 4.4), (1.5, 3.4), (2.3, 1.8)], DARK),
        _revolve([(0.1, 4.2), (4.5, 4.2), (4.5, 7)], DARK),
        _revolve([(4.5, y) for y in (7, 12, 17, 22, 27)], WHITE),
        _revolve([(4.53, 27), (4.53, 28.2)], RED),
        _revolve([(4.5, 28.2), (4.5, 34)], WHITE),
        _revolve([(4.53, 34), (4.53, 36)], DARK),
        _revolve([(4.5, 36), *nose], WHITE),
    ]
    for a in np.pi / 4 + np.arange(4) * np.pi / 2:
        parts.append(_plate([(4.2, 13), (4.2, 10.5), (8.2, 0.4), (9.0, 0.4)], 0.9, a, GREY))
        parts.append(_plate([(7.6, 0), (9.8, 0), (9.6, 0.7), (7.8, 0.7)], 2.0, a, DARK))
        parts.append(_plate([(4.4, 31), (7.4, 31.4), (7.4, 33.4), (4.4, 33.4)], 0.5, a, GREY))
    points, faces, colours, count = [], [], [], 0
    for p, f, c in parts:
        points.append(p)
        faces.append(f + count)
        colours.append(np.tile(c, (len(f), 1)))
        count += len(p)
    return np.concatenate(points) * height / 54, np.concatenate(faces), np.concatenate(colours)


def turned(points: np.ndarray, tilt: float, across: np.ndarray) -> np.ndarray:
    """Points leaned by `tilt` towards `across`."""
    x, y, z = np.cross([0, 1, 0], across)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return points @ (np.eye(3) + np.sin(tilt) * k + (1 - np.cos(tilt)) * k @ k).T


@dataclass
class Picture:
    """One frame, 0 to 1 in linear light so that lamps and flames add up as they do in real life."""

    image: np.ndarray
    cameras: Cameras
    n: int

    @classmethod
    def of(cls, frame_bgr: np.ndarray, cameras: Cameras, n: int) -> "Picture":
        return cls((frame_bgr[..., ::-1].astype("f4") / 255) ** 2.2, cameras, n)

    def finished(self) -> np.ndarray:
        """Back to normal 8-bit colour. Very bright light fades to white instead of clipping."""
        x = np.maximum(self.image, 0)
        x = np.where(x > 0.8, 1 - 0.2 * np.exp(-(x - 0.8) / 0.2), x)
        return (np.clip(x ** (1 / 2.2), 0, 1) * 255 + 0.5).astype("u1")

    def _see(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pose = self.cameras.poses[self.n]
        return self.cameras.project(self.n, points), points @ pose[2, :3] + pose[2, 3]

    def _pixels_per_metre(self, depth):
        return self.cameras.K[0, 0] / depth

    def _window(self, low, high):
        """The part of the frame between two corners, or None when it's off the picture."""
        h, w = self.image.shape[:2]
        x0, y0 = max(int(low[0]), 0), max(int(low[1]), 0)
        x1, y1 = min(int(high[0]) + 1, w), min(int(high[1]) + 1, h)
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def _desk_under(self) -> np.ndarray:
        """The desk position behind every pixel."""
        h, w = self.image.shape[:2]
        y, x = np.mgrid[:h, :w].astype("f4") + 0.5
        eye, _ = self.cameras.rays(self.n, np.zeros(2))
        K = self.cameras.K
        way = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[0, 0], np.ones_like(x)], -1)
        way = way @ self.cameras.poses[self.n][:, :3].astype("f4")
        reach = np.where(way[..., 1] < -1e-3, -eye[1] / np.minimum(way[..., 1], -1e-3), 1e3)
        return eye[[0, 2]].astype("f4") + reach[..., None] * way[..., [0, 2]]

    def ring(self, radius: float) -> None:
        """The landing target, painted on the desk."""
        x = self._desk_under()
        r, edge = np.hypot(x[..., 0], x[..., 1]), 0.0011
        paint = np.clip((edge - np.abs(r - radius)) / 0.0005 + 0.5, 0, 1)
        cross = np.minimum(np.abs(x[..., 0]), np.abs(x[..., 1]))
        paint = np.maximum(paint, np.clip((edge * 0.7 - cross) / 0.0005 + 0.5, 0, 1) * (r < radius * 0.35))
        self.image += (0.72 * self.image.max(-1, keepdims=True) + 0.30 - self.image) * paint[..., None] * 0.85

    def shadow(self, points: np.ndarray, faces: np.ndarray, height: float) -> None:
        """Darkest and sharpest when the rocket stands on the desk."""
        flat = points - points[:, 1:2] * LIGHT / LIGHT[1]
        p, _ = self._see(flat)
        mask = np.zeros(self.image.shape[:2], "u1")
        for f in p[faces]:
            cv2.fillConvexPoly(mask, (f * 16).astype("i4"), 255, cv2.LINE_AA, 4)
        size = self._pixels_per_metre(np.linalg.norm(self.cameras.poses[self.n][:, 3]))
        soft = cv2.GaussianBlur(mask.astype("f4") / 255, (0, 0), size * (0.003 + 0.18 * height))
        self.image *= 1 - 0.62 * np.exp(-height / 0.16) * soft[..., None]

    def glow(self, source: np.ndarray, power: float) -> None:
        """Orange light from the flame on the desk."""
        x = self._desk_under()
        up = max(source[1], 0) + 0.02
        away = (x[..., 0] - source[0]) ** 2 + (x[..., 1] - source[2]) ** 2 + up**2
        light = power * 0.0022 * up / away**1.5 * 0.25
        self.image *= 1 + np.minimum(light, 6.0)[..., None] * np.array([1.0, 0.50, 0.20], "f4")

    def solid(self, points, faces, colours, fire: np.ndarray | None, power: float) -> None:
        """The rocket: far faces first, near ones on top, lit by the room and by its own flame."""
        p, depth = self._see(points)
        area = self._window(p.min(0) - 2, p.max(0) + 2)
        if area is None:
            return
        x0, y0, x1, y1 = area
        corners = points[faces]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        middle = corners.mean(1)
        eye, _ = self.cameras.rays(self.n, np.zeros(2))
        view = eye - middle
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        normal *= np.sign((normal * view).sum(1, keepdims=True))
        light = SIDE / np.linalg.norm(SIDE)
        half = light + view
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        lit = 0.17 + 0.06 * normal[:, 1] + 0.78 * np.maximum(normal @ light, 0)
        paint = colours**2.2 * lit[:, None] + 0.22 * np.maximum((normal * half).sum(1), 0)[:, None] ** 40
        if fire is not None:
            to = fire - middle
            far = np.linalg.norm(to, axis=1, keepdims=True)
            warm = power * np.maximum((normal * to / far).sum(1, keepdims=True) + 0.25, 0) * 0.0006 / (far**2 + 0.0004)
            paint = paint + colours**2.2 * warm * np.array([1.0, 0.45, 0.15])
        layer = np.zeros(((y1 - y0) * SHARP, (x1 - x0) * SHARP, 4), "f4")
        big = ((p - [x0, y0]) * SHARP * 16).astype("i4")
        for i in np.argsort(-depth[faces].mean(1)):
            cv2.fillConvexPoly(layer, big[faces[i]], (*map(float, paint[i]), 1.0), cv2.LINE_8, 4)
        small = cv2.GaussianBlur(cv2.resize(layer, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), (0, 0), 0.6)
        spot = self.image[y0:y1, x0:x1]
        spot *= 1 - small[..., 3:]
        spot += small[..., :3]

    def flame(self, nozzle: np.ndarray, way: np.ndarray, throttle: float, rng) -> None:
        """A jet of glowing blobs: white-hot at the engine, orange at the tip, spreading where it hits the desk."""
        glow = np.zeros_like(self.image)
        length = 0.085 * throttle**0.6 * rng.uniform(0.9, 1.1)
        for s in np.linspace(0, 1, 60):
            point = nozzle + way * length * s
            wide = 0.0042 + 0.0040 * s**0.7
            if point[1] < 0.001:  # the desk is in the way, so it runs outwards
                over = (0.001 - point[1]) / max(-way[1], 0.3)
                a = rng.uniform(0, 2 * np.pi)
                point = np.array([point[0] + over * np.cos(a), 0.002, point[2] + over * np.sin(a)])
            point = point + rng.normal(0, 0.0011 * s, 3)
            (x, y), z = (v[0] for v in self._see(point[None]))
            r = wide * self._pixels_per_metre(z)
            area = self._window((x - 3 * r, y - 3 * r), (x + 3 * r, y + 3 * r))
            if area is None:
                continue
            x0, y0, x1, y1 = area
            gy, gx = np.mgrid[y0:y1, x0:x1].astype("f4")
            blob = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (0.9 * r * r))
            ring = 1 + 0.5 * np.cos(s * 2 * np.pi * 5) * np.exp(-3 * s)  # shock diamonds
            hot = np.array([1.0, 0.62 * (1 - s) + 0.26, 0.55 * (1 - s) ** 2 + 0.05], "f4")
            glow[y0:y1, x0:x1] += (blob * (0.42 * (1 - s) ** 1.1 + 0.02) * ring)[..., None] * hot
        size = self._pixels_per_metre(np.linalg.norm(self.cameras.poses[self.n][:, 3]))
        small = cv2.resize(glow, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), size * 0.012 / 4), glow.shape[1::-1])
        self.image += 1.3 * glow + 0.35 * halo

    def smoke(self, puffs: np.ndarray, fire: np.ndarray, power: float) -> None:
        """Soft puffs, far ones first. Each row: x, y, z, size, thickness, which picture, turn."""
        if not len(puffs):
            return
        p, depth = self._see(puffs[:, :3])
        for i in np.argsort(-depth):
            r = puffs[i, 3] * self._pixels_per_metre(depth[i])
            area = self._window(p[i] - r, p[i] + r)
            if area is None or r < 1:
                continue
            x0, y0, x1, y1 = area
            puff = PUFFS[int(puffs[i, 5]) % len(PUFFS)]
            c, s = np.cos(puffs[i, 6]) * 64 / r, np.sin(puffs[i, 6]) * 64 / r
            m = np.float32(
                [
                    [c, -s, 64 + c * (x0 - p[i, 0]) - s * (y0 - p[i, 1])],
                    [s, c, 64 + s * (x0 - p[i, 0]) + c * (y0 - p[i, 1])],
                ]
            )
            thick = cv2.warpAffine(puff, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            alpha = (thick * puffs[i, 4])[..., None]
            shade = 0.30 + 0.10 * np.linspace(1, -1, y1 - y0, dtype="f4")[:, None, None]
            near = power * 0.0012 / (((puffs[i, :3] - fire) ** 2).sum() + 0.0012)
            colour = shade * np.array([1.0, 0.97, 0.94], "f4") + near * np.array([0.9, 0.40, 0.14], "f4")
            spot = self.image[y0:y1, x0:x1]
            spot += (colour - spot) * alpha


def _puffs(count: int = 8) -> list[np.ndarray]:
    """Small pictures of smoke: a soft ball with a lumpy edge."""
    rng, made = np.random.default_rng(5), []
    y, x = np.mgrid[:128, :128] / 64 - 1
    for _ in range(count):
        lumps = sum(
            w * (n := gaussian_filter(rng.normal(size=(128, 128)), b)) / n.std()
            for w, b in ((0.22, 14), (0.13, 6), (0.06, 3))
        )
        ball = np.clip(1 - np.hypot(x, y) * 1.12 + 0.55 * lumps * (1 - np.hypot(x, y)), 0, 1)
        made.append((ball**1.4 * np.clip((1 - np.hypot(x, y)) * 5, 0, 1)).astype("f4"))
    return made


PUFFS = _puffs()
