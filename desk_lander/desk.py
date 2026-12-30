"""Find the desk in the solved video: its surface, its real size and the landing spot.

You give one frame, the landing spot, an outline around bare desk, and two points a known distance apart.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Cameras, read_frame


def follow(greys: list, start: int, point, tolerance: float = 0.5) -> dict[int, np.ndarray]:
    """Track one point both ways through the video, stopping where tracking back doesn't return to it."""
    height, width = greys[0].shape
    track = {start: np.asarray(point, float)}
    for step in (1, -1):
        here, n = np.float32([[point]]), start
        while 0 <= n + step < len(greys):
            there, ok, _ = cv2.calcOpticalFlowPyrLK(greys[n], greys[n + step], here, None, winSize=(21, 21), maxLevel=3)
            back, _, _ = cv2.calcOpticalFlowPyrLK(greys[n + step], greys[n], there, None, winSize=(21, 21), maxLevel=3)
            x, y = there[0, 0]
            if (
                not ok[0, 0]
                or np.linalg.norm(back - here) > tolerance
                or not (12 < x < width - 12 and 12 < y < height - 12)
            ):
                break
            here, n = there, n + step
            track[n] = there[0, 0].astype(float)
    return track


def triangulate(cameras: Cameras, track: dict[int, np.ndarray]) -> tuple[np.ndarray, float]:
    """The 3D point that best explains a track, ignoring outliers, and its typical error in pixels."""
    frames = np.array(sorted(track))
    seen = np.array([track[n] for n in frames])
    flat = (seen - cameras.K[:2, 2]) / cameras.K[0, 0]
    poses, keep = cameras.poses[frames], np.ones(len(frames), bool)
    for _ in range(4):
        rows = (poses[keep][:, :2] - flat[keep][:, :, None] * poses[keep][:, 2:]).reshape(-1, 4)
        point = np.linalg.lstsq(rows[:, :3], -rows[:, 3], rcond=None)[0]
        error = np.linalg.norm([cameras.project(n, point)[0] - s for n, s in zip(frames, seen)], axis=1)
        keep = error < max(1.2, 2 * np.median(error))
    return point, float(np.median(error))


def fit_plane(points: np.ndarray, eye: np.ndarray, rounds: int = 500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A point on the desk, the direction up from it, and which points agree. Tries many triples, keeps the best."""
    if len(points) < 12:
        raise ValueError("Too few details on the bare desk. Outline a bigger patch, or put some paper on it.")
    rng = np.random.default_rng(0)
    limit = 0.004 * np.linalg.norm(points.mean(0) - eye)
    best = np.zeros(len(points), bool)
    for _ in range(rounds):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if size > 1e-12:
            good = np.abs((points - a) @ normal) / size < limit
            best = good if good.sum() > best.sum() else best
    middle = points[best].mean(0)
    up = np.linalg.svd(points[best] - middle)[2][2]
    return middle, up * np.sign(up @ (eye - middle)), best


@dataclass(frozen=True)
class Desk:
    """The cameras in desk coordinates: metres, landing spot at 0, x to the right, y up, z towards you."""

    cameras: Cameras

    def save(self, work: Path) -> None:
        np.savez(work / "desk.npz", poses=self.cameras.poses, K=self.cameras.K)

    @classmethod
    def load(cls, work: Path) -> "Desk":
        with np.load(work / "desk.npz") as f:
            return cls(Cameras(f["poses"], f["K"]))


def find(work: Path, frame: int, spot, outline, ruler, metres: float) -> Desk:
    cameras = Cameras.load(work)
    with np.load(work / "cameras.npz") as f:
        cloud = f["points"]
    greys = [cv2.cvtColor(read_frame(work, n), cv2.COLOR_BGR2GRAY) for n in range(len(cameras.poses))]
    shape = np.float32(outline).reshape(-1, 1, 2)
    inside = [cv2.pointPolygonTest(shape, (float(x), float(y)), False) > 0 for x, y in cameras.project(frame, cloud)]
    eye, way = cameras.rays(frame, spot)
    middle, up, good = fit_plane(cloud[inside], eye)
    origin = eye + ((middle - eye) @ up) / (way[0] @ up) * way[0]

    ends = [triangulate(cameras, follow(greys, frame, p)) for p in ruler]
    scale = metres / np.linalg.norm(ends[0][0] - ends[1][0])
    flat = np.abs((cloud[inside][good] - middle) @ up) * scale * 1000
    print(f"desk: {good.sum()} of {len(good)} points agree, typically {np.median(flat):.1f} mm off a flat surface")
    print(
        f"ruler: ends tracked to {ends[0][1]:.2f} and {ends[1][1]:.2f} px; camera {np.linalg.norm(eye - origin) * scale:.2f} m away"
    )

    towards = eye - origin
    towards = towards - (towards @ up) * up
    towards = towards / np.linalg.norm(towards)
    axes = np.stack([np.cross(up, towards), up, towards], 1)
    turned = cameras.poses[:, :, :3] @ axes
    moved = scale * (cameras.poses[:, :, :3] @ origin + cameras.poses[:, :, 3])
    return Desk(Cameras(np.concatenate([turned, moved[:, :, None]], 2), cameras.K))


def drift(work: Path, desk: Desk, frame: int, spots) -> np.ndarray:
    """How far desk points slide from where the solved camera says they should be, in pixels, on every frame seen."""
    greys = [cv2.cvtColor(read_frame(work, n), cv2.COLOR_BGR2GRAY) for n in range(len(desk.cameras.poses))]
    off = []
    for spot in spots:
        eye, way = desk.cameras.rays(frame, spot)
        point = eye - eye[1] / way[0, 1] * way[0]
        for n, seen in follow(greys, frame, spot).items():
            off.append((n, np.linalg.norm(desk.cameras.project(n, point)[0] - seen)))
    return np.array(off)
