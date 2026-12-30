"""Work out where the phone was in every frame, using only the picture.

`extract_frames` turns the video into pictures. `solve` recovers the camera path with COLMAP (structure from motion):
it finds the same small details in many frames and works out which camera positions explain how they moved.
"""

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FPS = 30


def ffmpeg() -> str:
    """The ffmpeg on the PATH, or the one that comes with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_frames(video: Path, folder: Path, long_side: int = 1280) -> int:
    """Save the video as numbered pictures at 30 fps. Returns how many."""
    about = subprocess.run(
        [ffmpeg(), "-hide_banner", "-i", str(video)], capture_output=True, text=True, errors="replace"
    )
    if "Video:" not in about.stderr:
        raise ValueError(f"{video} has no video in it")
    filters = [f"fps={FPS}"]
    if re.search("arib-std-b67|smpte2084", about.stderr):  # HDR phone video needs converting to normal colours
        filters += ["zscale=t=linear:npl=100", "format=gbrpf32le", "zscale=p=bt709", "tonemap=hable:desat=0"]
        filters += ["zscale=t=bt709:m=bt709:r=tv", "format=yuv420p"]
    filters += [f"scale={long_side}:{long_side}:force_original_aspect_ratio=decrease:force_divisible_by=2"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    cmd = [ffmpeg(), "-v", "error", "-y", "-i", str(video), "-vf", ",".join(filters)]
    subprocess.run([*cmd, "-q:v", "2", str(folder / "%04d.jpg")], check=True)
    return len(list(folder.glob("*.jpg")))


def fill_gaps(known: np.ndarray, poses: np.ndarray, count: int) -> np.ndarray:
    """Camera poses for every frame, blending between the solved ones."""
    centres = -np.einsum("nji,nj->ni", poses[:, :, :3], poses[:, :, 3])
    frames = np.clip(np.arange(count), known[0], known[-1])
    turn = Slerp(known, Rotation.from_matrix(poses[:, :, :3]))(frames).as_matrix()
    centre = np.stack([np.interp(frames, known, centres[:, a]) for a in range(3)], 1)
    return np.concatenate([turn, -np.einsum("nij,nj->ni", turn, centre)[:, :, None]], 2)


def solve(work: Path, every: int = 2) -> None:
    """Find the camera path and save it to cameras.npz. Solves every n-th frame and blends the rest."""
    import pycolmap

    names = sorted(p.name for p in (work / "frames").glob("*.jpg"))
    use = names[::every]
    height, width = cv2.imread(str(work / "frames" / names[0])).shape[:2]
    database, sparse = work / "colmap.db", work / "sparse"
    database.unlink(missing_ok=True)
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir()

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_PINHOLE"  # phones already straighten their video
    reader.camera_params = f"{0.86 * max(width, height)},{width / 2},{height / 2}"  # first guess, refined below
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = 3000
    extraction.sift.peak_threshold = 0.0035  # plain walls and wood have few details, so accept faint ones
    pycolmap.extract_features(
        database,
        work / "frames",
        image_names=use,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extraction,
    )
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = 6
    pairing.quadratic_overlap = True
    pycolmap.match_sequential(database, pairing_options=pairing)
    models = pycolmap.incremental_mapping(database, work / "frames", sparse)
    if not models:
        raise RuntimeError("Couldn't work out the camera. Film again, moving sideways more, with objects on the desk.")
    model = max(models.values(), key=lambda m: m.num_reg_images())
    if model.num_reg_images() < 0.8 * len(use):
        raise RuntimeError(f"Only {model.num_reg_images()} of {len(use)} frames solved. Film slower.")

    solved = sorted((names.index(i.name), i.cam_from_world().matrix()) for i in model.images.values() if i.has_pose)
    known = np.array([n for n, _ in solved])
    poses = fill_gaps(known, np.stack([p for _, p in solved]), len(names))
    focal, cx, cy = next(iter(model.cameras.values())).params
    points = np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 6 and p.error < 1.0])
    K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    np.savez(work / "cameras.npz", poses=poses, K=K, points=points, known=known)
    print(f"camera solved: {len(known)} of {len(use)} frames, {model.compute_mean_reprojection_error():.2f} px error")


@dataclass(frozen=True)
class Cameras:
    poses: np.ndarray  # (frames, 3, 4), world to camera
    K: np.ndarray

    @classmethod
    def load(cls, work: Path) -> "Cameras":
        with np.load(work / "cameras.npz") as f:
            return cls(f["poses"], f["K"])

    def rays(self, frame: int, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera centre, and the direction it sees each pixel in."""
        R, t = self.poses[frame][:, :3], self.poses[frame][:, 3]
        return -t @ R, np.c_[
            (np.atleast_2d(pixels) - self.K[:2, 2]) / self.K[0, 0], np.ones(len(np.atleast_2d(pixels)))
        ] @ R

    def project(self, frame: int, points: np.ndarray) -> np.ndarray:
        """Where 3D points appear in a frame, in pixels."""
        c = np.atleast_2d(points) @ self.poses[frame][:, :3].T + self.poses[frame][:, 3]
        return c[:, :2] / c[:, 2:] * self.K[0, 0] + self.K[:2, 2]


def read_frame(work: Path, n: int) -> np.ndarray:
    image = cv2.imread(str(work / "frames" / f"{n + 1:04d}.jpg"))
    if image is None:
        raise FileNotFoundError(f"frame {n + 1} is missing from {work / 'frames'}")
    return image
