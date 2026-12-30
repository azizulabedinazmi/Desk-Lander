"""The desk maths, checked on a made-up camera moving over a made-up desk."""

import numpy as np
import pytest

from desk_lander.camera import Cameras, fill_gaps
from desk_lander.desk import fit_plane, triangulate


@pytest.fixture
def cameras():
    poses = []
    for x in np.linspace(-0.3, 0.3, 20):
        eye = np.array([x, 0.5, 1.0])
        ahead = -eye / np.linalg.norm(eye)
        right = np.cross(ahead, [0, 1, 0])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(ahead, right), ahead])
        poses.append(np.c_[R, -R @ eye])
    return Cameras(np.array(poses), np.array([[1100.0, 0, 640], [0, 1100, 360], [0, 0, 1]]))


def test_triangulate_survives_a_bad_track(cameras):
    point = np.array([0.1, 0.02, -0.05])
    track = {n: cameras.project(n, point)[0] for n in range(20)}
    track[4] = track[4] + 30
    found, error = triangulate(cameras, track)
    assert found == pytest.approx(point, abs=1e-4) and error < 0.1


def test_rays_undo_project(cameras):
    point = np.array([0.05, 0.0, 0.1])
    eye, way = cameras.rays(3, cameras.project(3, point))
    along = point - eye
    assert np.cross(along / np.linalg.norm(along), way[0] / np.linalg.norm(way[0])) == pytest.approx(
        np.zeros(3), abs=1e-9
    )


def test_plane_ignores_things_standing_on_the_desk():
    rng = np.random.default_rng(0)
    flat = np.c_[rng.uniform(-1, 1, 80), rng.normal(0, 0.001, 80), rng.uniform(-1, 1, 80)]
    things = rng.uniform([-1, 0.1, -1], [1, 0.5, 1], (30, 3))
    _, up, good = fit_plane(np.vstack([flat, things]), np.array([0, 2.0, 1]))
    assert up == pytest.approx([0, 1, 0], abs=0.01) and not good[80:].any()


def test_too_bare_a_desk_says_what_to_do():
    with pytest.raises(ValueError, match="Outline a bigger patch"):
        fit_plane(np.zeros((5, 3)), np.ones(3))


def test_gaps_between_solved_frames_are_filled(cameras):
    filled = fill_gaps(np.arange(0, 20, 2), cameras.poses[::2], 20)
    assert filled[::2][:10] == pytest.approx(cameras.poses[::2]) and filled[7] == pytest.approx(
        cameras.poses[7], abs=2e-3
    )
