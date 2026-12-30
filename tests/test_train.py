"""The training simulator has to fly exactly like the real one, or the pilot learns the wrong rocket."""

import numpy as np
import pytest

from desk_lander.ai import Pilot, observe
from desk_lander.flight import ARM, Settings, fly, gusts, random_starts

train = pytest.importorskip("desk_lander.train", reason="needs requirements-train.txt")


def test_training_matches_the_real_simulator():
    count, settings = 40, Settings(wind=3, gravity=7)
    rng = np.random.default_rng(0)
    weights = {"w0": rng.normal(0, 0.1, (19, 2)), "b0": np.zeros(2)}  # any pilot will do
    starts = random_starts(settings, count, 9)
    real, seen_there = [], []

    class Watched(Pilot):
        def think(self, seen):
            seen_there.append(seen.copy())
            return super().think(seen)

    real = fly(lambda s, x: Watched(s, x, weights), starts, settings, 10)

    f = train.Flights(count, 0)
    f.state = starts.copy()
    f.state[:, 0] += ARM * np.sin(starts[:, 4])
    f.state[:, 1] += ARM * np.cos(starts[:, 4])
    f.gravity[:] = settings.gravity
    f.knots = np.random.default_rng(10).normal(0, 3, (42, count)).T.copy()
    assert gusts(count, 3, 10)[100] == pytest.approx(f.knots[:, 1])
    f.replace = lambda who: None
    f.fence = False
    ended = np.zeros(count, bool)
    for k in range(len(seen_there)):
        seen = f.see()
        assert seen[~ended] == pytest.approx(seen_there[k][~ended], abs=1e-9)
        _, done = f.act(np.clip(seen @ weights["w0"], -3, 3), 1.0)
        for i in np.flatnonzero(done & ~ended):
            assert real[i].states[-1] == pytest.approx(f.state[i], abs=1e-9)
            assert len(real[i].tilt) - 1 == f.step[i]
        ended |= done
        if ended.all():
            break
    assert ended.all()


def test_the_pilot_feels_the_wind_it_flew_through():
    settings = Settings(wind=2)
    pilots = []

    def make(s, x):
        pilots.append(Pilot(s, x, {"w0": np.zeros((19, 2)), "b0": np.array([0.3, 0.1])}))
        return pilots[0]

    felt = []
    fly(
        lambda s, x: (lambda p: lambda t, st: (p(t, st), felt.append(p.wind.copy()))[0])(make(s, x)),
        random_starts(settings, 1, 1),
        settings,
        2,
    )
    real = gusts(1, 2, 2)[:, 0]
    assert felt[50][0] == pytest.approx(real[45:50].mean(), abs=1e-9)


def test_it_cannot_see_the_time_or_the_wind_setting():
    states = np.array([[60, 200, -5, -30, -0.2, 0.0]])
    first = [Pilot(Settings(wind=w), states)(t, states) for w, t in ((0, 0.0), (4, 0.0), (4, 7.3))]
    assert first[0] == first[1] == first[2]


def test_the_trained_pilot_lands_in_strong_wind():
    s = Settings(wind=3)
    assert np.mean([f.landed for f in fly(Pilot, random_starts(s, 100, 70), s, 71)]) > 0.9
