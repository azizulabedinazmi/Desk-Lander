import matplotlib

matplotlib.use("agg")
import numpy as np
import pytest

from desk_lander.control import Lander, Original
from desk_lander.flight import ARM, DT, INERTIA, START, G, Settings, fly, gusts, possible, random_starts


def share(controller, settings, count=100):
    flights = fly(controller, random_starts(settings, count, 70), settings, 71)
    return np.mean([f.landed for f in flights])


def still(settings, states):
    """An engine burning straight at its weakest."""
    return lambda t, s: (np.zeros(len(s)), np.zeros(len(s)))


def test_falls_as_physics_says():
    start = np.array([0, 300, 0, -40, 0, 0.0])
    f = fly(still, start)[0]
    fall = G - 0.25 * G
    exact = (-40 + np.sqrt(1600 + 2 * fall * 300)) / fall
    assert f.touched and (len(f.tilt) - 1) * DT == pytest.approx(exact, abs=0.03)
    assert not f.landed  # it hit the ground hard


def test_nozzle_turns_it_the_other_way():
    f = fly(lambda *_: lambda t, s: (np.full(1, 10.0), np.full(1, 0.1)), np.array([0, 300, 0, -40, 0, 0.0]))[0]
    assert f.states[1, 5] == pytest.approx(-ARM * 10 * np.sin(0.1) / INERTIA * DT)


def test_gusts_have_the_strength_asked_for():
    assert not gusts(5, 0, 1).any()
    assert gusts(500, 2, 1)[::100].std() == pytest.approx(2, rel=0.05)


def test_lands_in_calm_air_and_low_gravity():
    for settings in (Settings(), Settings(gravity=3.7), Settings(gravity=1.6)):
        assert share(Lander, settings) > 0.9


def test_beats_the_original_in_wind():
    windy = Settings(wind=2)
    assert share(Lander, windy) > share(Original, windy) + 0.3


def test_too_weak_an_engine_is_reported_as_impossible():
    assert possible(Settings()) and not possible(Settings(engine=0.8)) and not possible(Settings(gravity=25))
    flights = fly(Lander, START, Settings(engine=0.8))
    assert flights[0].touched and not flights[0].landed


def test_a_rocket_that_never_comes_down_stops_at_the_time_limit():
    up = lambda *_: lambda t, s: (np.full(1, 25.0), np.zeros(1))
    f = fly(up, np.array([0, 300, 0, 0, 0, 0.0]))[0]
    assert not f.touched and not f.landed


def test_every_corner_of_the_sliders_flies():
    for s in (Settings(1, 10, 4, 30, 80), Settings(25, 10, 0.8, 1, -80)):
        assert all(np.isfinite(f.states).all() for f in fly(Lander, random_starts(s, 5, 1), s))


def test_window_flies_again_when_a_slider_moves():
    from desk_lander.window import Window

    w = Window(Settings(), count=6)
    before = w.landed.sum()
    w.sliders["engine"].set_val(0.8)
    w.tick()
    w.draw(w.frames - 1)
    assert before == 6 and w.landed.sum() == 0 and "6 crashed" in w.skies[0].title.get_text()


def test_luck_test_counts_only_the_flights_that_differ():
    from desk_lander.compare import chance

    a, b = np.array([True] * 10 + [False] * 5), np.array([True] * 10 + [True] * 5)
    assert chance(a, a) == 1 and chance(a, b) == pytest.approx(2 / 2**5)


def test_the_late_braking_lqr_lands_in_calm_air():
    from desk_lander.control import LateLander

    for s in (Settings(), Settings(gravity=3.7), Settings(engine=1.5)):
        flights = fly(LateLander, random_starts(s, 60, 1), s, 2)
        assert np.mean([f.landed for f in flights]) > 0.8


def test_the_film_counts_what_really_happened():
    from desk_lander.film import Film

    film = Film(Settings(wind=3), (320, 400), pilots=("lqr", "ai"), count=8)
    assert film.frame(0).shape == (400, 320, 3)
    glow = np.zeros_like(film.back)
    for panel in film.panels:
        good, bad = panel.draw(film.back.copy(), glow, film.steps)
        assert (good, good + bad) == (panel.landed.sum(), 8)
