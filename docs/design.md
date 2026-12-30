# Desk-Lander: design and plan (2026-12-31)

**Goal.** Learn control by building a rocket lander, then land it on a real desk in a phone video.

**Approach.** Own Python code, compared with [desk-rocket](https://github.com/DylanTombs/desk-rocket) (MIT), whose
rocket, starts and landing rule are reused so the comparison is fair. Considered and left out for now: an AI pilot, a
moving pad, a browser version.

**Rules**
- A flight ends when the feet touch the ground. Landed means within 10 m, under 5 degrees of tilt, under 3 m/s.
- The controller sees its own state and past commands. It never sees the wind.
- Tuning seeds and reporting seeds are different. Physically impossible settings are marked as such.
- The user's video and frames stay out of git (`work/`).

**Parts**

| File | Job | Checked by |
|---|---|---|
| `flight.py` | physics, wind, ground contact, landing rule | `tests/test_flight.py` |
| `control.py` | the new controller, and the original's logic | landing-rate tests |
| `compare.py` | landing rates over wind and gravity, held-out seeds | matches the original's own results |
| `window.py` | 60 flights with sliders | draws and re-flies without a screen |
| `camera.py` | camera path from the video | reprojection error |
| `desk.py` | desk plane, scale, landing spot | drift of tracked points on unsolved frames |
| `picture.py`, `render.py` | rocket, flame, smoke, shadow in the video | grid overlay, then viewing frames |

**Cases that must not break it:** a setting where the engine is too weak; a rocket that never comes down (time limit);
a video without enough detail; clicked points not on the desk; a landing spot that leaves the picture.

## The AI pilot and the race (added 2026-12-31, before training)

**Question.** Can a pilot trained only by trial and error beat the LQR controller? The LQR already lands 100% in calm air
and at every gravity the engine can manage, so there is only room to win from wind 1.5 up. Losing or tying is a result.

**Rules, fixed before training**
- The pilot sees the rocket's state, gravity, its own past commands, and the sideways push its own engine doesn't explain
  (averaged over its last two decisions). It never sees the wind, the wind setting or the time.
- It learns from scratch with PPO. Nothing from the LQR, and no braking formula, goes into its reward or inputs.
- One network for every setting. It trains on wind 0 to 4 on Earth and gravity 1.5 to 19, with the standard engine.
- It decides 20 times a second and holds each command. The LQR decides 100 times a second.
- Budget: once the recipe works, 3 random seeds of 15 minutes each on this PC. The seed that lands most on
  validation flights (seed 2000) races. All three are reported.
- The race: the same 500 starts and gusts per setting as the earlier chart (seed 5000), flown once, in `flight.fly`.
- Changed after two 5-minute trials and before the official runs: more low-gravity practice, a slightly higher reward for
  experimenting. Trials were checked on validation flights only.
- Gaps are judged flight by flight (McNemar's test), because both fly the same flights.
