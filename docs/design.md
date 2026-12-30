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

## The rematch (added 2026-12-31, before tuning)

**Question.** Was the AI's advantage its plan (fall fast, brake late and hard) or the neural network? Give the LQR the same
kind of plan and race again.

**Rules, fixed before tuning**
- The AI pilot stays exactly as it is. The first LQR stays in the chart.
- The new LQR gets the plan's idea from the AI, but none of its numbers. How hard it burns is tuned like the other gains.
- Tuning uses the same practice settings and seeds as the first LQR (1000, 1001) and about as many flights (100,000).
- The race uses the same 500 starts and gusts per setting (seed 5000), flown once with the final gains.
- Afterwards, on new flights (seed 7000): shifted gusts, the unfamiliar wind, and changed engines.

**Amended during tuning.** The first two late-braking designs failed on practice flights (77% on average, against 91% for
the first LQR) and used about 240,000 flights, more than planned. Both steered without knowing the engine's tilt limit.
The third design plans a path the engine can fly and uses the LQR for deviations from it. It must land about 100% in calm
air before any tuning, then gets one tuning run of 120 tries (108,000 flights) on the same seeds. Its best version races
once, whatever it scores.

**Result.** The late-braking LQR beat the first one at wind 3 (58% against 50%) and wind 4 (36% against 25%), lost to it at
gravity 1.6 and 6, and stayed far behind the AI (98% and 91%). So the plan was a small part of the AI's advantage.
