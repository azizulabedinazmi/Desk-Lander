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
