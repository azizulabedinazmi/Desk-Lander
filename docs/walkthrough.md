# How the landing works

The code is in [control.py](../desk_lander/control.py) and is short enough to read next to this.

## The problem

The controller sets two things: engine power, and how far the engine tilts. That has to control four: height, sideways
position, speed and tilt. Three facts make it hard:

- To move sideways the rocket must lean first, and leaning takes a second or two.
- Tilting the engine to lean right first pushes the rocket slightly left.
- The engine can't burn below 25% of Earth weight. On the Moon even that pushes the rocket up, so it can't hover.

## 1. Braking

The original controller follows a path that takes 13 seconds and ends with the engine exactly holding the rocket up. This
one brakes evenly instead. At height `h` and speed `v`, stopping at the ground needs a steady `v² / 2h`. It works that out
again 100 times a second, so mistakes fix themselves, and it is still braking when it touches down. The same sum gives
the time left, which steering needs.

This matters in low gravity, where the original never lands on the Moon or Mars. Two things go wrong there:

- **Weak burn, weak steering.** The engine steers by pushing sideways, so a gentle burn turns the rocket slowly. The
  original reacts just as hard as on Earth, holds the engine at its tilt limit for 80 to 90% of the flight, and swings
  out of control. With an engine that tilts 30 degrees instead of 15, it goes from 2% to 91% at gravity 6.
- **It can't hover on the Moon.** Gravity there is 1.6 m/s² and the weakest burn is 2.45, so a path that ends in a hover
  can't work. The wider engine only gets it to 2%.

Even braking needs about 4.3 m/s² on the Moon, which the engine can do, and the steering below is worked out for the burn
it will actually have.

## 2. Steering: LQR

A first version asked for a sideways push and then tilted to get it. Almost every flight crashed, because the tilt always came
too late and the rocket swung further and further.

The fix is to plan the whole chain at once: engine tilt changes spin, spin changes tilt, tilt changes speed, speed changes
position. Close to upright that chain is linear, so there is an exact way to find the best reaction: the **linear
quadratic regulator** (LQR). You say what each error costs at touchdown and what steering costs. It then works backwards
from the landing, one step at a time (the Riccati equation), to a table: with this much time left, react this hard to
each error.

So the rocket leans to get over the target, then stands up before it lands. Nobody wrote that as a rule. It follows from
the costs.

## 3. Feeling the wind

The rocket knows what its own engine should have done to its speed. Any difference must be the wind. That estimate goes
into the LQR as one more number, along with a guess that a gust lasts about a second. Switching it off drops
landings at wind 2 from 86% to 68%.

## 4. What still fails

Stronger gusts still win: about half land at wind 3. A gust in the last second arrives when there is no time left to lean,
push and stand up again. Part of that is the engine: letting it tilt 30 degrees instead of 15 raises 51% to 67%.

## 5. The desk

- **Where the phone was.** COLMAP finds small details, matches them between frames, and works out which camera positions
  explain how they moved. This is structure from motion.
- **Where the desk is.** The details inside the bare patch you outline should lie on a plane. RANSAC tries many planes
  through three points and keeps the one most points agree with.
- **How big it is.** Pictures alone can't tell a desk from a doll's house desk. One known distance fixes that.
- **Drawing.** With the camera known in every frame, each point of the rocket has one right pixel, so it stays put while
  the phone moves. In the first video made with this, the landing spot slides by 1 mm or less over the whole clip. The flight
  shown is a real run of the simulator, sped up to fit the clip.

To go deeper, Steve Brunton's [Control Bootcamp](https://www.youtube.com/playlist?list=PLMrJAkhIeNNR20Mz-VpzgfQs5zrYi085m)
covers LQR properly.
