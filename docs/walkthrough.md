# How the landing works

The code is in [control.py](../desk_lander/control.py) and is short enough to read next to this.

## The problem

This guide covers the LQR controller first, then the AI pilot that beat it, then the desk video.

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

## 4. Where it runs out

About half the flights crash at wind 3. This guide first blamed gusts in the last second, when there's no time left to
react. The AI pilot below showed that was wrong: it lands 98% in the same gusts, with the same engine.

So the limit is this controller, not the rocket. Part of it is the plan: braking evenly uses about half the engine's power
and takes 16 seconds, so the rocket spends a long time in the wind with only a gentle burn to steer with. The rematch in
section 6 measures how big a part.

## 5. The AI pilot

The [AI pilot](../desk_lander/ai.py) is a neural network with two layers of 64 units. It gets 19 numbers and gives two:
engine power and engine tilt. It never sees the LQR or a braking formula. In [training](../desk_lander/train.py), 4,096 rockets fly at
once. Commands that turned out better than expected become more likely and worse ones less likely (the method is called
PPO). It practised on 1.7 million flights, which took 15 minutes on a laptop with an RTX 4060.

The score for each touchdown counts distance, tilt and speed, with a bonus for a real landing, and every second in the air
costs a little. On the way down it gets hints that being near the target, slow and upright is good. Early on, many flights
start lower and more upright, which makes the first landings easier to find. The scoring took three tries, and each failure is a good lesson:

1. The score only noticed speeds close to a landing. It learned to dive into the target at 60 m/s, perfectly upright.
2. Crashes scored below zero. It learned to fly away, because that put off the bad score.
3. Time was free. It landed, but floated down for 30 seconds.

**What it learned.** It falls fast, then brakes late and hard. Real boosters do the same and call it a hoverslam. At wind 3:

| | LQR | AI |
|---|---|---|
| Time in the air | 16 s | 8 s |
| Falling speed at 100 m | 22 m/s | 49 m/s |
| Average burn in the last 5 s | 12.7 m/s² | 20.3 m/s² |

Half the time means half the gusts, and a harder burn turns the rocket faster. The two halves only work together: with the
AI's throttle and the LQR's steering 48% land, and the other way round also 48%.

**Did it discover that by itself?** Not quite. The cost for time in the air pushed it to hurry, and it worked out how to
hurry safely. Two 5-minute trials with the same seed show the difference:

| At wind 3 | Time in the air | Falling speed at 100 m | Lands |
|---|---|---|---|
| Time is free | 18 s | 23 m/s | 53% |
| Time costs a little | 9 s | 44 m/s | 69% |

This guide first took that as a hint that the fast plan was most of the AI's advantage. The rematch below says it isn't.

**Was it fair?** All pilots know the rocket's state and gravity, and none is told the wind. The LQRs are also told the
engine's power and tilt limit, which the AI isn't. Three checks, on 400 new flights each:

| At wind 3 | First LQR | Late-braking LQR | AI |
|---|---|---|---|
| Normal gusts | 48% | 57% | 98% |
| Gusts that change at random moments, in case the AI had learned their rhythm | 46% | 60% | 98% |
| A different kind of wind nobody practised in | 48% | 67% | 99% |

With its wind sense switched off, the AI still lands 76%.

**What it costs.** Braking late leaves no room for surprises. With engine power 1.5, which it never trained on, the LQR
lands 98% and the AI none. With an engine that tilts only 8 degrees it's 100% against 65%. The LQR has two
advantages here: it's told the engine's limits and works out its reactions again from them, and its tuning included some
flights with a weak engine and a small tilt. The network isn't told and never practised. Training on those settings too
might fix that. It hasn't been tried.

## 6. The rematch

Could the LQR win with the AI's plan? The [late-braking LQR](../desk_lander/control.py) falls on a small burn, then brakes
hard. It took three designs:

1. **Same steering, later braking.** It landed 77% of its practice flights, against 91% for the first LQR. The steering asked
   for swings the engine couldn't make, because an LQR doesn't know the engine has a tilt limit. A test showed that: allow
   the engine to tilt 45 degrees instead of 15, and Moon landings go from 32% to 88%.
2. **A cap on leaning.** Still 77%.
3. **A planned path.** It first plans one whole flight that the engine can really fly, keeping 30% of the tilt in reserve. The
   LQR then only corrects what differs from that path. If braking late leaves too little time, it plans to brake earlier.
   This one reached 90% in practice, with better results in wind.

Then it raced once, on the same 500 starts and gusts:

| | First LQR | Late-braking LQR | AI |
|---|---|---|---|
| Wind 3 | 50% | 58% | 98% |
| Wind 4 | 25% | 36% | 91% |
| Time in the air at wind 3 | 16 s | 10 s | 8 s |

So braking late helps, but it's a small part of the AI's lead: 8 of 48 points at wind 3. What's left is probably how the AI
steers. An LQR corrects errors in proportion and ignores the engine's limits. The network practised right at those limits.
That's a guess, not something measured. A controller that plans again many times a second with the limits built in (model
predictive control) would be the way to test it.

The new LQR also gave something up: 94% on the Moon and 90% with engine power 1.5, where the first one lands 100% and 98%.

## 7. The desk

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
