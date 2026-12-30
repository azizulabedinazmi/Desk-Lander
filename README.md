# Desk-Lander

A rocket with one engine has to brake, tilt and land upright. Here are two pilots that fly it, a window to race them in,
and a way to land it on your own desk in a phone video.

![60 flights each at wind 3: the LQR controller lands 31, the AI pilot 58](img/race.webp)

Same starts, same gusts. The LQR controller on the left was worked out with maths. The AI pilot on the right learned by
trial and error, and found out for itself to fall fast and brake late.

![Share of 500 flights that land, for wind and gravity, against desk-rocket's controller](img/comparison.png)

Every point is 500 flights. All pilots get the same starts and the same gusts, none of them used for tuning or training.
In the grey area the engine is too weak for anyone. The AI is clearly better from wind 1.5 up. In calmer air it's a tie. Of
three AI pilots trained, the one that did best on separate flights raced; all three scored 98 to 99% there. Numbers: [comparison.md](img/comparison.md).

desk-rocket's own simulation has no ground and stops after 13 seconds. To fly in this one, its controller was adapted to
sink gently until it touches down. In its own code it does about the same: 96% in calm air on Earth, none on the Moon or
Mars.

## Start

Needs Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m desk_lander
```

A window opens with 60 flights. Drag a slider and they all fly again. Space pauses. Add `--pilot ai` or
`--pilot original` (desk-rocket's controller), or start with settings such as `--wind 2 --gravity 1.6`.

`python -m desk_lander race --wind 3` puts the LQR and the AI side by side.

`python -m desk_lander compare` makes the chart above again.

## Land it on your desk

```powershell
.venv\Scripts\python -m desk_lander land desk.mov --wind 1
```

1. Film your desk for about 7 seconds, moving the phone slowly sideways.
2. Click the landing spot, then corners around a bare patch of the desk, then two sharp details a known distance apart.
   Two keys in one keyboard row work well: standard keys are 1.905 cm apart.
3. Type that distance in cm.

The camera solve takes a few minutes and is kept, so later runs only draw. The rocket is always drawn on top, so pick a
spot with nothing in front of it. The result has no sound.

## Train your own AI pilot

```powershell
.venv\Scripts\python -m pip install -r requirements-train.txt
.venv\Scripts\python -m desk_lander.train --seed 1 --minutes 15 --out desk_lander/pilot.npz
```

This replaces the pilot that comes with it. It needs an NVIDIA graphics card and the GPU build of
[PyTorch](https://pytorch.org/get-started/locally/) to get results like these in 15 minutes. Without one it's about ten
times slower.

## How it works

[docs/walkthrough.md](docs/walkthrough.md) explains both pilots and the camera step by step.

## Limits

- The AI pilot only trained on wind up to 4 and gravity 1.5 to 19, with the standard engine. Change the engine and it can
  crash every time, where the LQR adapts.
- Both pilots know their own position, speed and tilt exactly. A real rocket has to estimate them.
- The flight is 2D, with no air drag and no fuel burned off.
- The gains were tuned for these settings by random search. Other rockets need tuning again.

## Credits

The idea, the rocket's figures and the controller used for comparison come from
[desk-rocket](https://github.com/DylanTombs/desk-rocket) (MIT, see [NOTICE](NOTICE)). The camera path is solved by
[COLMAP](https://colmap.github.io/).
