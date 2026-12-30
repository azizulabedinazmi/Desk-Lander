# Desk-Lander

A rocket with one engine has to brake, tilt and land upright. This is a controller that flies it, a window to test it
in, and a way to land it on your own desk in a phone video.

![Share of 500 flights that land, for wind and gravity, against desk-rocket's controller](img/comparison.png)

Every point is 500 flights. Both controllers get the same starts and the same gusts, none of them used for tuning. In
the grey area the engine is too weak for any controller. Numbers: [comparison.md](img/comparison.md).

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

A window opens with 60 flights. Drag a slider and they all fly again. Space pauses. Add `--original` to fly
desk-rocket's controller, or start with settings such as `--wind 2 --gravity 1.6`.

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

## How it works

[docs/walkthrough.md](docs/walkthrough.md) explains the controller and the camera step by step.

## Limits

- The controller knows its own position, speed and tilt exactly. A real rocket has to estimate them.
- The flight is 2D, with no air drag and no fuel burned off.
- The gains were tuned for these settings by random search. Other rockets need tuning again.

## Credits

The idea, the rocket's figures and the controller used for comparison come from
[desk-rocket](https://github.com/DylanTombs/desk-rocket) (MIT, see [NOTICE](NOTICE)). The camera path is solved by
[COLMAP](https://colmap.github.io/).
