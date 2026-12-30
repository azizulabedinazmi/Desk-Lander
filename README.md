![Animation: a simulated rocket brakes and lands on a real desk, filmed with a phone](img/desk.webp)

<h1 align="center">Desk-Lander</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="assets/badges/python.svg" alt="Python"/></a>
  <a href="LICENSE"><img src="assets/badges/license.svg" alt="MIT licence"/></a>
  <a href="https://orcid.org/0009-0003-5269-6900"><img src="assets/badges/orcid.svg" alt="ORCID 0009-0003-5269-6900"/></a>
</p>

<p align="center">Created by <a href="https://azizulabedinazmi.dev"><b>Azizul Abedin Azmi</b></a></p>

**A rocket with one engine has to brake, tilt and land upright. I wrote a controller for it, trained an AI pilot by trial and error, and raced them in the
same gusts. The AI won. Then I taught my controller the AI's trick, braking late and hard, and it still lost.**

The desk above is mine, filmed on a phone. The rocket is simulated, and you can [land it on your own desk](#land-it-on-your-desk) too.

## The race

![Animation: 60 landings each in the same gusts. The first LQR lands 31, the late-braking LQR 35, the AI pilot 58](img/race.webp)

| Landed, out of 500 | First LQR | Late-braking LQR | AI pilot |
|---|---|---|---|
| Calm air | 100% | 100% | 100% |
| Wind 2 | 86% | 89% | **100%** |
| Wind 3 | 50% | 58% | **98%** |
| Wind 4 | 25% | 36% | **91%** |
| Moon, calm | **100%** | 94% | **100%** |
| Engine too weak for the AI's plan (power 1.5)* | **98%** | 90% | 0% |

- **First LQR.** Worked out with maths. It brakes evenly all the way down.
- **Late-braking LQR.** The same maths, but it falls fast and brakes hard at the end.
- **AI pilot.** A small neural network that learned from 1.7 million practice flights in 15 minutes.

**Braking late explains only a small part of the AI's lead.** At wind 3 it closed 8 of the 48 points. The rest is probably in how the AI steers,
but I haven't measured that. A better controller might still catch it.

**The AI only knows what it practised.** Give it a weaker engine and it never lands. Both LQRs work out a new plan.

<sub>* 400 separate flights.</sub>

![Share of 500 flights that land, for wind and gravity, for all four pilots](img/comparison.png)

All pilots get the same starts and the same gusts, none of them used for tuning or training. In the grey area the engine is too weak for anyone. Of three
AI pilots trained, the one that did best on separate flights raced; all three scored 98 to 99% there. Numbers: [comparison.md](img/comparison.md).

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

A window opens with 60 flights. Drag a slider and they all fly again. Space pauses. Add `--pilot late`,
`--pilot ai` or `--pilot original` (desk-rocket's controller), or start with settings such as `--wind 2 --gravity 1.6`.

`python -m desk_lander race --wind 3` puts both LQRs and the AI side by side.

`python -m desk_lander film --wind 3` saves the race as a high-resolution film. Add `--tall` for a phone screen, or `-o race.webp` or
`-o race.gif` for other formats.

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
.venv\Scripts\python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m desk_lander.train --seed 1 --minutes 15 --out work/ai/mine.npz
```

The second line is the GPU build, for NVIDIA cards (about 4.5 GB). Skip it without one, but training is then about ten times
slower. The last number on each line is the average landing rate on separate flights. If it ends in the high 90s, copy
`work/ai/mine.npz` over `desk_lander/pilot.npz` to fly it.

## How it works

[docs/walkthrough.md](docs/walkthrough.md) explains the pilots and the camera step by step.

## Limits

- The AI pilot only trained on wind up to 4 and gravity 1.5 to 19, with the standard engine. It isn't told
  when the engine changes: with engine power 1.5 it never lands, where the first LQR lands 98%.
- All pilots know their own position, speed and tilt exactly. A real rocket has to estimate them.
- The late-braking LQR is weaker than the first one in very low gravity and with a weak engine. It also needs up to a few
  seconds to plan when you move a slider.
- The flight is 2D, with no air drag and no fuel burned off.
- The LQRs work out their reactions from the engine's limits, but their main gains were tuned by random search for this
  rocket. The late-braking one got about three and a half times as many tuning flights as the first. A very different one needs tuning again.

## Credits

The idea, the rocket's figures and the controller used for comparison come from
[desk-rocket](https://github.com/DylanTombs/desk-rocket) (MIT, see [NOTICE](NOTICE)). The camera path is solved by
[COLMAP](https://colmap.github.io/).
