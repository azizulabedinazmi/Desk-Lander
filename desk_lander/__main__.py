"""Land a simulated rocket.

python -m desk_lander                  60 landings with sliders
python -m desk_lander race --wind 3    both LQR controllers and the AI pilot, same starts and gusts
python -m desk_lander compare          landing rates of all four pilots
python -m desk_lander film --wind 3    the race as a high-resolution film
python -m desk_lander land desk.mov    land it on your desk, in your own video
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import camera, compare, desk, film, render
from .flight import Settings
from .window import PILOTS, Window, knobs


def pair(text: str) -> tuple[float, float]:
    x, y = text.split(",")
    return float(x), float(y)


def ask(picture: np.ndarray, title: str, count: int) -> list:
    """Click points on a picture. count -1 means until Enter."""
    import matplotlib.pyplot as plt

    plt.style.use("default")
    plt.figure(figsize=(14, 8.5))
    plt.imshow(picture[..., ::-1])
    plt.title(title)
    plt.axis("off")
    points = plt.ginput(count, timeout=0)
    plt.close()
    return points


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="desk_lander", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", nargs="?", choices=["fly", "race", "compare", "film", "land"], default="fly")
    p.add_argument("video", nargs="?", type=Path)
    for f in knobs(Settings):
        m = f.metadata
        p.add_argument(
            "--" + f.name.replace("_", "-"),
            type=float,
            default=f.default,
            help=f"{m['text']}: {m['low']} to {m['high']}",
        )
    p.add_argument("--pilot", choices=list(PILOTS), default="lqr", help="fly or land: who flies")
    p.add_argument("--save", type=Path, help="fly or race: save a .webp, .gif or .png and don't open the window")
    p.add_argument("-o", "--out", type=Path, help="compare, film or land: where to save the result")
    p.add_argument("--tall", action="store_true", help="film: 1080 x 1350 for a phone screen, instead of 1600 x 900")
    p.add_argument("--frame", type=int, default=0, help="land: the picture you click on (default: the middle one)")
    p.add_argument("--spot", type=pair, metavar="X,Y", help="land: landing spot, to skip clicking")
    p.add_argument("--outline", type=pair, nargs="+", metavar="X,Y", help="land: corners around bare desk")
    p.add_argument("--ruler", type=pair, nargs=2, metavar="X,Y", help="land: two points a known distance apart")
    p.add_argument("--cm", type=float, help="land: that distance in cm")
    p.add_argument("--rocket-cm", type=float, default=25)
    p.add_argument(
        "--from", dest="direction", type=float, default=-25, help="land: direction it comes in from, degrees"
    )
    p.add_argument("--redo", action="store_true", help="land: solve the camera and ask for clicks again")
    args = p.parse_args()
    for f in knobs(Settings):
        if not f.metadata["low"] <= getattr(args, f.name) <= f.metadata["high"]:
            p.error(f"--{f.name.replace('_', '-')} has to be between {f.metadata['low']} and {f.metadata['high']}")
    return args


def land(args: argparse.Namespace, settings: Settings) -> None:
    if not args.video or not args.video.is_file():
        raise SystemExit(f"no video at {args.video}")
    work = Path("work") / args.video.stem
    if args.redo or not (work / "cameras.npz").exists():
        camera.extract_frames(args.video, work / "frames", 1280)
        print("solving the camera, a few minutes")
        camera.solve(work)
        (work / "clicks.json").unlink(missing_ok=True)
    if not (work / "full" / "0001.jpg").exists() or args.redo:
        camera.extract_frames(args.video, work / "full", 1920)

    saved = work / "clicks.json"
    if args.spot and args.outline and args.ruler and args.cm:
        clicks = {"frame": args.frame, "spot": args.spot, "outline": args.outline, "ruler": args.ruler, "cm": args.cm}
    elif saved.exists():
        clicks = json.loads(saved.read_text())
    else:
        frame = args.frame or len(list((work / "frames").glob("*.jpg"))) // 2
        picture = camera.read_frame(work, frame)
        spot = ask(picture, "Click the landing spot", 1)[0]
        outline = ask(picture, "Click corners around a bare patch of the same desk. Enter to finish", -1)
        ruler = ask(picture, "Click two sharp details a known distance apart", 2)
        clicks = {"frame": frame, "spot": spot, "outline": outline, "ruler": ruler}
        clicks["cm"] = float(input("Distance between those two, in cm: "))
    saved.write_text(json.dumps(clicks))

    place = desk.find(work, clicks["frame"], clicks["spot"], clicks["outline"], clicks["ruler"], clicks["cm"] / 100)
    place.save(work)
    shot = render.plan(work, place, settings, args.rocket_cm / 100, args.direction, PILOTS[args.pilot])
    end = "lands" if shot.flight.landed else "CRASHES"
    print(
        f"this flight {end}, {abs(shot.flight.feet[-1, 0]):.1f} m from the middle; shown {shot.speed_up:.1f} times faster than real"
    )
    out = args.out or Path("out/landing.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    render.render(shot, out)


def main() -> None:
    args = arguments()
    settings = Settings(**{f.name: getattr(args, f.name) for f in knobs(Settings)})
    if args.what == "compare":
        out = args.out or Path("img/comparison.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        compare.compare(out)
        print(out.with_suffix(".md").read_text(encoding="utf8"))
    elif args.what == "film":
        film.make(settings, args.out or Path("out/race.mp4"), args.tall)
    elif args.what == "land":
        land(args, settings)
    else:
        if args.save:
            import matplotlib.pyplot as plt

            plt.switch_backend("agg")
        window = Window(settings, pilots=("lqr", "late", "ai") if args.what == "race" else (args.pilot,))
        window.save(args.save) if args.save else window.show()


if __name__ == "__main__":
    main()
