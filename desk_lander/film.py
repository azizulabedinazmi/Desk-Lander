"""python -m desk_lander film: draw the race in high resolution, wide for the README or tall for a phone screen."""

import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .flight import DT, START, Settings, fly, gusts, random_starts
from .window import NAMES, PILOTS, SHAPE

FPS = 30
HOLD = 4.0  # seconds to hold the ending
TOP, BOTTOM = np.array([4, 6, 16.0]), np.array([22, 34, 66.0])  # sky colours, RGB
GOOD, BAD, FLYING = (110, 231, 183), (255, 96, 84), (150, 180, 235)
FLAME, GREY = (255, 179, 71), (150, 163, 190)
SHIFT = 4  # cv2 draws at 1/16 of a pixel
WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))
_film = None  # each worker process keeps its own copy


def _keep(film) -> None:
    global _film
    _film = film
    cv2.setNumThreads(1)


def _draw(n: int) -> np.ndarray:
    return _film.frame(n)


def font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in ("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, round(size))
        except OSError:
            continue
    return ImageFont.load_default(round(size))


def dots(points: np.ndarray) -> np.ndarray:
    return np.round(points * 2**SHIFT).astype(np.int32)


class Panel:
    """One pilot's flights and where to draw them."""

    def __init__(self, name: str, flights: list, left: float, width: float, ground: float, scale: float, middle: float):
        self.name, self.flights, self.scale = name, flights, scale
        self.left, self.width, self.ground = left, width, ground
        self.origin = np.array([left + width * middle, ground])
        self.feet = [f.feet for f in flights]
        self.landed = np.array([f.landed for f in flights])
        self.ends = np.array([len(f) - 1 for f in self.feet])

    def place(self, points: np.ndarray) -> np.ndarray:
        return self.origin + np.asarray(points) * [self.scale, -self.scale]

    def draw(self, picture: np.ndarray, glow: np.ndarray, step: int) -> tuple[int, int]:
        a, b = int(self.left) + 1, int(self.left + self.width) - 1
        view, shine, away = picture[:, a:b], glow[:, a:b], np.array([a, 0])
        fine = max(self.scale / 2.4, 0.8)
        down = self.ends <= step
        for k in np.argsort(~down):  # finished flights first, the ones still flying on top
            path = self.place(self.feet[k][: step + 1 : 4]) - away
            colour = FLYING if not down[k] else GOOD if self.landed[k] else BAD
            soft = tuple(int(c * (0.5 if down[k] else 0.45)) for c in colour)
            cv2.polylines(view, [dots(path)], False, soft, max(1, round(1.3 * fine)), cv2.LINE_AA, SHIFT)
            tip = dots(self.place(self.feet[k][min(step, self.ends[k])]) - away)
            for layer in (view, shine):
                cv2.circle(layer, tip.tolist(), round(3 * max(fine, 1) * 2**SHIFT), colour, -1, cv2.LINE_AA, SHIFT)
        pad = self.place([(-10, 0), (10, 0), (10, -2.5), (-10, -2.5)]) - away
        cv2.fillPoly(view, [dots(pad)], (235, 240, 250), cv2.LINE_AA, SHIFT)
        self._rocket(view, shine, away, step)
        return int((down & self.landed).sum()), int((down & ~self.landed).sum())

    def _rocket(self, view, shine, away, step: int) -> None:
        flight, j = self.flights[0], min(step, self.ends[0])
        tilt, foot = flight.tilt[j], self.feet[0][j]
        if j < self.ends[0]:
            push = tilt + flight.nozzle[j]
            back = -np.array([np.sin(push), np.cos(push)])
            side = np.array([back[1], -back[0]])
            reach = 1.9 * flight.thrust[j] * (1 + 0.08 * np.sin(step * 0.9))
            for size, colour in ((1.0, FLAME), (0.55, (255, 244, 214))):
                flame = [foot + 3.6 * size * side, foot + reach * size * back, foot - 3.6 * size * side]
                flame = np.array(flame)
                flame[:, 1] = np.maximum(flame[:, 1], 0)  # not through the ground
                shape = [dots(self.place(flame) - away)]
                cv2.fillPoly(view, shape, colour, cv2.LINE_AA, SHIFT)
                cv2.fillPoly(shine, shape, colour, cv2.LINE_AA, SHIFT)
        turn = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
        body = self.place(SHAPE @ turn.T + foot) - away
        cv2.fillPoly(view, [dots(body)], (245, 247, 252), cv2.LINE_AA, SHIFT)
        half = SHAPE.copy()
        half[:, 0] = np.maximum(half[:, 0], 0.8)  # a shaded side
        cv2.fillPoly(view, [dots(self.place(half @ turn.T + foot) - away)], (196, 204, 222), cv2.LINE_AA, SHIFT)


class Film:
    def __init__(
        self, settings: Settings, size: tuple, pilots=("lqr", "late", "ai"), count=60, title="", note="", names=None
    ):
        self.size, self.title, self.note = size, title, note
        w, h = size
        self.tall = h > w
        self.unit = w / 1080 if self.tall else h / 900
        first = START.copy()
        first[4] = np.radians(settings.start_tilt)
        starts = np.vstack([first, random_starts(settings, count - 1, 3)])
        self.wind = gusts(count, settings.wind, 4)[:, 0]
        self.head, foot = (250 if self.tall else 150) * self.unit, (190 if self.tall else 150) * self.unit
        self.ground = h - foot
        width = w / len(pilots)
        scale = min((self.ground - self.head) / 325, width / (132 if self.tall else 150))
        self.panels = [
            Panel(
                (names or NAMES)[p],
                fly(PILOTS[p], starts, settings, 4),
                i * width,
                width,
                self.ground,
                scale,
                0.36 if self.tall else 0.45,
            )
            for i, p in enumerate(pilots)
        ]
        self.steps = max(p.ends.max() for p in self.panels) + 1
        self.frames = int(self.steps * DT * FPS) + int(HOLD * FPS)
        self.back = self._sky()
        rng = np.random.default_rng(1)
        self.dust = rng.random((70, 3)) * [w, self.ground - self.head, 1] + [0, self.head, 0]
        self.drift = np.cumsum(self.wind) * DT

    def _sky(self) -> np.ndarray:
        w, h = self.size
        fade = np.linspace(0, 1, h)[:, None, None] ** 1.4
        sky = np.repeat(TOP * (1 - fade) + BOTTOM * fade, w, axis=1)
        rng = np.random.default_rng(0)
        sky += rng.uniform(-0.6, 0.6, sky.shape)  # hides banding
        for x, y, b in rng.random((220, 3)) * [w, self.ground - self.head, 1] + [0, self.head, 0]:
            shade = [int(40 + 150 * b**3)] * 3
            layer = np.zeros((9, 9, 3), np.uint8)
            cv2.circle(layer, (4, 4), 1 if b > 0.8 else 0, shade, -1, cv2.LINE_AA)
            x, y = int(np.clip(x, 0, w - 9)), int(np.clip(y, 0, h - 9))
            sky[y : y + 9, x : x + 9] += layer
        sky[int(self.ground) :] = [13, 17, 30]
        for i in range(1, len(self.panels)):
            sky[int(self.head * 0.72) : int(self.ground), round(self.panels[i].left)] += 26
        return np.clip(sky, 0, 255).astype(np.uint8)

    def frame(self, n: int) -> np.ndarray:
        step = min(int(n / FPS / DT), self.steps - 1)
        picture, glow = self.back.copy(), np.zeros_like(self.back)
        push = self.wind[step] if step < self.steps - 1 else 0.0
        for x, y, depth in self.dust:  # specks carried by the gust that the white rockets feel
            x = (x + self.drift[step] * (12 + 25 * depth) * self.unit) % self.size[0]
            tail = push * (5 + 6 * depth) * self.unit
            line = dots(np.array([(x, y), (x - tail, y)]))
            cv2.line(picture, *map(tuple, line.tolist()), (62, 78, 116), 1, cv2.LINE_AA, SHIFT)
        scores = [p.draw(picture, glow, step) for p in self.panels]
        small = cv2.resize(glow, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 3.2 * self.unit)
        glow = cv2.resize(small, self.size, interpolation=cv2.INTER_CUBIC)
        return self._words(cv2.add(picture, glow), scores, step)

    def _words(self, picture: np.ndarray, scores: list, step: int) -> np.ndarray:
        image = Image.fromarray(picture)
        pen, u = ImageDraw.Draw(image), self.unit
        w, h = self.size
        pen.text(
            (w / 2, (62 if self.tall else 44) * u),
            self.title,
            font=font((52 if self.tall else 40) * u, True),
            fill="white",
            anchor="mm",
        )
        pen.text(
            (w / 2, (122 if self.tall else 86) * u),
            self.note,
            font=font((29 if self.tall else 22) * u),
            fill=GREY,
            anchor="mm",
        )
        for panel, (good, bad) in zip(self.panels, scores, strict=True):
            x = panel.left + panel.width / 2
            pen.text(
                (x, self.head - (52 if self.tall else 28) * u),
                panel.name,
                font=font((32 if self.tall else 26) * u, True),
                fill="white",
                anchor="mm",
            )
            y = self.ground + (68 if self.tall else 56) * u
            size = (72 if self.tall else 60) * u
            pen.text((x - 14 * u, y), str(good), font=font(size, True), fill=GOOD, anchor="rm")
            pen.text((x + 14 * u, y), str(bad), font=font(size, True), fill=BAD, anchor="lm")
            y += (58 if self.tall else 46) * u
            pen.text((x - 14 * u, y), "landed", font=font(24 * u), fill=GREY, anchor="rm")
            pen.text((x + 14 * u, y), "crashed", font=font(24 * u), fill=GREY, anchor="lm")
        return np.asarray(image)

    def pictures(self, every: int = 1):
        """Every picture in order, drawn by several processes at once."""
        with ProcessPoolExecutor(WORKERS, initializer=_keep, initargs=(self,)) as pool:
            yield from pool.map(_draw, range(0, self.frames, every), chunksize=4)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".png":
            Image.fromarray(self.frame(self.frames - 1)).save(path)
            return
        if path.suffix == ".webp":
            every = 2  # 15 pictures a second keeps the file small
            pictures = [Image.fromarray(p) for p in self.pictures(every)]
            looks = {"duration": round(1000 * every / FPS), "loop": 0, "quality": 70, "method": 4}
            pictures[0].save(path, save_all=True, append_images=pictures[1:], **looks)
            return
        import imageio_ffmpeg

        size = f"{self.size[0]}x{self.size[1]}"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            size,
            "-r",
            str(FPS),
            "-i",
            "-",
        ]
        if path.suffix == ".gif":  # its own best 256 colours
            looks = "fps=15,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
            command += ["-filter_complex", looks, str(path)]
        else:
            command += [
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as run:
            for picture in self.pictures():
                run.stdin.write(picture.tobytes())
        if run.returncode:
            raise SystemExit("ffmpeg could not write the film")


def make(settings: Settings, path: Path, tall: bool) -> None:
    if tall:
        names = {"lqr": "My controller", "late": "Braking late", "ai": "Trained AI"}
        film = Film(
            settings,
            (1080, 1350),
            title="Same rocket. Same gusts.",
            note="60 landings each. Green lands, red crashes.",
            names=names,
        )
    else:
        film = Film(
            settings,
            (1600, 900),
            title="Three pilots, the same gusts",
            note="60 landings each. Green lands, red crashes.",
        )
    film.save(path)
    print(f"saved {path}, {path.stat().st_size / 1e6:.1f} MB")
