"""python -m desk_lander compare: fly every pilot through the same starts and gusts, and draw the landing rates."""

from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path

import numpy as np

from .ai import Pilot
from .control import Lander, Original
from .flight import G, Settings, fly, possible, random_starts

WINDS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
GRAVITIES = (1.6, 3.7, 6.0, 9.81, 12.0, 15.0, 18.0, 25.0)
PILOTS = {"desk-rocket's": Original, "Our LQR": Lander, "AI pilot": Pilot}
LOOKS = {"desk-rocket's": ("#D55E00", "s"), "Our LQR": ("#0072B2", "o"), "AI pilot": ("#009E73", "^")}
FLIGHTS = 500
SEED = 5000  # never used for tuning the LQR (1000, 1001) or for training and choosing the AI pilot (2000)


def landings(job) -> np.ndarray:
    """Which of the flights land."""
    name, settings = job
    flights = fly(PILOTS[name], random_starts(settings, FLIGHTS, SEED), settings, SEED + 1)
    return np.array([f.landed for f in flights])


def chance(a: np.ndarray, b: np.ndarray) -> float:
    """McNemar's exact test: how likely a gap this big is by luck, from the flights that only one of them landed."""
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)


def compare(out: Path, workers: int = 6) -> dict:
    cells = {("wind", w): Settings(wind=w) for w in WINDS} | {("gravity", g): Settings(gravity=g) for g in GRAVITIES}
    keys = [(name, *cell) for name in PILOTS for cell in cells]
    with ProcessPoolExecutor(workers) as pool:
        results = dict(zip(keys, pool.map(landings, [(k[0], cells[k[1:]]) for k in keys]), strict=True))
    _table(results, out.with_suffix(".md"))
    _draw(results, out)
    return results


def _table(results: dict, path: Path) -> None:
    names = list(PILOTS)
    lines = [f"| Setting | {' | '.join(names)} | LQR against AI |", "|---" * (len(names) + 2) + "|"]
    for kind, values in (("wind", WINDS), ("gravity", GRAVITIES)):
        for v in values:
            flown = [results[n, kind, v] for n in names]
            p = chance(flown[1], flown[2])
            verdict = (
                "no clear gap" if p >= 0.05 else ("AI" if flown[2].mean() > flown[1].mean() else "LQR") + " better"
            )
            if kind == "gravity" and not possible(Settings(gravity=v)):
                verdict = "engine too weak for anyone"
            elif p < 0.05:
                verdict += " (p < 0.001)" if p < 0.001 else f" (p = {p:.3f})"
            rates = " | ".join(f"{100 * f.mean():.1f}%" for f in flown)
            lines.append(f"| {kind} {v:g} | {rates} | {verdict} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def _draw(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    titles = (("wind", WINDS, "Gusts of wind (m/s² of push)"), ("gravity", GRAVITIES, "Gravity (m/s²)"))
    for ax, (kind, values, label) in zip(axes, titles, strict=True):
        for name, (colour, mark) in LOOKS.items():
            rates = [100 * results[name, kind, v].mean() for v in values]
            ax.plot(values, rates, color=colour, marker=mark, lw=2, label=name)
        ax.set(xlabel=label, ylim=(-3, 105))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Landed (% of {FLIGHTS} flights)")
    axes[0].legend(frameon=False, loc="lower left")
    limit = next(g for g in np.arange(1, 30, 0.01) if not possible(Settings(gravity=g)))
    axes[1].axvspan(limit, max(GRAVITIES), color="#999", alpha=0.25, lw=0)
    axes[1].text((limit + max(GRAVITIES)) / 2, 78, "engine too weak", fontsize=9, ha="center", va="center", rotation=90)
    for g, name in ((1.6, "Moon"), (3.7, "Mars"), (G, "Earth")):
        axes[1].annotate(name, (g, 0), (g, 4), ha="center", fontsize=9)
    figure.savefig(out, dpi=150)
    plt.close(figure)
