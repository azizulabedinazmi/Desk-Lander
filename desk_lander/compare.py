"""python -m desk_lander compare: fly both controllers through the same starts and gusts, and draw the landing rates."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .control import Lander, Original
from .flight import G, Settings, fly, possible, random_starts

WINDS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
GRAVITIES = (1.6, 3.7, 6.0, 9.81, 12.0, 15.0, 18.0, 25.0)
CONTROLLERS = {"desk-rocket's": Original, "ours": Lander}
FLIGHTS = 500
SEED = 5000  # the gains were tuned on seeds 1000 and 1001, never on these


def rate(job) -> float:
    """Share that lands, in percent."""
    name, settings = job
    flights = fly(CONTROLLERS[name], random_starts(settings, FLIGHTS, SEED), settings, SEED + 1)
    return 100 * float(np.mean([f.landed for f in flights]))


def compare(out: Path, workers: int = 6) -> dict:
    cells = {("wind", w): Settings(wind=w) for w in WINDS} | {("gravity", g): Settings(gravity=g) for g in GRAVITIES}
    jobs = [(name, s) for name in CONTROLLERS for s in cells.values()]
    with ProcessPoolExecutor(workers) as pool:
        rates = list(pool.map(rate, jobs))
    results = {(name, *cell): r for (name, cell), r in zip(((n, c) for n in CONTROLLERS for c in cells), rates)}
    _table(results, out.with_suffix(".md"))
    _draw(results, out)
    return results


def _table(results: dict, path: Path) -> None:
    lines = ["| Setting | desk-rocket's | Ours |", "|---|---|---|"]
    for kind, values in (("wind", WINDS), ("gravity", GRAVITIES)):
        for v in values:
            note = "" if kind == "wind" or possible(Settings(gravity=v)) else " (engine too weak for anyone)"
            a, b = (results[n, kind, v] for n in CONTROLLERS)
            lines.append(f"| {kind} {v:g}{note} | {a:.1f}% | {b:.1f}% |")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def _draw(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    titles = (("wind", WINDS, "Gusts of wind (m/s² of push)"), ("gravity", GRAVITIES, "Gravity (m/s²)"))
    for ax, (kind, values, label) in zip(axes, titles):
        for name, colour, mark in (("desk-rocket's", "#D55E00", "s"), ("ours", "#0072B2", "o")):
            ax.plot(values, [results[name, kind, v] for v in values], color=colour, marker=mark, lw=2, label=name)
        ax.set(xlabel=label, ylim=(-3, 105))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Landed (% of {FLIGHTS} flights)")
    axes[0].legend(title="Controller", frameon=False)
    limit = next(g for g in np.arange(1, 30, 0.01) if not possible(Settings(gravity=g)))
    axes[1].axvspan(limit, max(GRAVITIES), color="#999", alpha=0.25, lw=0)
    axes[1].text(limit + 0.2, 50, "engine\ntoo weak", fontsize=9)
    for g, name in ((1.6, "Moon"), (3.7, "Mars"), (G, "Earth")):
        axes[1].annotate(name, (g, 0), (g, 4), ha="center", fontsize=9)
    figure.savefig(out, dpi=150)
    plt.close(figure)
