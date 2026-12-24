"""Draw every figure from the CSV files in results/. Missing runs are left out."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
PAPER, OURS, PLAIN, STRONG = "#5b6472", "#0b7a75", "#d1495b", "#d98e04"
RECIPES = {"own": ("Ours", OURS), "robust": ("Ours before the fix", STRONG),
           "plain": ("Ours, first try (no pushes)", PLAIN)}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.constrained_layout.use": True, "savefig.dpi": 160})


STAGE_1 = "eval_6000"  # fresh terrains for the fix: `own` against `robust`
FINAL = "eval_7000"  # fresh terrains for the final test of the second stage
FINALISTS = {"authors": ("Paper's robot (2 cameras)", PAPER), "own": ("Ours, stage 1", "#7fb8b3"),
             "fast": ("Ours, fast", STRONG), "steady": ("Ours, steady", OURS)}


def rows(agent, cameras="real", stock=False, terrain="perlin", push=0.0, steps=4000, folder="eval"):
    path = RESULTS / folder / f"{agent}_{cameras}_{stock}_{terrain}_{float(push)}_90.0_{steps}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def mean(data, key):
    return np.mean([float(r[key]) for r in data])


def seeds(recipe, **condition):
    return [r for r in (rows(f"{recipe}_s{s}", folder=STAGE_1, **condition) for s in range(6)) if r]


def cameras():
    bars = [("Normal", rows("authors")), ("Cameras\nfrozen", rows("authors", "frozen")),
            ("Cameras\nblank", rows("authors", "zero")), ("Wheel fix\nremoved", rows("authors", stock=True))]
    fig, ax = plt.subplots(figsize=(7, 4))
    drawn = ax.bar([b[0] for b in bars], [100 * mean(b[1], "survived") for b in bars],
                   color=[PAPER] + [PLAIN] * 3, width=0.6)
    ax.bar_label(drawn, fmt="%.0f%%", padding=3)
    ax.set(ylabel="Stayed up for 8 s (% of 20 terrains)", ylim=(0, 110), title="The paper's robot depends on its cameras")
    fig.savefig(RESULTS / "cameras.png")


def share_up(agent, push=0, folder=FINAL):
    """Percent of runs still up after 4 s (pushed runs stop there, so count the others up to there too)."""
    data = rows(agent, push=push, steps=2000 if push else 4000, folder=folder)
    return 100 * np.mean([int(r["steps"]) >= 2000 for r in data]) if data else None


def pushes():
    fig, ax = plt.subplots(figsize=(8, 5))
    force = [0, 20, 30]
    for recipe, (label, color) in FINALISTS.items():
        names = ["authors"] if recipe == "authors" else [f"{recipe}_s{s}" for s in range(6)]
        curves = [[share_up(n, f) for f in force] for n in names if rows(n, push=30, steps=2000, folder=FINAL)]
        if curves:
            ax.plot(force, np.mean(curves, 0), "o-", color=color, lw=3, label=label)
    ax.set(xlabel="Push (newtons, for 0.1 s)", ylabel="Still up at 4 s (%)", ylim=(-3, 105), xticks=force,
           title="One push after 2 seconds")
    ax.legend(frameon=False, fontsize=12, loc="lower left")
    fig.savefig(RESULTS / "pushes.png")


def comparison():
    """The final test: every copy is a dot."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, title in zip(axes, ("Stayed up for 8 s (%)", "Still up after a 20 N push (%)", "Speed (m/s)")):
        for i, (recipe, (label, color)) in enumerate(FINALISTS.items()):
            names = ["authors"] if recipe == "authors" else [f"{recipe}_s{s}" for s in range(6)]
            names = [n for n in names if rows(n, folder=FINAL)]
            values = [100 * mean(rows(n, folder=FINAL), "survived") if "8 s" in title else
                      share_up(n, 20) if "push" in title else mean(rows(n, folder=FINAL), "speed") for n in names]
            if not values:
                continue
            ax.bar(i, np.mean(values), color=color, width=0.62, alpha=0.85)
            ax.plot([i] * len(values), values, "o", color="black", ms=5)
            ax.annotate(f"{np.mean(values):.{2 if 'Speed' in title else 0}f}", (i, max(values)), (0, 6),
                        textcoords="offset points", ha="center", fontsize=14)
        ax.set_xticks(range(len(FINALISTS)), ["Paper's\nrobot", "Ours,\nstage 1", "Ours,\nfast", "Ours,\nsteady"], fontsize=12)
        ax.set_title(title)
        ax.margins(y=0.14)
    fig.savefig(RESULTS / "comparison.png")


def staying_up():
    """What the own-front fix does: share of all runs still up at each moment."""
    fig, ax = plt.subplots(figsize=(8, 5))
    time = np.arange(0, 4001)
    for recipe, label, above in (("own", "Ours, senses from its own front", 9), ("robust", "Ours before the fix", -20)):
        data = [r for run in seeds(recipe) for r in run]
        fell = np.array([int(r["steps"]) if r["survived"] == "0" else 4001 for r in data])
        up = [100 * np.mean(fell > t) for t in time]
        ax.plot(time * 0.002, up, color=RECIPES[recipe][1], lw=3)
        ax.annotate(f"{label}: {up[-1]:.0f}%", (8, up[-1]), (0, above), textcoords="offset points", ha="right",
                    color=RECIPES[recipe][1], fontsize=13)
    ax.set(xlabel="Time (s)", ylabel="Still up (% of runs)", xlim=(0, 8), ylim=(0, 105),
           title="Who is still up, second by second")
    fig.savefig(RESULTS / "staying_up.png")


def spin():
    path = RESULTS / "spin.npz"
    if not path.exists():
        return
    data = np.load(path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (name, title, color) in zip(axes, [("robust_s1", "Senses relative to the room", STRONG),
                                               ("own_s1", "Senses relative to its own front", OURS)]):
        for key in [k for k in data.files if k.startswith(name + "/")]:
            turn = data[key]
            ax.plot(np.arange(len(turn)) * 0.002, turn, color=color, lw=1.3, alpha=0.8)
            if len(turn) < 4000:
                ax.plot(len(turn) * 0.002, turn[-1], "x", color="black", ms=9, mew=2.5)
        ax.set(title=title, xlabel="Time (s)", xlim=(0, 8))
    axes[0].set_ylabel("How far it has turned (degrees)")
    axes[1].plot([], [], "x", color="black", ms=9, mew=2.5, label="fell")
    axes[1].legend(frameon=False)
    fig.savefig(RESULTS / "spin.png")


def learning():
    fig, ax = plt.subplots(figsize=(7, 4))
    for recipe, (label, color) in RECIPES.items():
        for s in range(3):
            path = RESULTS / f"{recipe}_s{s}" / "progress.csv"
            if path.exists():
                data = list(csv.DictReader(open(path)))
                ax.plot([float(r["time/total_timesteps"]) / 1e6 for r in data],
                        [float(r["rollout/ep_len_mean"]) for r in data], color=color, lw=1.8,
                        label=label if s == 0 else None)
    ax.set(xlabel="Practice steps (millions)", ylabel="Steps before falling, while exploring",
           title="Learning to stay up")
    ax.legend(frameon=False, fontsize=11)
    fig.savefig(RESULTS / "learning.png")


def table():
    """One line per robot: survival, score, speed, survival after pushes. final.md and, for the fix, stage1.md."""
    for folder, recipes in ((FINAL, ("own", "fast", "steady")), (STAGE_1, ("own", "robust", "plain"))):
        lines = ["| agent | stayed up | score | speed m/s | up after 20 N | up after 30 N |", "|---|---|---|---|---|---|"]
        for name in ["authors"] + [f"{r}_s{s}" for r in recipes for s in range(6)]:
            base = rows(name, folder=folder)
            if not base:
                continue
            pushed = [rows(name, push=f, steps=2000, folder=folder) for f in (20, 30)]
            up = [f"{sum(int(r['survived']) for r in d)}/{len(d)}" for d in [base] + pushed]
            lines.append(f"| {name} | {up[0]} | {mean(base, 'reward'):.1f} | {mean(base, 'speed'):.3f} | {up[1]} | {up[2]} |")
        (RESULTS / ("final.md" if folder == FINAL else "stage1.md")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for figure in (cameras, pushes, comparison, staying_up, spin, learning, table):
        figure()
        print("drew", figure.__name__)
