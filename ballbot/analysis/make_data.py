"""Collect every measured number in results/data.json. The app reads that file."""
import csv
import json

import numpy as np

from ..paths import MODELS, RAW, RESULTS
from .plots import FINAL, STAGE_1, mean, rows, seeds


def table(folder, recipes):
    out = []
    for name in ["authors"] + [f"{r}_s{s}" for r in recipes for s in range(6)]:
        base, p20, p30 = rows(name, folder=folder), rows(name, push=20, steps=2000, folder=folder), rows(name, push=30, steps=2000, folder=folder)
        if base:
            up = lambda data: round(100 * mean(data, "survived"), 1)
            out.append(dict(id=name, kind=name.split("_")[0], runs=len(base), up=up(base), score=round(mean(base, "reward"), 1),
                            speed=round(mean(base, "speed"), 3), push20=up(p20), push30=up(p30)))
    return out


def directions(kind):
    out = {}
    for name, angle in (("ahead", 90.0), ("right", 0.0), ("left", 180.0), ("back", 270.0)):
        files = [RAW / FINAL / f"{kind}_s{s}_real_False_perlin_0.0_{angle}_4000.csv" for s in range(6)]
        data = [r for f in files for r in csv.DictReader(open(f))]
        assert len(data) == 240
        out[name] = round(100 * mean(data, "survived"), 1)
    return out


def still_up(recipe):
    """Share of runs still up at every 0.1 s, first test of the fix."""
    data = [r for run in seeds(recipe) for r in run]
    fell = np.array([int(r["steps"]) if r["survived"] == "0" else 4001 for r in data])
    return dict(runs=len(data), up=[round(100 * float(np.mean(fell > t)), 1) for t in range(0, 4001, 50)],
                late=int(np.sum((fell > 2000) & (fell < 4001))))


def turning(name):
    data = np.load(RAW / "spin.npz")
    runs = [data[k] for k in data.files if k.startswith(name + "/")]
    return [dict(fell=len(r) < 4000, turn=[round(float(x), 1) for x in r[::50]] + [round(float(r[-1]), 1)], end=len(r) * 0.002) for r in runs]


def practice(name):
    data = [r for r in csv.DictReader(open(MODELS / name / "progress.csv")) if r["rollout/ep_len_mean"]][::3]
    return [[round(float(r["time/total_timesteps"]) / 1e6, 3), round(float(r["rollout/ep_len_mean"]))] for r in data]


def average(table, kind):
    group = [r for r in table if r["kind"] == kind]
    return {k: round(float(np.mean([r[k] for r in group])), 3) for k in ("up", "score", "speed", "push20", "push30")}


def main():
    final, stage1 = table(FINAL, ("own", "fast", "steady")), table(STAGE_1, ("own", "robust", "plain"))
    survived = lambda **c: round(100 * mean(rows("authors", **c), "survived"))
    data = dict(
        final=final, stage1=stage1,
        average={k: average(final, k) for k in ("authors", "own", "fast", "steady")},
        average1={k: average(stage1, k) for k in ("authors", "own", "robust", "plain")},
        directions={k: directions(k) for k in ("fast", "steady")},
        fix={k: still_up(k) for k in ("own", "robust")},
        turning={k: turning(k) for k in ("robust_s1", "own_s1")},
        practice={f"own_s{s}": practice(f"own_s{s}") for s in range(6)},
        cameras=dict(normal=survived(), frozen=survived(cameras="frozen"), blank=survived(cameras="zero"), nofix=survived(stock=True)),
        push_paper={str(n): survived(push=n, steps=2000) for n in (10, 20, 30, 40, 60)},
        reproduced=round(mean(rows("authors"), "reward"), 1))
    (RESULTS / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    return data


if __name__ == "__main__":
    d = main()
    print(json.dumps({k: d[k] for k in ("average", "average1", "directions", "cameras", "push_paper", "reproduced")}, indent=1))
    print({k: (v["runs"], v["up"][-1], v["late"]) for k, v in d["fix"].items()})
