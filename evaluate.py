"""Measure an agent on 20 test terrains. One CSV row per episode.

Our agents never trained on these. The authors' agent drew its training terrains from seeds
0 to 9,999, so it may have seen some of them, which can only help it.

    python evaluate.py --agent authors --cameras frozen
    python evaluate.py --agent ours_s0 --push 40
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

import omniwheel_fix
from ballbot_env import Ballbot, load_authors_policy

RESULTS = Path(__file__).resolve().parent / "results"
# Training uses terrain seeds 0 to 59. Others, 20 each:
#   5000: first tests (also used while finding the spinning problem)
#   4000: choosing between recipes
#   6000: final numbers, run once after every choice was made
TEST_TERRAIN = 5000
PUSH_AT = 1000


def load_agent(name):
    """Returns (model, environment settings the model needs)."""
    if name == "authors":
        return load_authors_policy(), dict(cameras=True, fixed_wheels=False)
    path = RESULTS / name  # a run folder, or one saved step such as ours_s0/at_1000000_steps
    model = PPO.load(path / "model" if path.is_dir() else path, device="cpu")
    return model, model.sensors


def episode(model, env, number, cameras="real", push=0.0, goal=None, first=TEST_TERRAIN):
    env.terrains = [first + number]
    if goal is not None:  # fixed driving direction instead of a random one
        env._reset_goal_and_reward_objs = lambda: env.set_goal(goal)
    obs, info = env.reset(seed=number)
    start, frozen, total, done = info["pos2d"], None, 0.0, False
    angle = np.random.default_rng(number).uniform(0, 2 * np.pi)
    while not done:
        if cameras != "real":
            images = {k: obs[k] for k in ("rgbd_0", "rgbd_1")}
            frozen = frozen or images
            obs.update(frozen if cameras == "frozen" else {k: np.zeros_like(v) for k, v in images.items()})
        if push and env.step_counter == PUSH_AT:
            env.start_push(push, angle)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        total += reward
    steps = env.step_counter
    return dict(steps=steps, reward=round(total, 3), survived=int(not info["failure"]),
                speed=round(float((info["pos2d"] - start) @ env.goal_2d) / (steps * env.opt_timestep), 4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", default="authors", help="'authors' or a folder in results/")
    p.add_argument("--cameras", choices=["real", "frozen", "zero"], default="real")
    p.add_argument("--stock-physics", action="store_true", help="without the omniwheel fix")
    p.add_argument("--terrain", choices=["perlin", "flat"], default="perlin")
    p.add_argument("--push", type=float, default=0.0, help="one push of this many newtons for 0.1 s")
    p.add_argument("--goal", type=float, default=90.0, help="driving direction in degrees, 90 = +y")
    p.add_argument("--first-terrain", type=int, default=TEST_TERRAIN, help="5000, 4000 or 6000, see above")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--steps", type=int, default=4000)
    a = p.parse_args()

    torch.set_num_threads(1)
    model, sensors = load_agent(a.agent)
    env = Ballbot(terrain=a.terrain, max_steps=a.steps, **sensors)
    if a.stock_physics:
        omniwheel_fix.untrack(env.data)
    condition = {k: v for k, v in vars(a).items() if k not in ("episodes", "first_terrain")}
    rows = [{**condition, "episode": i, **episode(model, env, i, a.cameras, a.push, np.radians(a.goal),
                                                    a.first_terrain)}
            for i in range(a.episodes)]
    env.close()
    path = RESULTS / ("eval" if a.first_terrain == TEST_TERRAIN else f"eval_{a.first_terrain}") / ("_".join(str(v) for v in condition.values()).replace("/", "-") + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    mean = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in ("steps", "reward", "survived", "speed")}
    print(path.stem, mean)


if __name__ == "__main__":
    main()
