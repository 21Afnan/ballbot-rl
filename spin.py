"""How far each robot turns on the spot during an episode. Saves results/spin.npz for plots.py.

    python spin.py robust_s1 own_s1
"""
import sys

import numpy as np
import torch

from ballbot_env import Ballbot
from evaluate import RESULTS, TEST_TERRAIN, load_agent

torch.set_num_threads(1)
out = dict(np.load(RESULTS / "spin.npz")) if (RESULTS / "spin.npz").exists() else {}
for name in sys.argv[1:]:
    model, sensors = load_agent(name)
    env = Ballbot(max_steps=4000, **sensors)
    for ep in range(20):
        env.terrains = [TEST_TERRAIN + ep]
        env._reset_goal_and_reward_objs = lambda: env.set_goal(np.pi / 2)
        obs, _ = env.reset(seed=ep)
        heading, done = [], False
        while not done:
            obs, _, done, _, _ = env.step(model.predict(obs, deterministic=True)[0])
            w, x, y, z = env.data.xquat[env.base]
            heading.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        out[f"{name}/{ep}"] = np.degrees(np.unwrap(heading)).astype(np.float32)
    print(name, "done")
np.savez_compressed(RESULTS / "spin.npz", **out)
