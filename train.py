"""Train our camera-free ballbot agent with PPO on a laptop CPU.

    python train.py --name ours --push 40 --random-goal --seed 0
"""
import argparse
import math
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ballbot_env import Ballbot

RESULTS = Path(__file__).resolve().parent / "results"
TRAIN_TERRAINS = range(60)  # evaluate.py uses seeds from 5000 up, never seen in training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=float, default=8e6)
    p.add_argument("--push", type=float, default=0.0, help="largest random push in newtons")
    p.add_argument("--random-goal", action="store_true")
    p.add_argument("--own-frame", action="store_true", help="sense relative to the robot's own front")
    p.add_argument("--wrong-wheels", action="store_true", help="keep the authors' wheel indexing")
    p.add_argument("--clip", type=float, default=0.015)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--normalize-advantage", action="store_true")
    p.add_argument("--gamma", type=float, default=0.99, help="0.99 looks about 0.2 s ahead, 0.998 about 1 s")
    p.add_argument("--start-from", help="second stage: continue from this folder in results/, for example own_s0")
    p.add_argument("--std", type=float, help="second stage: reset the random part of the actions to this size")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.set_num_threads(1)  # several seeds run side by side
    sensors = dict(random_goal=a.random_goal, fixed_wheels=not a.wrong_wheels, own_frame=a.own_frame)
    env = VecMonitor(DummyVecEnv([
        lambda i=i: Ballbot(seed=1000 * a.seed + i, push=a.push, terrains=TRAIN_TERRAINS, **sensors)
        for i in range(10)]))
    model = PPO("MlpPolicy", env, seed=a.seed, device="cpu", gamma=a.gamma, n_steps=2048, batch_size=256, n_epochs=5,
                clip_range=a.clip, learning_rate=lambda left: a.lr * (1 if left > 0.7 else 0.5 if left > 0.5 else 0.1),
                ent_coef=0.001, vf_coef=2.0, target_kl=0.3, normalize_advantage=a.normalize_advantage,
                policy_kwargs=dict(activation_fn=torch.nn.LeakyReLU, net_arch=dict(pi=[128] * 4, vf=[128] * 4),
                                   optimizer_class=torch.optim.AdamW, optimizer_kwargs={"weight_decay": 0.01}))
    if a.start_from:
        model.policy.load_state_dict(PPO.load(RESULTS / a.start_from / "model", device="cpu").policy.state_dict())
    if a.std:
        torch.nn.init.constant_(model.policy.log_std, math.log(a.std))
    model.sensors = sensors  # saved with the model, read back by evaluate.py and demo.py
    out = RESULTS / f"{a.name}_s{a.seed}"
    model.set_logger(configure(str(out), ["csv"]))
    model.learn(int(a.steps), callback=CheckpointCallback(20_000, str(out), "at"))  # every 200,000 steps
    model.save(out / "model")


if __name__ == "__main__":
    main()
