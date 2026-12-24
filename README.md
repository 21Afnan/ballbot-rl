<div align="center">

<img src="docs/banner.svg" width="100%" alt="Ballbot RL: driving on uneven ground without cameras">

**A robot that balances on a ball, trained with PPO in MuJoCo.**<br>
We check a published paper, find where its robot breaks, and train a camera-free one.

[![Paper](https://img.shields.io/badge/Paper-arXiv%202505.18417-b31b1b)](https://arxiv.org/abs/2505.18417)
[![Original code](https://img.shields.io/badge/Original%20code-OpenBallBot--RL-24292f)](https://github.com/salehiac/OpenBallBot-RL)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab)
![MuJoCo 4.2.0](https://img.shields.io/badge/MuJoCo-4.2.0-0b7a75)
![Stable-Baselines3 2.6.0](https://img.shields.io/badge/Stable--Baselines3-2.6.0-d98e04)

<img src="docs/hero.gif" width="720" alt="Our camera-free ballbot driving over uneven ground">

*Our robot, with no cameras. The red arrow is the wanted direction.*

[Results](#results) · [The fix](#the-problem-we-found-and-the-fix) · [How it works](#how-it-works) · [Run it](#run-it) · [Files](#files) · [Team](#team) · [Licence](#credit-and-licence)

</div>

> **The paper is not ours.** This is a student project built on *Reinforcement Learning for Ballbot Navigation in Uneven Terrain* by Achkan Salehi ([arXiv 2505.18417](https://arxiv.org/abs/2505.18417)). The robot model, reward, terrain recipe and camera robot are the author's. See [what is ours](#what-is-ours).

## In short

- **The paper's result holds.** Its trained robot scores **85.0** on 20 terrains in our test. The paper reports about 85.5.
- **Its robot depends on its cameras.** It stays up on 19 of 20 terrains normally, and on 0 of 20 with blank images.
- **Cameras are not needed on this ground.** Our camera-free robots stay up in **92%** (`fast`) and **94%** (`steady`) of runs. The paper's robot stays up in 88%. We call this a match, not a win: the paper's robot is one agent with 40 runs.
- **One change stopped the late falls.** Sensing from the robot's own front, not from the room, cut falls after 4 seconds from **24 to 1** in 120 runs.

## Results

Final test: 40 terrains not used in our training or tuning, 8 seconds each, driving straight ahead. We trained every version six times and report all six copies. A run counts as a fall when the robot tilts more than 20°, so the clips stop at that moment and not on the ground.

| Robot | Cameras | Runs | Stayed up | Score | Speed | Up after 20 N push | Up after 30 N push |
|---|:---:|---:|---:|---:|---:|---:|---:|
| Paper's robot | 2 | 40 | 88% | **84.6** | 0.14 m/s | 55% | 10% |
| Ours, stage 1 (`own`) | 0 | 240 | 87% | 78.2 | **0.18 m/s** | 43% | **15%** |
| Ours, `fast` | 0 | 240 | 92% | 80.4 | 0.15 m/s | 55% | 13% |
| Ours, `steady` | 0 | 240 | **94%** | 79.6 | 0.11 m/s | **66%** | 10% |

![Final test: stayed up, still up after a push, and speed. Each dot is one trained copy](results/figures/comparison.png)

The paper's robot keeps the higher score. When it falls, it falls late and keeps most of its points, while `fast` and `steady` nearly always fall in the first 2 seconds. Numbers for every copy, including the weak ones, are in [`results/final.md`](results/final.md).

**Any direction.** The paper's code always drives towards +y. Ours follows a direction you choose:

| | Ahead | Right | Left | Back |
|---|---:|---:|---:|---:|
| `fast` stayed up | 92% | 83% | 90% | 90% |
| `steady` stayed up | 94% | 91% | 93% | 92% |

<table>
<tr>
<td align="center"><img src="docs/follows_directions.gif" alt="Our robot changing direction"><br><b>Ours:</b> follows new directions</td>
<td align="center"><img src="docs/push_20N.gif" alt="Our robot recovering from a 20 newton push"><br><b>Ours:</b> survives a 20 N push in this run</td>
<td align="center"><img src="docs/paper_cameras_covered.gif" alt="The paper's robot falling with covered cameras"><br><b>Paper's robot:</b> cameras covered, it tips past 20°</td>
</tr>
</table>

## The problem we found, and the fix

Our first robots slowly turned on the ball. Their sensors gave left and right relative to the *room*, so after a turn the learned reactions pointed the wrong way and they fell. We now give tilt, velocity and goal relative to the robot's *own front*.

<table>
<tr>
<td align="center"><img src="docs/before_fix.gif" alt="Before the fix the robot turns and falls"><br><b>Before:</b> turns, then falls</td>
<td align="center"><img src="docs/after_fix.gif" alt="After the fix the robot stays up on the same ground"><br><b>After:</b> same ground, stays up</td>
</tr>
</table>

![How far one robot turned in 20 runs, before and after the fix. A cross marks a fall](results/figures/spin.png)

| 20 new terrains, 6 copies, 120 runs each | Before (`robust`) | After (`own`) |
|---|---:|---:|
| Stayed up | 64% | 83% |
| Worst copy | 5% | 70% |
| Falls after the first 4 seconds | 24 | 1 |

## How it works

```mermaid
flowchart LR
    S["17 numbers<br/>tilt, turning, velocity,<br/>wheel speeds, last action,<br/>wanted direction"] --> F["Own-front frame<br/>(our fix)"]
    F --> P["PPO policy<br/>4 layers of 128"]
    P --> M["3 wheel motors<br/>500 times per second"]
    M --> W["MuJoCo<br/>uneven ground, pushes"]
    W --> S
    W -. "reward: stay up,<br/>move the right way" .-> P
```

| Training setting | Paper | Ours, stage 1 | Ours, stage 2 |
|---|---|---|---|
| Steps | 8 million | 3 million | 3 million more |
| PPO clip | 0.015 | 0.2 | 0.1 |
| Starting learning rate | 1e-4 | 3e-4 | 1e-4 |
| Discount γ | 0.99 | 0.99 | 0.995 `fast`, 0.998 `steady` |
| Random pushes | none | up to 20 N | up to 30 N |

On a laptop CPU, stage 1 takes 23 to 30 minutes per copy and stage 2 takes 18 to 19.

## Run it

You need Python 3.12. No GPU, no C compiler, and no MuJoCo rebuild.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m ballbot.app            # both robots side by side, at http://localhost:8017
```

![The browser app: the paper's robot and ours on the same ground](docs/app.png)

```bash
python -m ballbot.demo --agent fast_s0       # one robot: arrow keys steer, space bar pushes
python -m ballbot.demo --agent authors       # the paper's robot
python -m ballbot.evaluate --agent steady_s0 --episodes 40 --first-terrain 7000
python -m pytest -q tests                    # 20 test cases
python -m ballbot.analysis.plots             # redraw every figure and table from the CSV files

bash scripts/run_all.sh                      # train and test stage 1 (several hours)
bash scripts/run_stage2.sh                   # train stage 2 and run the final test
```

Trained models are included, so you can skip training. On a Linux server without a screen, install `libegl1` and set `MUJOCO_GL=egl`. The demo then needs `--save file.gif`.

## Files

```text
ballbot-rl/
├── ballbot/                 the Python package
│   ├── ballbot_env.py       environment: pushes, any direction, the own-front fix
│   ├── omniwheel_fix.py     the author's MuJoCo patch, applied without a rebuild
│   ├── terrain_noise.py     terrain generator in NumPy, no C compiler
│   ├── train.py             PPO training
│   ├── evaluate.py          tests one robot, writes one CSV per condition
│   ├── demo.py              live window or GIF of one robot
│   ├── app/                 side-by-side browser app
│   └── analysis/            figures, tables and the turning measurement
├── scripts/                 full training and test runs
├── results/
│   ├── final.md, stage1.md  every trained copy, one line each
│   ├── figures/             all charts
│   ├── models/              27 trained robots with their training logs
│   └── raw/                 raw test CSVs behind every number
├── tests/                   20 test cases
├── docs/                    images for this page
└── official/                the paper author's code, unmodified
```

## What is ours

| From the paper's author | Added in this project |
|---|---|
| Robot model and simulator | Wheel fix without rebuilding MuJoCo, terrain without C |
| Reward and terrain recipe | Own-front sensing, pushes, any driving direction |
| Depth-camera encoder and camera robot | All camera-free robots and both training stages |
| | Camera and push tests, the app, the test cases |

## Notes on the paper

- **Speed.** The paper says a reward of 85.5 implies roughly 0.5 m/s. With its own reward constants, staying up for 4,000 steps gives 80 points, and the other 5.5 points match about 0.14 m/s. We measure 0.15 m/s.
- **Wheel sensor.** In the released code, the wheel-speed input reads `qvel` with joint ids 1 to 3 instead of the wheel addresses 6 to 8, so it returns body velocities. We did not measure how much this matters.

## Limits

- Simulation only. No real robot, in the paper or here.
- A 30 N push knocks over nearly every robot.
- Our PPO settings also differ from the paper's, so this compares finished robots, not the effect of cameras alone.
- The result is for this gentle uneven ground. We did not test obstacles or steps, where cameras may matter.
- The author's robot may have trained on some of our test terrains, which could only help it.
- `mujoco==4.2.0` is required, because the wheel fix relies on its memory layout.

## Team

Semester project in Reinforcement Learning, BS Artificial Intelligence.

<table align="center">
<tr>
<td align="center" valign="top"><a href="https://github.com/21Afnan"><img src="docs/team/afnan.svg" width="130" alt="Afnan Shoukat"></a><br><a href="https://github.com/21Afnan"><img src="docs/team/github.svg" width="130" alt="GitHub"></a><br><a href="https://www.linkedin.com/in/afnanshoukat"><img src="docs/team/linkedin.svg" width="130" alt="LinkedIn"></a></td>
<td align="center" valign="top"><a href="https://github.com/fewgets"><img src="docs/team/usama.svg" width="130" alt="Usama Shahid"></a><br><a href="https://github.com/fewgets"><img src="docs/team/github.svg" width="130" alt="GitHub"></a><br><a href="https://www.linkedin.com/in/-usamashahid/"><img src="docs/team/linkedin.svg" width="130" alt="LinkedIn"></a></td>
<td align="center" valign="top"><a href="https://github.com/dureadannoor-123"><img src="docs/team/dure-adan.svg" width="130" alt="Dure Adan Noor"></a><br><a href="https://github.com/dureadannoor-123"><img src="docs/team/github.svg" width="130" alt="GitHub"></a><br><a href="https://www.linkedin.com/in/dure-adan-noor-29b01b2b5"><img src="docs/team/linkedin.svg" width="130" alt="LinkedIn"></a></td>
<td align="center" valign="top"><a href="https://github.com/S4lmankhan"><img src="docs/team/salman.svg" width="130" alt="Salman Khan"></a><br><a href="https://github.com/S4lmankhan"><img src="docs/team/github.svg" width="130" alt="GitHub"></a><br><a href="https://www.linkedin.com/in/s4lmankhan"><img src="docs/team/linkedin.svg" width="130" alt="LinkedIn"></a></td>
<td align="center" valign="top"><a href="https://github.com/HinaTanveer813"><img src="docs/team/hina.svg" width="130" alt="Hina Tanveer"></a><br><a href="https://github.com/HinaTanveer813"><img src="docs/team/github.svg" width="130" alt="GitHub"></a><br><a href="https://www.linkedin.com/in/hinatanveer3810/"><img src="docs/team/linkedin.svg" width="130" alt="LinkedIn"></a></td>
</tr>
</table>

## Credit and licence

**The original paper.** This project builds on work by Achkan Salehi: [*Reinforcement Learning for Ballbot Navigation in Uneven Terrain*](https://arxiv.org/abs/2505.18417) (2025). If you use this project in a report or paper, please cite it.

<details>
<summary>Copy the citation (BibTeX, for LaTeX users)</summary>

```bibtex
@misc{salehi2025reinforcementlearningballbotnavigation,
  title={Reinforcement Learning for Ballbot Navigation in Uneven Terrain},
  author={Achkan Salehi},
  year={2025},
  eprint={2505.18417},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2505.18417}
}
```

</details>

**Our code** is free to use under the [MIT licence](LICENSE).

**Other people's work** keeps its own licence. The author's code in `official/` is Apache 2.0. The full list is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
