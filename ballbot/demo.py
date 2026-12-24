"""Live demo: steer the robot with the arrow keys, push it with the space bar.

    python -m ballbot.demo --agent ours_s0
    python -m ballbot.demo --agent authors                      the paper's agent (cannot be steered)
    python -m ballbot.demo --agent authors --stock-physics      why the wheel fix is needed
    python -m ballbot.demo --agent ours_s0 --push 30 --save results/push.gif
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from . import omniwheel_fix
from .ballbot_env import Ballbot
from .evaluate import PUSH_AT, load_agent

ARROWS = {262: 0, 265: 90, 263: 180, 264: 270}  # key code -> direction in degrees
SPACE = 32
FRAME = 10  # simulation steps per picture: 50 pictures per second


def follow(camera, env):
    camera.lookat[:] = env.data.xpos[env.base]
    camera.distance, camera.elevation, camera.azimuth = 1.8, -20, 60


def show_goal(scene, env):
    """Red arrow: wanted direction. Yellow arrow: a push."""
    start = env.data.xpos[env.base] + [0, 0, 0.5]
    arrows = [((*env.goal_2d, 0), 0.4, (1, 0.2, 0.2, 1))]
    if env.force.any():
        arrows.append((env.force / np.linalg.norm(env.force), 0.6, (1, 0.9, 0, 1)))
    for direction, length, color in arrows:
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array(color, np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, start, start + np.array(direction) * length)
        scene.ngeom += 1


def live(model, env, push):
    pressed = []
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=pressed.append,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        obs, _ = env.reset()
        viewer.update_hfield(0)
        follow(viewer.cam, env)
        clock = time.perf_counter()
        while viewer.is_running():
            with viewer.lock():
                while pressed:
                    key = pressed.pop(0)
                    if key in ARROWS and env.random_goal:
                        env.set_goal(np.radians(ARROWS[key]))
                    elif key == SPACE:
                        env.start_push(push, np.random.uniform(0, 2 * np.pi))
                for _ in range(FRAME):
                    obs, _, done, _, info = env.step(model.predict(obs, deterministic=True)[0])
                    if done:
                        break
                viewer.cam.lookat[:] = env.data.xpos[env.base]
                viewer.user_scn.ngeom = 0
                show_goal(viewer.user_scn, env)
            viewer.sync()
            if done or abs(info["pos2d"]).max() > 4.5:  # fell, time over, or edge of the terrain
                print(f"{'fell' if info['failure'] else 'finished'} after {env.step_counter * 0.002:.1f} s")
                time.sleep(1)
                obs, _ = env.reset()
                viewer.update_hfield(0)
                clock = time.perf_counter()
            clock += FRAME * env.opt_timestep
            time.sleep(max(0, clock - time.perf_counter()))


def save(model, env, push, path, seconds):
    from PIL import Image
    obs, _ = env.reset(seed=0)
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = 480, 360
    renderer, camera, frames, done = mujoco.Renderer(env.model, 360, 480), mujoco.MjvCamera(), [], False
    while not done and env.step_counter < seconds / env.opt_timestep:
        if push and env.step_counter == PUSH_AT:
            env.start_push(push, 0.0)
        obs, _, done, _, _ = env.step(model.predict(obs, deterministic=True)[0])
        if env.step_counter % 40 == 0 or done:
            follow(camera, env)
            renderer.update_scene(env.data, camera)
            show_goal(renderer.scene, env)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {path}: {len(frames)} pictures, {'fell' if done else 'still standing'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", default="authors")
    p.add_argument("--push", type=float, help="newtons, for 0.1 s (live: 10, saved picture: none)")
    p.add_argument("--stock-physics", action="store_true")
    p.add_argument("--terrain", choices=["perlin", "flat"], default="perlin")
    p.add_argument("--save", help="write a GIF instead of opening the window")
    p.add_argument("--seconds", type=float, default=6)
    a = p.parse_args()
    model, sensors = load_agent(a.agent)
    env = Ballbot(terrain=a.terrain, terrains=range(4000, 4020), max_steps=60_000, seed=1, **sensors)
    if a.stock_physics:
        omniwheel_fix.untrack(env.data)
    if a.save:
        save(model, env, a.push, a.save, a.seconds)
    else:
        live(model, env, a.push or 10)
    env.close()


if __name__ == "__main__":
    main()
