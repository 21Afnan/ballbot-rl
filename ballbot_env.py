"""The authors' ballbot environment, made to run on an ordinary laptop, plus our extensions.

`official/` is the paper's code, unmodified. This file imports it and changes only:
  1. MuJoCo omniwheel fix at run time        (omniwheel_fix.py)
  2. terrain without a C compiler            (terrain_noise.py)
  3. fast angular velocity, optional cameras
  4. ours: correct wheel sensors, pushes, any driving direction
"""
import contextlib
import ctypes
import functools
import sys
import types
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import omniwheel_fix
import terrain_noise

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE / "official"
sys.path[:0] = [str(OFFICIAL), str(OFFICIAL / "ballbotgym")]
sys.modules.setdefault("noise", types.SimpleNamespace(snoise2=None))  # replaced by terrain_noise

import ballbotgym  # noqa: E402
from ballbotgym import Rewards, bbot_env, terrain  # noqa: E402

# shortcut: the terrain is recomputed only for new seeds; 64 terrains are about 45 MB
_terrain = functools.lru_cache(maxsize=64)(lambda n, seed: terrain_noise.generate_terrain(n, seed=seed))
terrain.generate_perlin_terrain = lambda n, seed: _terrain(n, int(seed))
bbot_env.warnings_stdout_off = contextlib.nullcontext  # it reopened stderr on every step
omniwheel_fix.install()

def _full_speed():
    """Windows puts programs without a window on slow, power-saving cores. Opt out for this process."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # version, "execution speed", throttling off
        kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, state, ctypes.sizeof(state))


_full_speed()

PUSH_STEPS = 50  # a push lasts 0.1 s


def rotation_vector(q):
    """Rotation vector of a unit quaternion (w, x, y, z), angle in [0, pi]."""
    w, v = (q[0], q[1:]) if q[0] >= 0 else (-q[0], -q[1:])
    s = np.sqrt(v @ v)
    return v * (2.0 if s < 1e-9 else 2 * np.arctan2(s, w) / s)


def relative_quaternion(a, b):
    """conj(a) * b: the rotation from a to b, seen from a."""
    w, x, y, z = a[0], -a[1], -a[2], -a[3]
    return np.array([w * b[0] - x * b[1] - y * b[2] - z * b[3],
                     w * b[1] + x * b[0] + y * b[3] - z * b[2],
                     w * b[2] - x * b[3] + y * b[0] + z * b[1],
                     w * b[3] + x * b[2] - y * b[1] + z * b[0]])


def remove_heading(q):
    """Split an orientation into (tilt as a rotation vector, heading angle)."""
    heading = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    turn = np.array([np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    return rotation_vector(relative_quaternion(turn, q)), heading


class _NoCameras:
    def reset(self, model):
        pass


def _new_terrain_only(self, model):
    """The authors rebuild both renderers every episode, which leaks about 100 MB each time."""
    for renderer in (self._renderer_rgb, self._renderer_d):
        if renderer is not None:
            renderer._gl_context.make_current()
            mujoco.mjr_uploadHField(model, renderer._mjr_context, 0)


bbot_env.RGBDInputs.reset = _new_terrain_only


class Ballbot(bbot_env.BBotSimulation):
    """
    cameras      True: the paper's dict observation with 2 depth images. False: a flat vector.
    fixed_wheels True: read the real wheel speeds. False: the authors' indexing (see README).
    push         largest random push in newtons, one every 1 to 2 seconds. 0 = none.
    random_goal  True: a new driving direction each episode, given to the agent. False: always +y.
    own_frame    True: tilt, velocity and goal are given relative to the robot's own front, so
                 slowly spinning on the ball changes nothing. False: relative to the room.
    terrains     terrain seeds to draw from (None = the authors' 0 to 9,999).
    """

    def __init__(self, terrain="perlin", seed=0, cameras=False, fixed_wheels=True, push=0.0,
                 random_goal=False, own_frame=False, terrains=None, gui=False, max_steps=4000):
        super().__init__(ballbotgym._xml_path, GUI=gui, disable_cameras=not cameras,
                         max_ep_steps=max_steps, terrain_type=terrain, eval_env=[True, seed])
        omniwheel_fix.track(self.data)
        self.flat, self.fixed_wheels, self.push = not cameras, fixed_wheels, push
        self.random_goal, self.own_frame, self.terrains = random_goal, own_frame, terrains
        self.base = self.model.body("base").id
        self.wheels = [self.model.joint(f"wheel_joint_{i}").dofadr[0] for i in range(3)]
        self.force = np.zeros(3)
        self.next_push = 0
        if self.flat:
            self.rgbd_inputs = _NoCameras()
            size = 15 + 2 * (random_goal or own_frame)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    def close(self):
        if self.flat:
            if self.passive_viewer:
                self.passive_viewer.close()
        else:
            super().close()

    def set_goal(self, angle):
        """Drive towards `angle` (radians, 0 = +x)."""
        self.goal_2d = np.array([np.cos(angle), np.sin(angle)])
        self.reward_obj = Rewards.DirectionalReward(target_direction=self.goal_2d)

    def _reset_goal_and_reward_objs(self):
        self.set_goal(self._np_random.uniform(-np.pi, np.pi) if self.random_goal else np.pi / 2)

    def _reset_terrain(self):
        if self.terrains is None:
            return super()._reset_terrain()
        rng, seed = self._np_random, int(self._np_random.choice(self.terrains))
        self._np_random = types.SimpleNamespace(integers=lambda *a: seed)
        try:
            return super()._reset_terrain()
        finally:
            self._np_random = rng

    def _wheel_speed(self):
        # the authors index qvel by joint id (1, 2, 3), which is the base's y, z and roll velocity
        speed = self.data.qvel[self.wheels if self.fixed_wheels else [1, 2, 3]] / 10
        return np.clip(speed, -2, 2).astype(np.float32)

    def _get_obs(self, last_ctrl):
        if not self.flat:
            images = self._images()
        position, q = self.data.xpos[self.base].copy(), self.data.xquat[self.base].copy()
        vel = spin = np.zeros(3)
        if self.prev_pos is not None:
            vel = np.clip((position - self.prev_pos) / self.opt_timestep, -2, 2)
            spin = np.clip(rotation_vector(relative_quaternion(self.prev_orientation, q))
                           / self.opt_timestep, -2, 2)
        self.prev_pos, self.prev_orientation = position, q
        obs = {"orientation": rotation_vector(q).astype(np.float32),
               "angular_vel": spin.astype(np.float32), "vel": vel.astype(np.float32),
               "motor_state": self._wheel_speed(), "actions": last_ctrl}
        if not self.flat:
            obs.update(images)
            obs["relative_image_timestamp"] = np.array(
                [self.data.time - self.prev_im_pair.ts], np.float32)
        return obs

    def _images(self):
        pair = self.prev_im_pair
        if pair.im_0 is None or self.data.time - pair.ts >= 1 / self.camera_frame_rate:
            pair.im_0, pair.im_1 = (self.rgbd_inputs(self.data, c).astype(np.float32)
                                    for c in ("cam_0", "cam_1"))
            pair.ts = self.data.time
        return {"rgbd_0": pair.im_0.transpose(2, 0, 1), "rgbd_1": pair.im_1.transpose(2, 0, 1)}

    def _out(self, obs):
        if not self.flat:
            return obs
        tilt, vel, goal = obs["orientation"], obs["vel"], np.asarray(self.goal_2d)
        if self.own_frame:  # turning speed and wheels are already relative to the robot
            tilt, heading = remove_heading(self.data.xquat[self.base])
            c, s = np.cos(heading), np.sin(heading)
            to_robot = np.array([[c, s], [-s, c]])
            vel, goal = np.append(to_robot @ vel[:2], vel[2]), to_robot @ goal
        parts = [tilt, obs["angular_vel"], vel, obs["motor_state"], obs["actions"]]
        return np.concatenate(parts + [goal] * (self.random_goal or self.own_frame)).astype(np.float32)

    def reset(self, seed=None, options=None):
        self.force = np.zeros(3)  # a push must not carry over into the next episode
        obs, info = super().reset(seed=seed)
        self.next_push = self._np_random.integers(500, 1000)
        return self._out(obs), info

    def start_push(self, newtons, angle):
        self.force = newtons * np.array([np.cos(angle), np.sin(angle), 0])
        self.push_end = self.step_counter + PUSH_STEPS

    def step(self, action):
        if self.push and self.step_counter == self.next_push:
            self.start_push(self._np_random.uniform(0, self.push), self._np_random.uniform(0, 2 * np.pi))
            self.next_push += self._np_random.integers(500, 1000)
        if self.force.any():
            if self.step_counter >= self.push_end:
                self.force = np.zeros(3)
            self.data.xfrc_applied[self.base, :3] = self.force  # the authors' step clears it
        obs, reward, terminated, truncated, info = super().step(np.asarray(action))
        return self._out(obs), float(reward), terminated, truncated, info


def load_authors_policy():
    """The PPO agent the authors ship, loaded on the CPU."""
    import torch
    from stable_baselines3 import PPO
    original = torch.load

    def load(*args, **kwargs):
        module = original(*args, **{**kwargs, "map_location": "cpu"})
        if hasattr(module, "p_sum"):  # saved from a GPU: the exact checksum differs by rounding
            total = sum(p.abs().sum().item() for p in module.parameters() if p.requires_grad)
            assert abs(total - module.p_sum) < 1e-5 * total, "encoder file is damaged"
            module.p_sum = total
        return module

    torch.load = load
    try:
        encoder = str(OFFICIAL / "encoder_frozen" / "encoder_epoch_53")
        import policies
        return PPO.load(OFFICIAL / "trained_agents" / "example_model.zip", device="cpu", custom_objects={
            "lr_schedule": lambda _: 1e-5, "learning_rate": 1e-5, "clip_range": lambda _: 0.015,
            "policy_kwargs": dict(
                activation_fn=torch.nn.LeakyReLU, net_arch=dict(pi=[128] * 4, vf=[128] * 4),
                features_extractor_class=policies.Extractor,
                features_extractor_kwargs={"frozen_encoder_path": encoder},
                optimizer_class=torch.optim.AdamW, optimizer_kwargs={"weight_decay": 0.01})})
    finally:
        torch.load = original
