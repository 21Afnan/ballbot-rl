import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import quaternion
from scipy.linalg import logm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ballbot import ballbot_env as b  # noqa: E402
from ballbot import omniwheel_fix, terrain_noise  # noqa: E402

ZERO = np.zeros(3, np.float32)
TERRAIN = [5000]


@pytest.fixture
def env():
    e = b.Ballbot(terrains=TERRAIN)
    e.reset(seed=0)
    yield e
    e.close()


def wheel_contacts(e):
    """(friction direction, wheel axis with the normal part removed, frame) per wheel contact."""
    for c in e.data.contact:
        geoms = [e.model.geom(g) for g in c.geom]
        wheel = [g for g in geoms if g.name.startswith("wheel_mesh")]
        if wheel and any(g.name == "the_ball" for g in geoms):
            frame = c.frame.reshape(3, 3).copy()  # c.frame is live simulator memory
            axis = e.data.geom_xmat[wheel[0].id].reshape(3, 3)[:, 2]
            axis = axis - axis @ frame[0] * frame[0]
            yield frame[1], axis / np.linalg.norm(axis), frame


# --- physics fix -----------------------------------------------------------

def test_fix_aligns_free_sliding_direction_with_every_wheel_axis(env):
    contacts = []
    for _ in range(100):
        env.step(ZERO)
        contacts += list(wheel_contacts(env))
    assert len(contacts) >= 100
    for direction, axis, frame in contacts:
        assert abs(direction @ axis) == pytest.approx(1, abs=1e-6)
        assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-9)


def test_stock_mujoco_is_misaligned(env):
    omniwheel_fix.untrack(env.data)
    alignment = []
    for _ in range(100):
        env.step(ZERO)
        alignment += [abs(d @ a) for d, a, _ in wheel_contacts(env)]
    assert np.median(alignment) < 0.9


def test_each_simulation_uses_its_own_wheel_axes():
    first, second = b.Ballbot(terrains=TERRAIN), b.Ballbot(terrains=[5001])
    for i, e in enumerate((first, second)):
        e.reset(seed=i)
    for _ in range(50):
        first.step(ZERO), second.step(np.ones(3, np.float32) * 0.1)
    for e in (first, second):
        mujoco.mj_forward(e.model, e.data)
        assert all(abs(d @ a) > 1 - 1e-6 for d, a, _ in wheel_contacts(e))


# --- terrain ---------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 4321])
def test_terrain_equals_original_c_package(seed):
    reference = np.load(Path(__file__).with_name("reference_terrain.npz"))[f"seed{seed}"]
    assert np.abs(terrain_noise.generate_terrain(97, seed=seed) - reference).max() < 2e-6


def test_terrain_range_and_seed():
    t = terrain_noise.generate_terrain(97, seed=1)
    assert t.min() == 0 and t.max() == pytest.approx(1)
    assert np.array_equal(t, terrain_noise.generate_terrain(97, seed=1))
    assert not np.allclose(t, terrain_noise.generate_terrain(97, seed=2))


# --- observations ----------------------------------------------------------

def test_fast_rotation_maths_equals_authors_logm():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.normal(size=4)
        a /= np.linalg.norm(a)
        turn = quaternion.from_rotation_vector(rng.normal(size=3) * 0.3)
        c = quaternion.as_float_array(np.quaternion(*a) * turn)
        ra, rc = (quaternion.as_rotation_matrix(np.quaternion(*q)) for q in (a, c))
        w = logm(ra.T @ rc).real
        ours = b.rotation_vector(b.relative_quaternion(a, c))
        assert np.allclose(ours, [w[2, 1], w[0, 2], w[1, 0]], atol=1e-7)
        r = quaternion.as_rotation_matrix(quaternion.from_rotation_vector(b.rotation_vector(a)))
        assert np.allclose(r, ra, atol=1e-9)


def test_wheel_sensor_reads_the_wheels(env):
    env.data.qvel[:] = np.arange(15) / 10
    names = [env.data.joint(f"wheel_joint_{i}").qvel[0] / 10 for i in range(3)]
    assert np.allclose(env._wheel_speed(), names)


def test_authors_wheel_index_reads_the_body_instead(env):
    env.data.qvel[:] = np.arange(15) / 10
    env.fixed_wheels = False
    base = env.data.joint("base_free_joint").qvel
    assert np.allclose(env._wheel_speed(), base[1:4] / 10)


def test_observation_matches_authors_code():
    """Same state through the authors' _get_obs and ours, cameras included."""
    e = b.Ballbot(cameras=True, fixed_wheels=False, terrains=TERRAIN)
    e.reset(seed=0)
    for _ in range(30):
        e.step(np.array([0.2, -0.1, 0.05], np.float32))
    e.model.opt.disableflags = 0
    before = e.prev_pos, e.prev_orientation
    mujoco.mj_step(e.model, e.data)
    ours = e._get_obs(ZERO)
    e.prev_pos, e.prev_orientation = before[0].astype(np.float32), np.quaternion(*before[1])
    theirs = b.bbot_env.BBotSimulation._get_obs(e, ZERO)
    assert ours.keys() == theirs.keys()
    for k in ours:
        assert np.allclose(ours[k], theirs[k], atol=2e-3), k  # they difference float32 positions
    e.close()


def test_cameras_see_the_new_terrain_after_reset():
    """We refresh the terrain inside the renderer; a fresh renderer must give the same picture."""
    e = b.Ballbot(cameras=True, fixed_wheels=False, terrains=[5000])
    e.reset(seed=0)
    e.terrains = [5003]
    second, _ = e.reset(seed=0)
    fresh = b.Ballbot(cameras=True, fixed_wheels=False, terrains=[5003])
    expected, _ = fresh.reset(seed=0)
    for k in ("rgbd_0", "rgbd_1"):
        assert np.allclose(second[k], expected[k], atol=1e-4)
    e.close(), fresh.close()


def test_goal_is_part_of_the_observation():
    e = b.Ballbot(random_goal=True, terrains=TERRAIN)
    obs, _ = e.reset(seed=3)
    assert obs.shape == e.observation_space.shape == (17,)
    assert np.allclose(obs[-2:], e.goal_2d) and np.linalg.norm(e.goal_2d) == pytest.approx(1)


def turn_everything(e, angle):
    """Rotate robot, ball, velocities and goal about the vertical axis."""
    turn = np.quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))
    c, s = np.cos(angle), np.sin(angle)
    for joint in ("base_free_joint", "ball_free_joint"):
        j = e.data.joint(joint)
        for v in (j.qpos[:2], j.qvel[:2]):
            v[:] = [c * v[0] - s * v[1], s * v[0] + c * v[1]]
        j.qpos[3:] = quaternion.as_float_array(turn * np.quaternion(*j.qpos[3:]))
    e.set_goal(np.arctan2(e.goal_2d[1], e.goal_2d[0]) + angle)


@pytest.mark.parametrize("own_frame", [True, False])
def test_own_frame_makes_heading_irrelevant(own_frame):
    seen = []
    for angle in (0.0, 1.2, -2.5):
        e = b.Ballbot(own_frame=own_frame, random_goal=True, terrain="flat", seed=1)
        e.reset(seed=1)
        for _ in range(60):
            e.step(np.array([0.2, -0.1, 0.05], np.float32))
        turn_everything(e, angle)
        mujoco.mj_forward(e.model, e.data)
        e.prev_pos = e.prev_orientation = None  # velocities restart after the jump
        e._get_obs(ZERO)
        seen.append([e.step(np.array([0.1, 0.2, -0.3], np.float32))[0] for _ in range(20)][-1])
    same = all(np.allclose(seen[0], other, atol=1e-2) for other in seen[1:])
    assert same == own_frame


# --- reward, episode end, pushes -------------------------------------------

def test_reward_formula(env):
    action = np.array([0.5, 0, 0], np.float32)
    env.step(action)
    obs, reward, *_ = env.step(action)
    vel = obs[6:9]
    assert reward == pytest.approx(0.01 * vel[1] - 0.0001 * 0.25 + 0.02, abs=1e-6)


def test_robot_falls_without_control(env):
    for step in range(4000):
        *_, done, _, info = env.step(ZERO)
        if done:
            break
    assert info["failure"] and step < 1000


def test_push_moves_robot_then_stops(env):
    env.start_push(20, 0.0)
    pushed = []
    for _ in range(b.PUSH_STEPS + 5):
        env.step(ZERO)
        pushed.append(env.force[0])
    assert pushed[:b.PUSH_STEPS] == [20] * b.PUSH_STEPS and pushed[-1] == 0


def test_push_does_not_carry_over_to_next_episode(env):
    env.start_push(50, 0.0)
    env.step(ZERO)
    env.reset(seed=0)
    calm = [env.step(ZERO)[0] for _ in range(20)][-1]
    env.reset(seed=0)
    assert np.array_equal(calm, [env.step(ZERO)[0] for _ in range(20)][-1])
    assert not env.data.xfrc_applied.any()


def test_same_seed_same_episode():
    runs = []
    for _ in range(2):
        e = b.Ballbot(seed=5, push=20, random_goal=True, terrains=range(3))
        e.reset()
        runs.append(np.array([e.step(ZERO)[0] for _ in range(60)]))
    assert np.array_equal(*runs)


# --- agents ----------------------------------------------------------------

def test_authors_agent_drives_on_unseen_terrain():
    from ballbot.evaluate import episode, load_agent
    model, sensors = load_agent("authors")
    e = b.Ballbot(max_steps=1500, **sensors)
    r = episode(model, e, 0)
    e.close()
    assert r["survived"] and r["steps"] == 1500 and r["speed"] > 0.1
