"""How the simulation looks in the app and the clips. Colours and markers only: nothing here touches the physics."""
import mujoco
import numpy as np

PAPER, OURS, OLD = (0.85, 0.47, 0.13), (0.04, 0.46, 0.43), (0.55, 0.36, 0.78)
BOX, ARROW = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ARROW


def dress(model, color):
    """Light ground, coloured robot, softer light. Shapes and masses stay as they are."""
    ground = model.geom("terrain").id
    model.geom_matid[ground], model.geom_rgba[ground] = -1, (0.60, 0.69, 0.73, 1)
    paint(model, color)
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.34, 0.30
    model.vis.quality.offsamples = 8


def paint(model, color):
    for name in ("tower_collision", "ballast", "cam_0_stick", "cam_1_stick"):
        i = model.geom(name).id
        model.geom_matid[i], model.geom_rgba[i] = -1, (*color, 1)


def ground_dots(model):
    """One dot every 0.5 m, lying on the ground, so that movement can be seen."""
    x_half, y_half, top, _ = model.hfield_size[0]
    rows, cols = model.hfield_nrow[0], model.hfield_ncol[0]
    heights = model.hfield_data[:rows * cols].reshape(rows, cols) * top + model.geom_pos[model.geom("terrain").id][2]
    grid = np.arange(-int(2 * x_half) / 2, x_half + 0.01, 0.5)
    at = lambda v, half, n: np.clip(((v + half) / (2 * half) * (n - 1)).round().astype(int), 0, n - 1)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    return np.stack([x, y, heights[at(y, y_half, rows), at(x, x_half, cols)] + 0.004], 1)


def _add(scene, kind, size, position, color):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(position, float), np.eye(3).ravel(), np.asarray(color, np.float32))
    scene.ngeom += 1
    return geom


def picture(renderer, env, camera, dots, trail=(), color=OURS, goal=True):
    """The scene with dots, the path so far, a red arrow (wanted direction) and a yellow arrow (push). Light sky."""
    renderer.update_scene(env.data, camera)
    scene, base = renderer.scene, env.data.xpos[env.base]
    for p in dots[np.abs(dots[:, :2] - base[:2]).max(1) < 3]:
        _add(scene, BOX, (0.012, 0.012, 0.003), p, (0.35, 0.42, 0.48, 1))
    for p in trail:
        _add(scene, BOX, (0.013, 0.013, 0.004), p, (*color, 0.9))
    start = base + [0, 0, 0.5]
    arrows = [(np.append(env.goal_2d, 0), 0.4, (0.9, 0.15, 0.15, 1))] if goal else []
    if env.force.any():
        arrows.append((env.force / np.linalg.norm(env.force), 0.65, (1, 0.72, 0, 1)))
    for direction, length, tint in arrows:
        mujoco.mjv_connector(_add(scene, ARROW, np.zeros(3), np.zeros(3), tint), ARROW, 0.022, start, start + direction * length)
    image = renderer.render().copy()
    sky = ~image.any(2)  # nothing drawn there
    fade = np.linspace(0, 1, len(image))[:, None]
    image[sky] = np.broadcast_to(((1 - fade) * (214, 230, 238) + fade * (244, 248, 250))[:, None], image.shape)[sky]
    return image


def tilt(env):
    """Degrees from upright. The robot counts as fallen at 20."""
    return float(np.degrees(np.arccos(np.clip(env.data.xmat[env.base][8], -1, 1))))


def ground_below(env):
    """A point on the ground under the robot, for the trail."""
    ball = env.data.geom("the_ball")
    return ball.xpos - [0, 0, env.model.geom("the_ball").size[0] - 0.01]
