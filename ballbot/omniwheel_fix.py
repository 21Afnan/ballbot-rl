"""Omniwheel fix for stock MuJoCo, applied at run time (no rebuild from source).

A wheel must grip along its rolling direction and slide freely along its axis. MuJoCo picks
the friction directions of a sphere-capsule contact arbitrarily, so the authors patch its C
source and rebuild it. MuJoCo exports its table of collision functions, so we replace the
sphere-capsule entry with one that calls the original and then writes the wheel axis into
the contact, which is exactly what the patch does. Only simulations passed to track() change.
"""
import ctypes
import glob
import os

import mujoco
import numpy as np

_SPHERE, _CAPSULE = int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_NTYPES = int(mujoco.mjtGeom.mjNGEOMTYPES)
_FUNC = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_int, ctypes.c_int, ctypes.c_double)
_FRAME_Y = 8 + 3 * 8 + 3 * 8  # bytes: dist, pos[3], frame[0:3], then the second axis
_axes = {}
_keep = None


def track(data):
    """Tell the hook where this simulation keeps its geom orientations."""
    _axes[data._address] = data.geom_xmat


def untrack(data):
    """Back to stock MuJoCo physics for this simulation."""
    _axes.pop(data._address, None)


def install():
    global _keep
    if _keep:
        return
    folder = os.path.dirname(mujoco.__file__)
    names = ("mujoco.dll", "libmujoco.so*", "libmujoco*.dylib")
    lib = ctypes.CDLL([f for n in names for f in glob.glob(os.path.join(folder, n))][0])
    table = (ctypes.c_void_p * (_NTYPES * _NTYPES)).in_dll(lib, "mjCOLLISIONFUNC")
    slot = _SPHERE * _NTYPES + _CAPSULE
    original = _FUNC(table[slot])

    def hook(m, d, con, g1, g2, margin):
        n = original(m, d, con, g1, g2, margin)
        if n and d in _axes:
            axis = _axes[d][g2][[2, 5, 8]]
            ctypes.memmove(con + _FRAME_Y, axis.tobytes(), 24)
        return n

    _keep = _FUNC(hook), original
    table[slot] = ctypes.cast(_keep[0], ctypes.c_void_p).value
