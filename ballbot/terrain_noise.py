"""Simplex terrain noise in plain NumPy.

Port of snoise2(..., repeatx, repeaty) from the `noise` package (MIT, (c) 2008 Casey
Duncan), which needs a C compiler on Windows. Same tables, same formulas, float32.
"""
import itertools

import numpy as np

_P = np.frombuffer(bytes.fromhex(
    "97a0895b5a0f830dc95f6035c2e907e18c24671e458e086325f0150a17be0694f778ea4b001ac53e"
    "5efcdbcb75230b2039b12158ed953857ae147d88aba844af4aa547868b301ba64d929ee7536fe57a"
    "3cd385e6dc695c29372ef528f4668f3641193fa101d85049d14c84bbd05912a9c8c4878274bc9f56"
    "a4646dc6adba034034d9e2fa7c7b05ca2693767eff5255d4cfce3be32f103a11b6bd1c2adfb7aad5"
    "77f898022c9aa346dd99659ba72bac09811627fd13626c6e4f71e0e8b2b97068daf661e4fb22f2c1"
    "eed2900cbfb3a2f1513391ebf90eef6b31c0d61fb5c76a9db854ccb07379322d7f0496fe8aeccd5d"
    "de72431d1848f38d80c34e42d73d9cb4"
), np.uint8).astype(np.int32)
_PERM = np.concatenate([_P, _P])
_SIMPLEX = np.array(list(
    "0123013200000231000000000000123002130000031203210000000000001320"
    "0000000000000000000000000000000012030000130200000000000023012310"
    "1023103200000000000020310000213000000000000000000000000000000000"
    "2013000000000000301230210000312021030000000000003102000032013210"
), np.int32).reshape(64, 4)
# 32 gradients: the zero moves from the first coordinate to the last
_GRAD4 = np.array([s[:k] + (0,) + s[k:] for k in range(4)
                   for s in itertools.product((1, -1), repeat=3)], np.float32)
_F4, _G4 = np.float32(0.30901699437494745), np.float32(0.1381966011250105)


def _noise4(p):
    """p: (4, ...) float32 coordinates."""
    cell = np.floor(p + p.sum(0) * _F4)
    d = p - (cell - cell.sum(0) * _G4)
    x, y, z, w = d
    rank = _SIMPLEX[(x > y) * 32 + (x > z) * 16 + (y > z) * 8 + (x > w) * 4 + (y > w) * 2 + (z > w)]
    rank = np.moveaxis(rank, -1, 0)
    base = cell.astype(np.int32) & 255
    total = np.zeros(p.shape[1:], np.float32)
    for corner in range(5):
        step = (rank >= 4 - corner).astype(np.int32)
        q = d - step + corner * _G4
        i, j, k, l = base + step
        g = _GRAD4[_PERM[i + _PERM[j + _PERM[k + _PERM[l]]]] & 31]
        t = np.maximum(np.float32(0.6) - (q * q).sum(0), 0)
        total += t ** 4 * (np.moveaxis(g, -1, 0) * q).sum(0)
    return 27 * total


def _sin(x):  # the C code's fast sine: x in half turns
    x = x - 2 * np.round(x / 2)
    y = x - x * np.abs(x)
    return y * (np.float32(3.1) + np.float32(3.6) * np.abs(y))


def generate_terrain(n, scale=25.0, octaves=4, persistence=0.2, lacunarity=2, seed=0, repeat=1024):
    """Same terrain as the authors' generate_perlin_terrain, flattened, scaled to [0, 1]."""
    a = (np.arange(n) / scale).astype(np.float32) * np.float32(2 / repeat)
    r = np.float32(repeat / np.pi / 2)
    s, c = _sin(a) * r, _sin(a + np.float32(0.5)) * r + np.float32(seed)
    p = np.stack([*np.broadcast_arrays(s[:, None], s[None, :], c[:, None], c[None, :])])
    total = sum(_noise4(p * np.float32(lacunarity ** o)) * np.float32(persistence ** o)
                for o in range(octaves)).astype(np.float64)
    return ((total - total.min()) / (total.max() - total.min() + 1e-8)).ravel()
