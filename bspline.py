"""Clamped uniform cubic B-spline over a grid of control points.

The surface is separable: with B_v (rows out x rows of controls) and B_u (cols
out x cols of controls), every coordinate of the map is B_v @ C @ B_u.T. The
basis is clamped, so the first and last control of each row and column sit
exactly on the edge of the surface, and the identity map (each output point
taken from the same normalized point of the input) is reproduced exactly by
putting the controls on their Greville abscissae.
"""
from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import BSpline

DEGREE = 3


def _knots(n_ctrl, k=DEGREE):
    if n_ctrl <= k:
        raise ValueError("a degree-{} B-spline needs more than {} controls".format(k, k))
    return np.r_[[0.0] * k, np.linspace(0.0, 1.0, n_ctrl - k + 1), [1.0] * k]


def basis(n_ctrl, n_out, k=DEGREE):
    """(n_out, n_ctrl) matrix: the basis at n_out points spread over [0, 1],
    both ends included."""
    t = np.linspace(0.0, 1.0, n_out)
    return basis_at(n_ctrl, t, k)


def basis_at(n_ctrl, t, k=DEGREE):
    """(len(t), n_ctrl) matrix: the basis at parameters t in [0, 1]."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return BSpline.design_matrix(t, _knots(n_ctrl, k), k).toarray()


def basis_ext(n_ctrl, t, k=DEGREE, eps=1e-5):
    """(len(t), n_ctrl) matrix at any t: the B-spline inside [0, 1], and
    outside it the straight line leaving the end with the end's slope. Still
    linear in the controls, so a map over a wider domain costs the same."""
    t = np.asarray(t, dtype=np.float64)
    tc = np.clip(t, 0.0, 1.0)
    b = basis_at(n_ctrl, tc, k)
    out = t != tc
    if out.any():
        lo = np.clip(tc[out] - eps, 0.0, 1.0)
        hi = np.clip(tc[out] + eps, 0.0, 1.0)
        slope = (basis_at(n_ctrl, hi, k) - basis_at(n_ctrl, lo, k)) / (hi - lo)[:, None]
        b[out] += (t[out] - tc[out])[:, None] * slope
    return b


def evaluate_at(ctrl, t_rows, t_cols):
    """(2, Kh, Kw) controls -> (2, len(t_rows), len(t_cols)) map on the grid of
    those parameters, continued linearly outside [0, 1]."""
    bv = basis_ext(ctrl.shape[1], t_rows)
    bu = basis_ext(ctrl.shape[2], t_cols)
    return np.stack([bv @ ctrl[c] @ bu.T for c in range(ctrl.shape[0])])


def evaluate_points(ctrl, t_rows, t_cols):
    """(2, Kh, Kw) controls -> (2, *shape) map at scattered parameter pairs
    (t_rows[i], t_cols[i]) of any common shape, continued linearly outside [0, 1]."""
    shape = np.shape(t_rows)
    bv = basis_ext(ctrl.shape[1], np.ravel(t_rows))
    bu = basis_ext(ctrl.shape[2], np.ravel(t_cols))
    return np.stack([((bv @ ctrl[c]) * bu).sum(1).reshape(shape) for c in range(ctrl.shape[0])])


def greville(n_ctrl, k=DEGREE):
    """Parameters in [0, 1] whose controls reproduce a linear function."""
    kn = _knots(n_ctrl, k)
    return np.array([kn[i + 1:i + k + 1].mean() for i in range(n_ctrl)])


def identity_controls(ctrl_grid):
    """(2, Kh, Kw) controls of the identity map in normalized coordinates:
    channel 0 is x, channel 1 is y, both in [-1, 1]."""
    kh, kw = ctrl_grid
    gx = 2.0 * greville(kw) - 1.0
    gy = 2.0 * greville(kh) - 1.0
    return np.stack([np.broadcast_to(gx[None, :], (kh, kw)),
                     np.broadcast_to(gy[:, None], (kh, kw))]).astype(np.float64)


def evaluate(ctrl, out_shape):
    """numpy: (2, Kh, Kw) controls -> (2, H, W) map, H x W points corner to corner."""
    kh, kw = ctrl.shape[1:]
    bv = basis(kh, out_shape[0])
    bu = basis(kw, out_shape[1])
    return np.einsum("hi,cij,wj->chw", bv, ctrl, bu)


@lru_cache(maxsize=64)
def basis_cached(n_ctrl, n_out):
    """basis(n_ctrl, n_out), computed once: for grids used again and again.
    Read-only."""
    b = basis(n_ctrl, n_out)
    b.setflags(write=False)
    return b


@lru_cache(maxsize=32)
def _pinv_basis(n_ctrl, n_out):
    return np.linalg.pinv(basis(n_ctrl, n_out))


def fit(grid_map, ctrl_grid):
    """Least-squares controls (2, Kh, Kw) of a map sampled corner to corner on
    a (2, H, W) grid. The system is the Kronecker product of the two 1D
    bases, so its least-squares solution is pinv(B_v) M pinv(B_u).T."""
    h, w = grid_map.shape[1:]
    pv = _pinv_basis(ctrl_grid[0], h)
    pu = _pinv_basis(ctrl_grid[1], w)
    return np.stack([pv @ grid_map[c] @ pu.T for c in range(grid_map.shape[0])])


class BSplineDecoder(torch.nn.Module):
    """Fixed layer, no weights: (B, 2, Kh, Kw) controls -> (B, 2, H, W) map."""

    def __init__(self, ctrl_grid, out_shape):
        super().__init__()
        self.ctrl_grid = tuple(ctrl_grid)
        self.out_shape = tuple(out_shape)
        self.register_buffer("bv", torch.tensor(basis(ctrl_grid[0], out_shape[0]), dtype=torch.float32))
        self.register_buffer("bu", torch.tensor(basis(ctrl_grid[1], out_shape[1]), dtype=torch.float32))

    def forward(self, ctrl):
        return torch.matmul(torch.matmul(self.bv, ctrl), self.bu.t())
