"""
mufasa.pose3d.rear_back
=======================

Patch 122my: the back's labels of a rat that is up, on one smooth curve.

One camera above does not see how high a label is. Raised, the back was put together from two places: the
pelvis pitched to the angle usual for the head's height, the labels in front of it fitted between. In rears
that left a kink (steep at the pelvis, flat at the loin, steep again: ``back_L2`` too low), which no rat's
back can make. What is seen is how much the back is foreshortened: a stretch of back as long as the rat's
own, seen short, is steep.

So where the shoulders are raised, the five back labels' heights are solved again together, each staying
on its camera ray:

* each stretch between neighbours about as long as in this rat with its shoulders low (10 %; the neck 15 %);
* the slope changing evenly along the back (12° between neighbouring bends), and the back never hollow;
* the tail base 20–75 mm high (× size), as the hind paws are on the floor;
* near where they were (15 mm at the tail base, whose height the hips' height gives, to 35 mm further forward; the
  neck in line with the shoulders, 15° up, ±30°), smooth in time (8 mm a frame), within the body's height limits.

The more the shoulders are raised (:data:`RAISED_MM`, × the rat's size), the more this decides; low frames
are left as they are. The hips' labels move up or down with the pelvis.
"""
from __future__ import annotations

import numpy as np

RAISED_MM = (75.0, 115.0)        # back_T4's or the head's height: from where this starts, to where it decides
LENGTH, NECK_LENGTH = 0.10, 0.15
EVEN_DEG, HOLLOW_DEG = 12.0, 3.0
NECK_DEG, NECK_SD_DEG = 15.0, 30.0     # the neck against the shoulders' slope, + raised
STAY_MM = (15.0, 25.0, 35.0, 35.0, 35.0)                            # tail end → shoulders
HOLD_MM, STEP_MM, LIMIT_MM = 1.0, 8.0, 1.0
TAIL_BASE_MM = (20.0, 75.0)       # back_V2 no lower or higher (× size): the hind paws are on the floor
SPAN_MM = 188.5                   # the back's labels, tail base to head, of a rat of size 1 (72 weighed recordings)
PAD = 15                          # frames either side of a raised run, solved with it


def own_lengths(P: np.ndarray, z_shoulder: np.ndarray, low_mm: float) -> np.ndarray | None:
    """The rat's distances between neighbours along the back (tail end → head): medians with the shoulders low."""
    ok = np.isfinite(P).all((1, 2)) & (z_shoulder < low_mm)
    if ok.sum() < 30:
        return None
    return np.median(np.linalg.norm(np.diff(P[ok], axis=1), axis=2), axis=0)


def _residual(z, C, D, head, hd, L, z0, sig, lo, hi, w):
    """(N, r) the terms of each frame on its own; ``z`` (N, 5) heights, tail end first."""
    Q = C + ((z - C[2]) / D[..., 2])[..., None] * D
    n = np.concatenate([Q, head[:, None]], 1)
    s = np.diff(n, axis=1)
    ln = np.linalg.norm(s, axis=2)
    e = np.unwrap(np.arctan2(s[..., 2], np.einsum("nkc,nc->nk", s[..., :2], hd)), axis=1)
    b = np.diff(e[:, :4], axis=1)                       # at back_L6, back_L2, back_T8: + hollow
    r = np.deg2rad
    return np.concatenate([
        (z - z0) / sig,
        w[:, None] * (ln / L - 1) / np.array([LENGTH] * 4 + [NECK_LENGTH]),
        w[:, None] * np.diff(b, axis=1) / r(EVEN_DEG),
        w[:, None] * np.maximum(b, 0) / r(HOLLOW_DEG),
        (w * ((e[:, 4] - e[:, 3] + np.pi) % (2 * np.pi) - np.pi - r(NECK_DEG)) / r(NECK_SD_DEG))[:, None],
        np.maximum(z - hi, 0) / LIMIT_MM, np.maximum(lo - z, 0) / LIMIT_MM], 1)


def _solve(z0, *a, iters: int = 40):
    """Levenberg–Marquardt over all frames of a run at once; the frames are tied by the steps in time."""
    from scipy.linalg import solveh_banded
    N, k = z0.shape
    z, lam = z0.copy(), 1e-2

    def cost(q):
        r = _residual(q, *a)
        return r, 0.5 * (r * r).sum() + 0.5 * (np.diff(q, axis=0) ** 2).sum() / STEP_MM ** 2
    r, c = cost(z)
    t = 1.0 / STEP_MM ** 2
    deg = np.full(N, 2 * t)
    deg[[0, -1]] = t if N > 1 else 0.0
    for _ in range(iters):
        J = np.empty((N, r.shape[1], k))
        for i in range(k):
            q = z.copy()
            q[:, i] += 1e-3
            J[..., i] = (_residual(q, *a) - r) / 1e-3
        H = np.einsum("nri,nrj->nij", J, J)
        g = np.einsum("nri,nr->ni", J, r)
        d = np.diff(z, axis=0) * t
        g[1:] += d
        g[:-1] -= d
        H[:, np.arange(k), np.arange(k)] += deg[:, None]
        better = False
        for _ in range(8):
            ab = np.zeros((k + 1, N * k))                 # lower bands
            for i in range(k):
                for j in range(i, k):
                    ab[j - i, i::k] = H[:, j, i]
            ab[0] += lam * np.maximum(ab[0], 1e-9)
            ab[k, : (N - 1) * k] = -t
            step = solveh_banded(ab, -g.ravel(), lower=True).reshape(N, k)
            rn, cn = cost(z + step)
            if cn < c:
                better = True
                break
            lam *= 10
        if not better:
            break
        done = c - cn < 1e-6 * c and np.abs(step).max() < 0.05
        z, r, c, lam = z + step, rn, cn, max(lam * 0.2, 1e-9)
        if done:
            break
    return z


def refit_raised_back(X: dict, center, spine_tail_first, head: str, hips=(), *, zrange=None,
                      zmax: float = 1e9) -> dict:
    """``X``: label → (T, 3) mm, changed in place. ``spine_tail_first``: the five back labels, tail end first;
    ``zrange(name)`` → (lowest, highest). Returns a report."""
    names = list(spine_tail_first)
    C = np.asarray(center, float)
    P = np.stack([X[m] for m in names] + [X[head]], 1).astype(float)
    L = own_lengths(P, P[:, 4, 2], RAISED_MM[0])
    scale = 1.0 if L is None else float(np.clip(L.sum() / SPAN_MM, 0.6, 1.5))          # the rat's size
    up = np.maximum(P[:, 4, 2], P[:, 5, 2] - 15.0 * scale)
    a, b = RAISED_MM[0] * scale, RAISED_MM[1] * scale
    ok = np.isfinite(P).all((1, 2))
    w = np.where(ok, np.clip((up - a) / (b - a), 0, 1), 0.0)
    w = w * w * (3 - 2 * w)
    rep = {"frames": int((w > 0.5).sum()), "lengths_mm": None if L is None else [round(float(v), 1) for v in L]}
    if L is None or not (w > 0).any():
        rep["note"] = "no raised frames" if L is not None else "too few low frames to know the rat's back"
        return rep
    lims = [zrange(m) if zrange else (0.0, np.inf) for m in names]
    lo, hi = np.array([q[0] for q in lims]), np.minimum([q[1] for q in lims], zmax)
    lo[0], hi[0] = max(lo[0], TAIL_BASE_MM[0] * scale), min(hi[0], TAIL_BASE_MM[1] * scale)
    hd = P[:, 5, :2] - P[:, 0, :2]
    hd = hd / np.maximum(np.linalg.norm(hd, axis=1, keepdims=True), 1e-6)
    # runs of raised frames with some low ones either side, of frames with every label
    grow = np.convolve((w > 0).astype(int), np.ones(2 * PAD + 1, int), "same") > 0
    grow &= ok
    d = np.diff(np.r_[0, grow.astype(int), 0])
    before = P[:, :5, 2].copy()
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        q = P[s:e]
        z0 = q[:, :5, 2]
        # held where the back is low, free to move where it is raised
        sig = np.exp(np.log(HOLD_MM) + w[s:e, None] * (np.log(STAY_MM) - np.log(HOLD_MM)))
        D = q[:, :5] - C
        z = _solve(np.clip(z0, lo + 1e-3, hi - 1e-3), C, D, q[:, 5], hd[s:e], L, z0, sig, lo, hi, w[s:e])
        z = np.clip(z, np.minimum(lo, z0), np.maximum(hi, z0))
        P[s:e, :5] = C + ((z - C[2]) / D[..., 2])[..., None] * D
    for i, m in enumerate(names):
        X[m] = P[:, i]
    dz = P[:, :5, 2] - before
    rise = dz[:, :2].mean(1)                                             # the pelvis's two labels
    for m in hips:
        if m in X:
            q = X[m] - C
            z = np.clip(X[m][:, 2] + np.nan_to_num(rise), 3, None)
            X[m] = np.where(np.abs(np.nan_to_num(rise))[:, None] > 0, C + ((z - C[2]) / q[:, 2])[:, None] * q, X[m])
    k = w > 0.5
    rep["moved_mm_median"] = {m: round(float(np.median(dz[k, i])), 1) for i, m in enumerate(names)}
    return rep


__all__ = ["RAISED_MM", "own_lengths", "refit_raised_back"]
