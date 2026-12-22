"""
mufasa.pose3d.stride_clock
==========================

Patch 122mv: where in its stride a walking rat is, read from how its body sways.

The gait model's own stride clock starts at 0 on the first frame and turns at speed ÷ stride: nothing
tells it which foot is down, and on pressure plates its timing is no better than chance. But the back,
hips, head and tail sway once per stride. A :class:`StrideClock` is fitted on touch-downs that were
measured (plates, or labelled paws) and reads the phase of each limb pair from the markers alone:

1. **Features** — the markers in the body's frame (along and across the back, its own movement taken
   out) in a window of ± :data:`HALF_STRIDES` strides round the frame, the stride's length in time from
   the body's speed, so a slow stride and a fast one look alike.
2. **Decoder** — a ridge regression from those to the cosine and sine of the phase: 0 when the pair's
   left paw touches down, ½ when its right does. The hind and the fore pair have a clock each: their
   timing against each other is loose in freely moving rats. Every touch-down is used twice, the second
   time mirrored (left for right), so the clock favours neither side.
3. **Tracking** — forwards and backwards over the recording, the phase turning at about speed ÷ stride
   (× 0.6 to 1.6, changing slowly), so it runs on smoothly where one frame's sway is unclear.

It holds for walking: the calibration uses it from ``clock_min_speed_mm_s`` up (122mu).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MARKERS = ("back_L2", "back_L6", "back_T4", "back_T8", "back_V2", "head_back", "head_left", "head_mid", "head_nose",
           "head_right", "hip_left", "hip_right", "tail_V18", "tail_V32", "tail_V6")
HALF_STRIDES = 0.75
SAMPLES = 17                    # per window
RIDGE = 0.1
JITTER_S = (-2 / 30, -1 / 30, 0.0, 1 / 30, 2 / 30)       # each touch-down also just before and after, its phase moved on
MIN_SPEED = 60.0                # mm/s: the stride's duration is held below this
PERIOD_S = (0.25, 1.0)
BINS = 36
RATES = (0.6, 0.8, 1.0, 1.25, 1.6)
KAPPA = 1.0                     # how much one frame's sway counts (at 30 fps)
WANDER = 0.25                   # phase noise, cycles per √cycle
RATE_STAYS = 0.95
SIDE = {"L": 0.0, "R": 0.5}


def _mirror(names):
    swap = {"left": "right", "right": "left"}
    return [names.index("_".join(swap.get(w, w) for w in n.split("_"))) for n in names]


def _prepare(names, xyz, fps):
    """(T, J, 2) markers with gaps filled, and the body's speed (mm/s)."""
    from scipy.ndimage import gaussian_filter1d
    names = list(names)
    missing = [m for m in MARKERS if m not in names]
    if missing:
        raise ValueError(f"the stride clock needs the markers it was fitted on; missing: {missing}")
    P = np.asarray(xyz, float)[:, [names.index(m) for m in MARKERS], :2].copy()
    i = np.arange(len(P))
    for j in range(P.shape[1]):
        ok = np.isfinite(P[:, j]).all(1)
        if ok.sum() < 5:
            raise ValueError(f"the stride clock needs {MARKERS[j]}: seen in {ok.sum()} frames")
        for c in range(2):
            P[:, j, c] = np.interp(i, i[ok], P[ok, j, c])
    hip = (P[:, MARKERS.index("hip_left")] + P[:, MARKERS.index("hip_right")]) / 2
    mid = (hip + P[:, MARKERS.index("back_T8")]) / 2
    v = np.linalg.norm(np.gradient(gaussian_filter1d(mid, 0.2 * fps, axis=0), 1.0 / fps, axis=0), axis=1)
    return P, v


def _features(P, v, t, fps, stride, mirror=False):
    """Windows round the (fractional) rows ``t``: features (K, F) and the stride's duration (s)."""
    T, n = len(P), SAMPLES
    vt = np.interp(t, np.arange(T), v)
    per = np.clip((stride[0] + stride[1] * vt) / np.maximum(vt, MIN_SPEED), *PERIOD_S)
    u = np.linspace(-1, 1, n)
    k = np.clip(np.asarray(t, float)[:, None] + u[None] * (HALF_STRIDES * fps * per)[:, None], 0, T - 1)
    k0 = np.clip(np.floor(k).astype(int), 0, T - 2)
    f = (k - k0)[..., None, None]
    Q = P[k0] * (1 - f) + P[k0 + 1] * f
    hip = (Q[:, :, MARKERS.index("hip_left")] + Q[:, :, MARKERS.index("hip_right")]) / 2
    a = (Q[:, :, MARKERS.index("back_T8")] - hip).mean(1)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    left = np.stack([-a[:, 1], a[:, 0]], -1)
    q = Q - hip.mean(1)[:, None, None]
    lon, lat = np.einsum("knjc,kc->knj", q, a), np.einsum("knjc,kc->knj", q, left)
    if mirror:
        m = _mirror(list(MARKERS))
        lon, lat = lon[:, :, m], -lat[:, :, m]
    x = np.concatenate([lon, lat], 2)
    B = np.stack([np.ones(n), u], 1)
    x = x - np.einsum("nm,kmj->knj", B @ np.linalg.pinv(B), x)            # the body's own travel out
    return x.reshape(len(k), -1), per


def track_phase(z, rate, fps: float = 30.0, *, kappa: float = KAPPA, wander: float = WANDER) -> np.ndarray:
    """The phase followed forwards and backwards through one frame's readings ``z`` (T,) (complex: its
    angle the phase, its size how clear), turning ``rate`` (T,) cycles a frame. Complex (T,): the mean
    direction and, in its size, how sure (0…1)."""
    z, rate = np.asarray(z, complex), np.maximum(np.asarray(rate, float), 0.0)
    T, nr = len(z), len(RATES)
    grid = np.arange(BINS) / BINS
    look = np.exp(kappa * 30.0 / fps * np.minimum(np.abs(z), 1.0)[:, None]
                  * (np.cos(2 * np.pi * grid[None] - np.angle(z)[:, None]) - 1))
    fr = np.fft.fftfreq(BINS) * BINS
    spread = np.exp(-2 * (np.pi * fr[None]) ** 2 * wander ** 2 * np.maximum(rate, 1e-3)[:, None])
    turn = np.stack([np.exp(-2j * np.pi * fr[None] * rate[:, None] * m) * spread for m in RATES], 1)       # T, R, B
    A = np.eye(nr) * RATE_STAYS
    for i in range(nr):
        near = [j for j in (i - 1, i + 1) if 0 <= j < nr]
        A[i, near] = (1 - RATE_STAYS) / len(near)
    fwd = np.zeros((T, nr, BINS))
    p = np.full((nr, BINS), 1.0 / BINS / nr)
    for t in range(T):
        if t:
            p = A.T @ np.clip(np.fft.ifft(np.fft.fft(p, axis=1) * turn[t], axis=1).real, 0, None)
        p = p * look[t]
        p /= p.sum()
        fwd[t] = p
    b = np.ones((nr, BINS))
    out = np.zeros((T, BINS))
    out[-1] = fwd[-1].sum(0)
    for t in range(T - 2, -1, -1):
        q = A @ (b * look[t + 1])
        # backwards: rates change after the turn, so the turn is undone on what the new rates expect
        b = np.clip(np.fft.ifft(np.fft.fft(q, axis=1) * np.conj(turn[t + 1]), axis=1).real, 1e-300, None)
        b /= b.sum()
        g = fwd[t] * b
        out[t] = g.sum(0) / g.sum()
    return out @ np.exp(2j * np.pi * grid)


@dataclass
class StrideClock:
    """The decoder of each limb pair ("H", "F"): mean, scale, weights, offset; the stride law it was
    fitted with (mm at rest, mm per mm/s) and what it was fitted on."""
    pairs: dict
    stride: tuple = (65.3, 0.156)
    info: dict = field(default_factory=dict)

    def read(self, names, xyz, fps: float) -> dict:
        """{"H", "F"}: tracked phase per frame, complex (angle: the phase; size: how sure)."""
        P, v = _prepare(names, xyz, fps)
        x, _ = _features(P, v, np.arange(len(P), dtype=float), fps, self.stride)
        rate = v / (self.stride[0] + self.stride[1] * v) / fps
        out = {}
        for L, d in self.pairs.items():
            o = (x - d["mean"]) / d["scale"] @ d["weights"] + d["offset"]
            out[L] = track_phase(o[:, 0] + 1j * o[:, 1], rate, fps)
        return out

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({
            "kind": "mufasa stride clock", "version": 1, "markers": list(MARKERS), "half_strides": HALF_STRIDES,
            "samples": SAMPLES, "stride": list(self.stride), "info": self.info,
            "pairs": {L: {k: np.round(np.asarray(v, float), 7).tolist() for k, v in d.items()}
                      for L, d in self.pairs.items()}}))

    @classmethod
    def load(cls, path) -> StrideClock:
        d = json.loads(Path(path).read_text())
        if d.get("kind") != "mufasa stride clock":
            raise ValueError(f"{path}: not a stride clock")
        if tuple(d["markers"]) != MARKERS or d["samples"] != SAMPLES or d["half_strides"] != HALF_STRIDES:
            raise ValueError(f"{path}: a stride clock fitted with other markers or windows; fit it again")
        return cls({L: {k: np.asarray(v, float) for k, v in p.items()} for L, p in d["pairs"].items()},
                   tuple(d["stride"]), d.get("info", {}))


def fit_stride_clock(recordings, stride=(65.3, 0.156), ridge: float = RIDGE, info: dict | None = None) -> StrideClock:
    """``recordings``: (names, xyz (T, M, 3), fps, touch-downs [(paw, row)]) each, the rows (fractional)
    where a walking rat's paw came down."""
    X, Y = {"H": [], "F": []}, {"H": [], "F": []}
    other = {"L": "R", "R": "L"}
    n = {"H": 0, "F": 0}
    for names, xyz, fps, downs in recordings:
        if not len(downs):
            continue
        P, v = _prepare(names, xyz, fps)
        paws = [p for p, _ in downs]
        t = np.array([r for _, r in downs], float)
        pair = np.array([p[1] for p in paws])
        for L in n:
            n[L] += int((pair == L).sum())
        for mir in (False, True):
            ph0 = np.array([SIDE[other[p[0]] if mir else p[0]] for p in paws])
            for j in JITTER_S:
                x, per = _features(P, v, t + j * fps, fps, stride, mir)
                for L in X:
                    X[L].append(x[pair == L])
                    Y[L].append((ph0 + j / per)[pair == L])
    pairs = {}
    for L in X:
        if n[L] < 50:
            raise ValueError(f"{n[L]} walking touch-downs of the {'hind' if L == 'H' else 'fore'} paws: too few for a "
                             "stride clock (50 at least)")
        x, y = np.concatenate(X[L]), 2 * np.pi * np.concatenate(Y[L])
        mu, sd = x.mean(0), x.std(0) + 1e-6
        Z, G = (x - mu) / sd, np.c_[np.cos(y), np.sin(y)]
        off = G.mean(0)
        W = np.linalg.solve(Z.T @ Z + ridge * len(Z) * np.eye(Z.shape[1]), Z.T @ (G - off))
        pairs[L] = {"mean": mu, "scale": sd, "weights": W, "offset": off}
    return StrideClock(pairs, tuple(float(s) for s in stride), {"touch_downs": n, **(info or {})})


def unwrap_phase(z) -> np.ndarray:
    """Cycles, counting on and never back, from a tracked phase."""
    return np.maximum.accumulate(np.unwrap(np.angle(z)) / (2 * np.pi))


__all__ = ["MARKERS", "StrideClock", "fit_stride_clock", "track_phase", "unwrap_phase"]
