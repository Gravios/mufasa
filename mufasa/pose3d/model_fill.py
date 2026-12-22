"""
mufasa.pose3d.model_fill
========================

Patch 122mz: where the tracking is unsure of a label, the body model says where it is.

The 3-D pose used to carry an unsure label along the straight line between its confident frames, and the
drawn rat was pulled towards it as much as towards a sure one. Now each label has a **trust** from its
probability (:data:`TRUST`: none at 0.3 and below, full from 0.8), and

1. the body (the virtual rodent, :class:`mufasa.pose3d.scene_models.PosedRig`, sized and labelled from this
   recording) is fitted to the labels, each counting by its trust;
2. what no trusted label shows (the head's turn with the head's labels lost, say) is held to the posture
   before and after, not to the model's rest pose: a second fit, its posture pulled to the one
   interpolated between the well-seen frames;
3. an unsure label goes to its place on that body, plus its own distance from it beside the gap (the body
   fitted there to the same labels as in the gap, the distance turned with its bone), so nothing jumps
   where the trust changes.

Where the body is far off the labels it does have, or the label's distance beside the gap is not its usual
one (:data:`FAR_MM`), the model is not believed and the label stays where the pose had it.

A label of trust ``w`` ends at ``w · tracked + (1 − w) · model``. Sure labels do not move. Frames with too
few trusted labels to place the body take the body between their neighbours for gaps up to
:data:`MAX_GAP_S`; longer ones stay as they were (the rat is not in view). ``<label>_from_model`` says how
much of each label is the model's (0–1); ``<label>_likelihood`` stays the tracking's.
"""
from __future__ import annotations

import numpy as np

TRUST = (0.3, 0.8)            # a label's probability: from where it counts, to where it counts fully
MIN_TRUSTED = 4               # labels with trust ≥ 0.5 that place the body
MAX_GAP_S = 0.5               # the body itself carried over at most this long
OFFSET_S = 2.0                # a label's own distance from the body, as before and after a gap within this; then its median
PAD = 5                       # frames either side fitted too
FAR_MM = (25.0, 45.0)         # the body off the labels it has, or a label off its usual place on it: from where the
#                               model counts less, to where it does not count (the body is wrong there)
HOLD = 6.0                    # the pull to the posture before and after, against the fit's usual 0.3


def label_trust(p) -> np.ndarray:
    """0–1 per label from its probability; NaN: none."""
    w = np.clip((np.nan_to_num(np.asarray(p, float)) - TRUST[0]) / (TRUST[1] - TRUST[0]), 0, 1)
    return w * w * (3 - 2 * w)


def pose_trust(pose) -> np.ndarray | None:
    """(T, M) the trust of a loaded pose's labels: those the model already placed count (they are its own)."""
    if pose.likelihood is None:
        return None
    w = label_trust(pose.likelihood)
    fm = getattr(pose, "from_model", None)
    return w if fm is None else np.maximum(w, fm)


class _Pose:
    def __init__(self, names, xyz, p):
        self.names, self.xyz, self.likelihood = list(names), xyz, p

    def row(self, frame):
        return int(frame) if 0 <= frame < len(self.xyz) else None


def _between(x, good, t):
    """Each column of ``x`` interpolated over the rows ``good`` at ``t``; column 0 is an angle."""
    y = x[good].copy()
    y[:, 0] = np.unwrap(y[:, 0])
    return np.stack([np.interp(t, good, y[:, k]) for k in range(y.shape[1])], 1)


def _steady(P, rows, win: int = 5):
    """The fits of ``rows``, their posture the running median over each run of consecutive frames."""
    from scipy.ndimage import median_filter
    P = P.copy()
    for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        P[run, 4:] = median_filter(P[run, 4:], size=(min(win, len(run)), 1), mode="nearest")
    return P


def _bone_frames(rig, x):
    """(M, 3, 3) world rotation of the bone each marker sits on (a skin marker's: the bone that moves it most)."""
    _, G, _ = rig._markers_world(x)
    c, s = np.cos(x[0]), np.sin(x[0])
    H = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    out = []
    for n in rig.names:
        kind, at = rig.mk.spec[n][0], rig.mk.spec[n][1]
        b = int(at) if kind == "bone" else int(rig.rig.W[list(at)].sum(0).argmax())
        out.append(H @ G[b][:3, :3])
    return np.array(out)


def _believed(mm):
    """1 where the body is as near as :data:`FAR_MM` says, 0 where it is wrong."""
    return np.clip((FAR_MM[1] - np.asarray(mm, float)) / (FAR_MM[1] - FAR_MM[0]), 0, 1)


def _runs(mask):
    """(start, stop) of each run of True."""
    d = np.diff(np.r_[0, np.asarray(mask).astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def fill_from_model(df, names, *, fps: float = 30.0, device: str = "auto", progress=None):
    """``df`` (a 3-D pose table) → (a copy with the unsure labels on the body, report)."""
    from mufasa.pose3d.scene_models import PosedRig, builtin_rig_path
    names = [n for n in names if f"{n}_likelihood" in df]
    out = df.copy()
    if not names:
        return out, {"note": "no probabilities in the file"}
    X = np.stack([df[[f"{n}_x", f"{n}_y", f"{n}_z"]].to_numpy(float) for n in names], 1)
    p = np.stack([df[f"{n}_likelihood"].to_numpy(float) for n in names], 1)
    try:
        rig = PosedRig(builtin_rig_path(), _Pose(names, X, p))
    except ValueError as e:
        return out, {"note": str(e)}
    col = rig._col
    W = label_trust(p[:, col])
    W[~np.isfinite(X[:, col]).all(2)] = 0.0
    T = len(X)
    unsure = (W < 1).any(1)
    rep = {"trust": list(TRUST), "frames_with_unsure_labels": int(unsure.sum())}
    if not unsure.any() or (W >= 0.5).sum(1).max() < MIN_TRUSTED:
        return out, rep
    placed = (W >= 0.5).sum(1) >= MIN_TRUSTED
    need = np.convolve(unsure, np.ones(2 * PAD + 1), "same") > 0
    todo = np.flatnonzero(need & placed)
    say = progress or (lambda *_: None)
    say(f"the body on {len(todo)} frames with unsure labels")
    rig.fit_frames(todo, device=device)
    fit = {int(f): rig._cache.get(int(f)) for f in todo}
    todo = np.array([f for f in todo if fit[int(f)] is not None], int)
    if not len(todo):
        return out, rep
    n = len(fit[int(todo[0])][0])
    P = np.full((T, n), np.nan)
    P[todo] = [fit[int(f)][0] for f in todo]
    # the posture before and after, where labels are lost
    full = np.flatnonzero(np.isfinite(P[:, 0]) & (W >= 0.5).all(1))
    lost = np.flatnonzero(np.isfinite(P[:, 0]) & (W < 0.5).any(1))
    if len(full) and len(lost):
        c = _between(_steady(P, full), full, lost)
        say(f"{len(lost)} frames held to the posture before and after")
        near = np.abs(lost[:, None] - full[np.clip(np.searchsorted(full, lost)[:, None] + [-1, 0], 0, len(full) - 1)]).min(1)
        start = np.where((near <= OFFSET_S * fps)[:, None], c, P[lost])     # from the body before and after: no flips
        P[lost] = rig.refit_held(lost, start, c[:, 4:], HOLD, device=device)
    # the body itself carried over short gaps
    have = np.flatnonzero(np.isfinite(P[:, 0]))
    gone = np.flatnonzero(~placed)
    if len(gone) and len(have) > 1:
        j = np.searchsorted(have, gone)
        inside = (j > 0) & (j < len(have))
        span = np.where(inside, have[np.clip(j, 0, len(have) - 1)] - have[np.clip(j - 1, 0, len(have) - 1)], T)
        short = gone[span <= MAX_GAP_S * fps + 1]
        if len(short):
            P[short] = _between(P, have, short)
        rep["frames_carried"], rep["frames_left"] = len(short), int(len(gone) - len(short))
    fitted = np.isfinite(P[:, 0])
    M, B = np.full((T, len(col), 3), np.nan), np.full((T, len(col), 3, 3), np.nan)
    for i in np.flatnonzero(fitted):
        M[i], B[i] = rig._markers_world(P[i])[0], _bone_frames(rig, P[i])
    d2 = np.nan_to_num(((M - X[:, col]) ** 2).sum(2))
    rms = np.sqrt((d2 * W).sum(1) / np.maximum(W.sum(1), 1e-9))
    rms[W.sum(1) < 0.5] = 0.0                                      # carried over: judged by its ends
    good = _believed(np.where(fitted, rms, np.inf))
    # each label's distance from the body beside its gaps, the body fitted there to the labels the gap has:
    # so the label leaves and meets its sure track without a jump
    ends, gaps = {}, []
    for k in range(len(col)):
        for a, b in _runs(W[:, k] < 1):
            side = [(e, g) for e, g in ((a - 1, a), (b, b - 1)) if 0 <= e < T and W[e, k] >= 1 and fitted[e] and fitted[g]]
            gaps.append((k, a, b, side))
            for q in side:
                ends.setdefault(q, len(ends))
    if ends:
        e, g = np.array(list(ends)).T
        w = np.minimum(W[g], W[e])
        say(f"{len(e)} frames beside gaps")
        E = rig.refit_held(e, P[g], P[g][:, 4:], HOLD, device=device, trust=w)
        bare = (w >= 0.5).sum(1) < MIN_TRUSTED                     # a gap of the whole body: its own fit beside it
        E[bare] = P[e[bare]]
        ME = [(rig._markers_world(x)[0], _bone_frames(rig, x)) for x in E]
    usual = [np.zeros(3)] * len(col)
    for k, c in enumerate(col):
        i = np.flatnonzero((W[:, k] >= 1) & fitted)
        if len(i):
            usual[k] = np.median(np.einsum("nji,nj->ni", B[i, k], X[i, c] - M[i, k]), axis=0)
    new, fm = X.copy(), np.zeros((T, len(col)))
    tau = OFFSET_S * fps
    for k, a, b, side in gaps:
        t = np.arange(a, b)
        t = t[fitted[t]]
        if not len(t):
            continue
        at = np.array([e for e, _ in side], float)
        if len(at):
            val = np.array([ME[ends[q]][1][k].T @ (X[q[0], col[k]] - ME[ends[q]][0][k]) for q in side])
            near = np.abs(t[:, None] - at).min(1)
            h = np.clip(2 - near / tau, 0, 1)[:, None]
            far = np.linalg.norm(val - usual[k], axis=1)
            g = good[t] * _believed(np.interp(t, at, far))
            off = h * np.stack([np.interp(t, at, val[:, i]) for i in range(3)], 1) + (1 - h) * usual[k]
        else:
            g = good[t]
            off = np.repeat(usual[k][None], len(t), 0)
        model = M[t, k] + np.einsum("nij,nj->ni", B[t, k], off)
        g = np.where(np.isfinite(X[t, col[k]]).all(1), g, 1.0)
        w = 1 - (1 - W[t, k][:, None]) * g[:, None]
        new[t, col[k]] = w * np.nan_to_num(X[t, col[k]]) + (1 - w) * model
        new[t, col[k], 2] = np.maximum(new[t, col[k], 2], 0)
        fm[t, k] = 1 - w[:, 0]
    moved = {}
    for k, c in enumerate(col):
        nm, big = names[c], fm[:, k] > 0.5
        out[f"{nm}_x"], out[f"{nm}_y"], out[f"{nm}_z"] = new[:, c].T
        out[f"{nm}_from_model"] = fm[:, k]
        moved[nm] = {"frames": int(big.sum()), "moved_mm_median":
                     round(float(np.nanmedian(np.linalg.norm(new[big, c] - X[big, c], axis=1))), 1) if big.any() else 0.0}
    rep["labels"] = moved
    return out, rep


__all__ = ["TRUST", "fill_from_model", "label_trust", "pose_trust"]
