"""
mufasa.biomech.sweeps
=====================

Patch 122mr: the virtual rodent swept forwards and backwards through a recording with its momentum, to
find, estimate and correct labels.

A filter (an extended Kalman filter on the MuJoCo rodent, :mod:`.mjmodel`) carries the body's pose and
its velocity, every joint's and the root's, from frame to frame:

1. **Predict**: the pose a frame on, at the velocity it had (its momentum); the uncertainty grows with
   how fast the root, its turning and each joint can be pushed to change speed
   (:data:`ACC_ROOT`, :data:`ACC_TURN`, :data:`ACC_JOINT`).
2. **Test each label against the prediction**: its distance in the units of its own uncertainty and the
   prediction's (Mahalanobis, χ² with 3 degrees of freedom, :data:`GATE`). A label the momentum cannot
   reach is **rejected**: it is left out, and the body goes on with the other labels and its momentum.
   3-D labels from one camera are trusted across the line of sight and much less along it
   (:data:`SIGMA_PERP_MM`, :data:`SIGMA_RAY_MM`).
3. **Update** with the labels kept (iterated: re-linearised at each estimate, as the per-frame fit), every
   joint within its range, a weak pull to the stance for joints no label sees.

The filter runs **forwards** (each frame from the ones before) and, independently, **backwards** (from
the ones after). The two are fused (a two-filter smoother: the forward estimate at a frame with the
backward prediction from after it, each weighted by its certainty), so every frame is seen from both
sides: a gap is filled from the motion into it and out of it, and a label is judged against the past
and the future.

Per label and frame: rejected forwards, backwards; ``flag``: rejected both ways (the momentum both ways
says it is wrong), or beyond the gate from the fused body; a ``swap``: a left/right pair (hips, ears) that fits the prediction crossed much better than as
labelled in a sweep (which then updates with the pair crossed), and the fused body agrees; its distance from the fused
body (``model_mm``). The fused body's labels are the estimate:
where a label was rejected or missing, that is the correction.

The sweeps are best at *finding*; placing is the windowed fit's (:func:`sweep_pose3d`'s ``estimate``). On a
tracked rat at 30 fps (rat1, 900 frames, labels planted 30–80 mm off and hips swapped), the sweeps then the
windowed fit on the labels they kept found 93 % of the planted labels and placed the body nearer than the
windowed fit alone (which found 70 %); the fused sweeps alone placed the head and the tail worse, as a rat's
head and tail at 30 fps outrun any momentum stiff enough to tell a wild label from a flick. Held-out labels
agree. The momentum's settings (:data:`ACC_ROOT` …) are the stiff ones that find best.

If most labels are rejected for :data:`RESET_FRAMES` frames running (the animal moved in a way the
momentum could not follow, or the labels jumped), the filter starts again from the frame's own fit.
"""
from __future__ import annotations

import numpy as np

from mufasa.biomech.fit import PRIOR, PoseFitter
from mufasa.biomech.mjmodel import RodentMJ, mujoco

ACC_ROOT = 4.0          # m/s²: how fast the body's centre can change speed (σ)
ACC_TURN = 60.0         # rad/s²: its turning (σ)
ACC_JOINT = 20.0        # rad/s²: each joint (σ) …
ACC_JOINTS = {"vertebra_C": 20.0, "vertebra_cervical": 20.0, "vertebra_axis": 20.0, "vertebra_atlant": 20.0,
              "atlas": 20.0}
"""… but these (by the joint's name): the tail's and the neck's, which move faster."""
SIGMA_PERP_MM = 4.0     # a 3-D label across the camera's line of sight
SIGMA_RAY_MM = 20.0     # along it
SIGMA_MM = 6.0          # either way, without a camera
GATE = 16.27            # χ²(3) at 0.999: a label further off than this from the prediction is rejected
SKIN_SLIP = {"hip_": 2.0, "knee": 2.0, "ankle": 2.0, "paw": 1.5, "testes": 2.0}
"""Labels whose skin slides over the bone they stand for: their uncertainty × this (by name prefix). High-speed
X-ray of rats on a treadmill puts skin-marker knee and hip angles up to 39° and 31° off the bones around paw
contact (Bauman & Chang 2010, J Neurosci Methods 186:18), so a hip label off the skeleton by more than the
head's or the spine's is not yet wrong."""
RESET_FRAMES = 5        # this many frames running with most labels rejected: start again from the frame
PAIRS = (("hip_left", "hip_right"), ("head_left", "head_right"))
GATE_PAIR = 22.46       # χ²(6) at 0.999: a left/right pair as labelled further off than this …
SWAP_RATIO = 0.5        # … and crossed, within it and this much nearer: swapped (or, against the fused
SWAP_MIN_MM = 15.0      # body, crossed this much nearer, and as labelled this far off, summed)


class _Filter:
    """The body's pose and velocity, and their covariance (tangent space: nv + nv)."""

    def __init__(self, M: RodentMJ, names, fps: float, cam_center_m=None, *, acc_root=ACC_ROOT, acc_turn=ACC_TURN,
                 acc_joint=ACC_JOINT, acc_joints=None, sigma_perp=SIGMA_PERP_MM, sigma_ray=SIGMA_RAY_MM, sigma=SIGMA_MM, gate=GATE,
                 iters: int = 6):
        self.M, self.m = M, M.model
        self.fit = PoseFitter(M, names)
        self.names = self.fit.names
        self.nv = M.nv
        self.dt = 1.0 / fps
        self.cam = None if cam_center_m is None else np.asarray(cam_center_m, float)
        self.sp, self.sr, self.s = sigma_perp / 1000.0, sigma_ray / 1000.0, sigma / 1000.0
        self.gate = gate
        self.iters = iters
        self.slip = np.array([next((v for k, v in SKIN_SLIP.items() if n.startswith(k)), 1.0) for n in self.names])
        acc = np.full(self.nv, acc_joint, float)
        mj = mujoco()
        groups = ACC_JOINTS if acc_joints is None else acc_joints
        for j in range(self.m.njnt):
            nm = mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_JOINT, j) or ""
            hit = next((v for k, v in groups.items() if nm.startswith(k)), None)
            if hit is not None and self.m.jnt_type[j] in (2, 3):              # hinge / slide
                acc[self.m.jnt_dofadr[j]] = hit
        acc[:3], acc[3:6] = acc_root, acc_turn
        dt = self.dt
        n = self.nv
        self.Q = np.zeros((2 * n, 2 * n))
        i = np.arange(n)
        self.Q[i, i] = acc ** 2 * dt ** 4 / 4
        self.Q[i, n + i] = self.Q[n + i, i] = acc ** 2 * dt ** 3 / 2
        self.Q[n + i, n + i] = acc ** 2 * dt ** 2
        self.F = np.eye(2 * n)
        self.F[i, n + i] = dt
        self.q = self.v = self.P = None
        self.bad_run = 0
        self.swapped = None

    # -- the body at q --------------------------------------------------- #
    def sites(self, q):
        mj, d = mujoco(), self.fit.d
        d.qpos[:] = q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        return d.site_xpos[self.fit.sites].copy()

    def sites_cov(self, q, P):
        """The labels at ``q`` (L, 3) m and their covariances (L, 3, 3) from the pose's ``P`` (nv, nv)."""
        mj, d, fit = mujoco(), self.fit.d, self.fit
        d.qpos[:] = q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        X = d.site_xpos[fit.sites].copy()
        J = np.stack([fit._site_jac(s) for s in fit.sites])
        return X, np.einsum("lin,nm,ljm->lij", J, P, J)

    def _R(self, X, which, slip: bool = True):
        """Labels ``which``' 3 × 3 noise (m²): narrow across the line of sight, wide along it; wider for
        labels on skin that slides (:data:`SKIN_SLIP`)."""
        k2 = (self.slip[which] if slip else np.ones(len(which)))[:, None, None] ** 2
        if self.cam is None:
            return k2 * (self.s ** 2 * np.eye(3))[None]
        r = X - self.cam
        r = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
        return k2 * (self.sp ** 2 * np.eye(3)[None] + (self.sr ** 2 - self.sp ** 2) * np.einsum("li,lj->lij", r, r))

    def start(self, obs, P_scale: float = 1.0) -> bool:
        q0 = self.fit.start(obs)
        if q0 is None:
            return False
        q, _ = self.fit.solve(q0, obs, {}, 25)
        n = self.nv
        self.q, self.v = q, np.zeros(n)
        sd = np.r_[np.full(3, 0.005), np.full(3, 0.1), np.full(n - 6, 0.2),
                   np.full(3, 0.5), np.full(3, 10.0), np.full(n - 6, 10.0)] * P_scale
        self.P = np.diag(sd ** 2)
        self.bad_run = 0
        return True

    def predict(self):
        mj = mujoco()
        q = self.q.copy()
        mj.mj_integratePos(self.m, q, self.v, self.dt)
        self.q = q
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, obs):
        """Labels ``obs`` (L, 3) m, NaN unseen: test each against the prediction, update with the
        kept. Returns the rejected labels (L,) bool."""
        mj, M, fit, n = mujoco(), self.M, self.fit, self.nv
        seen = np.isfinite(obs).all(1)
        rej = np.zeros(len(obs), bool)
        self.swapped = np.zeros(len(obs), bool)
        if not seen.any():
            return rej
        d = fit.d
        d.qpos[:] = self.q
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        idx = np.flatnonzero(seen)
        h = d.site_xpos[fit.sites[idx]].copy()
        J = np.stack([fit._site_jac(fit.sites[k]) for k in idx])           # (k, 3, nv)
        R = self._R(obs[idx], idx)
        R0 = self._R(obs[idx], idx, slip=False)       # a swap is across the body; skin slides along it
        Pqq = self.P[:n, :n]
        swapped = np.zeros(len(obs), bool)
        self.swapped = swapped
        pos = {fit.names[k]: j for j, k in enumerate(idx)}
        obs = obs.copy()
        for a, b in PAIRS:                       # a left/right pair crossed? test both ways against the prediction
            if a in pos and b in pos:
                ja, jb = pos[a], pos[b]
                Jp = np.vstack([J[ja], J[jb]])
                S = Jp @ Pqq @ Jp.T
                S[:3, :3] += R0[ja]
                S[3:, 3:] += R0[jb]
                ya, yb = obs[idx[ja]], obs[idx[jb]]
                same = np.r_[ya - h[ja], yb - h[jb]]
                cross = np.r_[yb - h[ja], ya - h[jb]]
                d_same, d_cross = float(same @ np.linalg.solve(S, same)), float(cross @ np.linalg.solve(S, cross))
                if d_same > GATE_PAIR and d_cross < min(GATE_PAIR, SWAP_RATIO * d_same):
                    obs[idx[ja]], obs[idx[jb]] = yb, ya                         # corrected for this frame
                    swapped[idx[ja]] = swapped[idx[jb]] = True
        self.swapped = swapped
        # each label against the prediction
        for j in range(len(idx)):
            S = J[j] @ Pqq @ J[j].T + R[j]
            y = obs[idx[j]] - h[j]
            rej[idx[j]] = float(y @ np.linalg.solve(S, y)) > self.gate
        keep = [j for j in range(len(idx)) if not rej[idx[j]]]
        if len(keep) < max(3, len(idx) // 2):
            self.bad_run += 1
        else:
            self.bad_run = 0
        kept = idx[keep]
        Rk = R[keep]
        hq, hv = fit.hq, fit.hv
        q_p, v_p, P = self.q.copy(), self.v.copy(), self.P
        q_i, v_i = q_p.copy(), v_p.copy()
        dq = np.zeros(n)
        nobs = 3 * len(kept)
        Rb = np.zeros((nobs + len(hq), nobs + len(hq)))
        for j in range(len(kept)):
            Rb[3 * j:3 * j + 3, 3 * j:3 * j + 3] = Rk[j]
        Rb[nobs:, nobs:] = np.eye(len(hq))
        z = np.concatenate([obs[kept].ravel(), np.zeros(len(hq))])
        for _ in range(self.iters):                      # iterated: re-linearised at each estimate
            d.qpos[:] = q_i
            mj.mj_kinematics(self.m, d)
            mj.mj_comPos(self.m, d)
            hk = d.site_xpos[fit.sites[kept]].ravel() if len(kept) else np.zeros(0)
            Jk = [fit._site_jac(fit.sites[k]) for k in kept]
            H = np.zeros((nobs + len(hq), 2 * n))
            if len(kept):
                H[:nobs, :n] = np.vstack(Jk)
            H[nobs + np.arange(len(hq)), hv] = PRIOR / fit.span
            h = np.concatenate([hk, PRIOR * (q_i[hq] - M.q_stance) / fit.span])
            mj.mj_differentiatePos(self.m, dq, 1.0, q_p, q_i)                # q_i ⊖ q_p
            dx_i = np.r_[dq, v_i - v_p]
            S = H @ P @ H.T + Rb
            K = np.linalg.solve(S, H @ P).T
            dx = K @ (z - h + H @ dx_i)
            q_n = q_p.copy()
            mj.mj_integratePos(self.m, q_n, dx[:n], 1.0)
            q_n[hq] = np.clip(q_n[hq], M.lo, M.hi)
            step = np.max(np.abs(dx - dx_i))
            q_i, v_i = q_n, v_p + dx[n:]
            if step < 1e-6:
                break
        self.q, self.v = q_i, v_i
        IKH = np.eye(2 * n) - K @ H
        self.P = IKH @ P @ IKH.T + K @ Rb @ K.T
        return rej


def _pass(flt: _Filter, obs_m, order, progress=None, label=""):
    """One sweep in ``order``: per frame the labels predicted (before the frame's labels) and estimated
    (after), with their 3 × 3 covariances, the pose estimated, and the labels rejected and swapped."""
    T, L = obs_m.shape[:2]
    n = flt.nv
    q_est = np.full((T, flt.m.nq), np.nan)
    X_pred = np.full((T, L, 3), np.nan)
    X_est = np.full((T, L, 3), np.nan)
    C_pred = np.full((T, L, 3, 3), np.nan)
    C_est = np.full((T, L, 3, 3), np.nan)
    rej = np.zeros((T, L), bool)
    swp = np.zeros((T, L), bool)
    started = False
    for c, t in enumerate(order):
        ob = obs_m[t]
        if not started:
            if np.isfinite(ob).all(1).sum() >= 6 and flt.start(ob):
                started = True
                q_est[t] = flt.q
                X_est[t], C_est[t] = flt.sites_cov(flt.q, flt.P[:n, :n])
            continue
        flt.predict()
        X_pred[t], C_pred[t] = flt.sites_cov(flt.q, flt.P[:n, :n])
        r = flt.update(ob)
        sw = flt.swapped.copy()
        if flt.bad_run >= RESET_FRAMES and np.isfinite(ob).all(1).sum() >= 6:
            flt.start(ob, P_scale=3.0)                                      # lost: from the frame again
            r[:] = False
        rej[t], swp[t] = r, sw
        q_est[t] = flt.q
        X_est[t], C_est[t] = flt.sites_cov(flt.q, flt.P[:n, :n])
        if progress and c % 500 == 0:
            progress(f"{label} sweep: frame {c}/{T}")
    return q_est, X_pred, X_est, C_pred, C_est, rej, swp


def _fuse(Xa, Ca, Xb, Cb):
    """Labels ``Xa`` (forward, with the frame) and ``Xb`` (backward prediction, without it), each label
    weighted by its covariance; either alone where the other is missing. In label space: the body is
    redundant, so two poses that fit the same labels can average to one that fits neither."""
    out = np.where(np.isfinite(Xa), Xa, Xb)
    both = np.isfinite(Xa).all(2) & np.isfinite(Xb).all(2)
    if both.any():
        A, B = Ca[both], Cb[both]
        W = np.linalg.solve(np.swapaxes(A + B, 1, 2), np.swapaxes(A, 1, 2))            # (A (A + B)⁻¹)ᵀ
        out[both] = Xa[both] + np.einsum("kji,kj->ki", W, Xb[both] - Xa[both])
    return out


def sweep_kinematics(M: RodentMJ, names, xyz_mm, fps: float, *, cam_center_mm=None, progress=None,
                     refit_iters: int = 4, **kw) -> dict:
    """``xyz_mm`` (T, L, 3) labels (NaN unseen) in ``names`` order → {"qpos" (T, nq) the fused body,
    "labels_mm" (T, L, 3) its labels (fused forward and backward, label by label), "err_mm" (T, L) each seen label's distance from it,
    "rejected_fwd", "rejected_bwd", "flag" (rejected both ways, or beyond the gate from the fused body),
    "swap" (T, L) bool}."""
    say = progress or (lambda *_: None)
    xyz = np.asarray(xyz_mm, float)
    T = len(xyz)
    cam = None if cam_center_mm is None else np.asarray(cam_center_mm, float) / 1000.0
    f = _Filter(M, names, fps, cam, **kw)
    col = [list(names).index(k) for k in f.names]
    obs = xyz[:, col] / 1000.0
    Lk = len(col)
    say(f"forward sweep over {T} frames")
    qf, _, Xf, _, Cf, rf, sf = _pass(f, obs, range(T), progress, "forward")
    b = _Filter(M, names, fps, cam, **kw)
    say("backward sweep")
    qb, Xbp, _, Cbp, _, rb, sb = _pass(b, obs, range(T - 1, -1, -1), progress, "backward")
    lab = _fuse(Xf, Cf, Xbp, Cbp) * 1000.0
    say("the joints to the fused labels")
    q = np.full_like(qf, np.nan)
    for t in range(T):                                                   # the pose that has those labels
        q0 = qf[t] if np.isfinite(qf[t]).all() else qb[t]
        if np.isfinite(q0).all() and np.isfinite(lab[t]).all():
            q[t], _ = f.fit.solve(q0, lab[t] / 1000.0, {}, refit_iters)
            lab[t] = f.sites(q[t]) * 1000.0                                  # one body's labels
    err = np.linalg.norm(lab - xyz[:, col], axis=2)
    nm = list(f.names)
    swap = np.zeros((T, Lk), bool)
    for a, c in PAIRS:              # crossed in a sweep and nearer the fused body crossed, or much nearer
        if a in nm and c in nm:
            i, j = nm.index(a), nm.index(c)
            oi, oj, bi, bj = xyz[:, col[i]], xyz[:, col[j]], lab[:, i], lab[:, j]
            same = np.linalg.norm(oi - bi, axis=1) + np.linalg.norm(oj - bj, axis=1)
            cross = np.linalg.norm(oi - bj, axis=1) + np.linalg.norm(oj - bi, axis=1)
            ok = np.isfinite(same) & np.isfinite(cross)
            s = ok & (((sf[:, i] | sb[:, i]) & (cross < same)) | ((cross < SWAP_RATIO * same) & (same > SWAP_MIN_MM)))
            swap[s, i] = swap[s, j] = True
    off = np.zeros((T, Lk), bool)   # each label against the fused body, in its own uncertainty
    for t in range(T):
        seen = np.isfinite(obs[t]).all(1) & np.isfinite(lab[t]).all(1)
        if seen.any():
            w = np.flatnonzero(seen)
            y = obs[t, w] - lab[t, w] / 1000.0
            off[t, w] = np.einsum("li,li->l", y, np.linalg.solve(f._R(obs[t, w], w), y[..., None])[..., 0]) > f.gate
    # back in ``names`` order
    L = len(names)
    out = {"qpos": q, "labels_mm": np.full((T, L, 3), np.nan), "err_mm": np.full((T, L), np.nan),
           "rejected_fwd": np.zeros((T, L), bool), "rejected_bwd": np.zeros((T, L), bool),
           "flag": np.zeros((T, L), bool), "swap": np.zeros((T, L), bool), "names": nm}
    for k, c in enumerate(col):
        out["labels_mm"][:, c] = lab[:, k]
        out["err_mm"][:, c] = err[:, k]
        out["rejected_fwd"][:, c] = rf[:, k]
        out["rejected_bwd"][:, c] = rb[:, k]
        out["flag"][:, c] = (rf[:, k] & rb[:, k]) | off[:, k]
        out["swap"][:, c] = swap[:, k]
    return out


def uncross(xyz, names, swap):
    """``xyz`` (T, L, 3) with each left/right pair :data:`PAIRS` crossed back where ``swap`` (T, L) marks
    both."""
    out = np.array(xyz, float, copy=True)
    nm = list(names)
    for a, b in PAIRS:
        if a in nm and b in nm:
            i, j = nm.index(a), nm.index(b)
            t = np.flatnonzero(swap[:, i] & swap[:, j])
            out[t, i], out[t, j] = xyz[t, j], xyz[t, i]
    return out


def sweep_pose3d(path, out, *, fps: float | None = None, camera=None, calibrate_frames: int = 400, limits: str = "model",
                 animal=None, size: float | None = None, mass_g: float | None = None, estimate: str = "smooth",
                 progress=None, **kw) -> dict:
    """A 3-D pose file swept with the body's momentum. ``estimate``: ``smooth`` (default) — the sweeps
    *find* (labels rejected forwards or backwards are left out, left/right swaps crossed back) and the
    windowed fit (:func:`mufasa.biomech.smoother.smooth_kinematics`) *places* the body on the labels kept;
    ``sweeps`` — the fused sweeps place it too (about 3× faster; on real rats at 30 fps it follows the head
    and the tail less well than the windowed fit). The body's labels in place of the observed ones, with ``<label>_model_mm``, ``<label>_flag`` (rejected forwards and backwards),
    ``<label>_rejected_fwd``, ``<label>_rejected_bwd`` and ``<label>_swap``. The size as
    :func:`mufasa.biomech.smoother.smooth_pose3d`'s; ``camera`` (a :class:`mufasa.pose3d.camera.Camera`, or
    the file's own) shapes each label's uncertainty along its line of sight. Returns a summary."""
    from mufasa.biomech import fit as F
    from mufasa.biomech.mjmodel import build
    from mufasa.pose3d.gait import BodyPhysics, animal_size
    from mufasa.pose3d.io import marker_names, read_pose3d, write_pose3d
    df, meta = read_pose3d(path)
    names = marker_names(df)
    xyz = np.stack([df[[f"{k}_x", f"{k}_y", f"{k}_z"]].to_numpy(float) for k in names], 1)
    fps = float(fps or meta.get("fps") or 30.0)
    if animal is not None:
        from mufasa.biomech.animal import build_for
        M = build_for(animal)
        size = M.size
        calibrate_frames = 0
    else:
        phys = BodyPhysics.virtual_rodent()
        if size:
            size = float(size)
        elif mass_g:
            size = (float(mass_g) / 1000.0 / phys.mass_kg) ** (1.0 / 3.0)
        else:
            size = animal_size(phys, names, xyz)
        M = build(size, limits=limits)
    use = [k for k in names if k in M.labels]
    if len(use) < 6:
        raise ValueError(f"under 6 labels the virtual rodent has ({use})")
    iu = [names.index(k) for k in use]
    good = np.flatnonzero(np.isfinite(xyz[:, iu]).all((1, 2)))
    say = progress or (lambda *_: None)
    if len(good) >= 20 and calibrate_frames:
        pick = np.random.default_rng(0).choice(good, min(calibrate_frames, len(good)), replace=False)
        say(f"calibrating the labels on {len(pick)} frames")
        F.calibrate(M, use, xyz[pick][:, iu])
    center = None
    if camera is None and isinstance(meta.get("camera"), dict):
        from mufasa.pose3d.camera import Camera
        camera = Camera.from_dict(meta["camera"])
    if camera is not None:
        center = np.asarray(camera.center, float)
    res = sweep_kinematics(M, use, xyz[:, iu], fps, cam_center_mm=center, progress=progress, **kw)
    removed = res["rejected_fwd"] | res["rejected_bwd"]
    if estimate == "smooth":                  # the sweeps find, the smoother places
        from mufasa.biomech.smoother import smooth_kinematics
        clean = uncross(xyz[:, iu], use, res["swap"])
        clean[removed] = np.nan
        say("the body fitted to the labels the sweeps kept")
        sm = smooth_kinematics(M, use, clean, fps, progress=progress)
        res["labels_mm"] = sm["labels_mm"]
        res["err_mm"] = np.linalg.norm(sm["labels_mm"] - xyz[:, iu], axis=2)
        res["flag"] = res["flag"] | removed | sm["flag"]
        res["qpos"] = sm["qpos"]
    elif estimate != "sweeps":
        raise ValueError(f"estimate {estimate!r}: smooth or sweeps")
    import pandas as pd
    new = df.copy()
    add = {}
    for j, k in enumerate(use):
        for c, ax in enumerate("xyz"):
            new[f"{k}_{ax}"] = res["labels_mm"][:, j, c]
        add[f"{k}_model_mm"] = res["err_mm"][:, j]
        add[f"{k}_flag"] = res["flag"][:, j]
        add[f"{k}_rejected_fwd"] = res["rejected_fwd"][:, j]
        add[f"{k}_rejected_bwd"] = res["rejected_bwd"][:, j]
        add[f"{k}_swap"] = res["swap"][:, j]
    new = pd.concat([new.drop(columns=[c for c in add if c in new]), pd.DataFrame(add, index=new.index)], axis=1)
    meta = dict(meta)
    meta["method"] = (meta.get("method", "") + "; swept with the body's momentum forwards and backwards "
                      "(virtual rodent; labels the momentum cannot reach rejected, left/right swaps uncrossed)"
                      + ("; then fitted (windowed) to the labels kept" if estimate == "smooth" else "")).lstrip("; ")
    write_pose3d(new, out, meta)
    seen = np.isfinite(xyz[:, iu]).all(2)
    fused = np.isfinite(res["labels_mm"]).all(2)
    return {"labels": use, "size": round(float(size), 3), "estimate": estimate, "frames": int(np.isfinite(res["qpos"]).all(1).sum()),
            "model_mm_median": round(float(np.nanmedian(res["err_mm"])), 1),
            "flagged": round(float(res["flag"][seen].mean()), 4) if seen.any() else 0.0,
            "rejected_fwd": round(float(res["rejected_fwd"][seen].mean()), 4) if seen.any() else 0.0,
            "rejected_bwd": round(float(res["rejected_bwd"][seen].mean()), 4) if seen.any() else 0.0,
            "swaps": int(res["swap"].any(1).sum()),
            "filled": int((~seen & fused).sum())}


__all__ = ["ACC_JOINT", "ACC_JOINTS", "ACC_ROOT", "ACC_TURN", "GATE", "SKIN_SLIP", "sweep_kinematics", "sweep_pose3d",
           "uncross"]
