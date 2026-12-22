#!/usr/bin/env python3
"""Calibrate Mufasa's gait model (``mufasa.pose3d.gait``) on TactileArena's footfalls (122mn).

The gait model places a rat's paws from its 3-D body markers alone: each paw lands beside its
girdle pair, half a base of support out, and stance, swing and stride follow the body's speed
(laws fitted to CatWalk rats). The runway's plates say where and when each paw really was down.
This script measures the model's rules on the plates, fits them, and scores the model before and
after on sessions it did not learn from.

Stages (each skips what is already done, unless ``--overwrite``)
----------------------------------------------------------------
1. **cameras** — a straight-down camera per session (:func:`mufasa.pose3d.camera.calibrate_from_box_marks`):
   the plates' corners in the tracking's pixels (from the session's ``tactile_paws.py`` floor
   mapping, TactileArena's homography) at 512 × 128 mm, the scale from their length; the point
   below the camera from the box's vertical edges (``--box CAM=labels.parquet``: a FreeDLC
   ``labels.parquet`` of the empty box with ``floor_1…4`` and ``top_1…4``, in the full video's
   pixels), else the image's centre; the camera's height from ``--camera-height``, or from the box
   and ``--wall-height`` (the tops spread from the floor corners by height: ``Z = W · s / (s − 1)``).
2. **pose3d** — ``mufasa-pose3d infer`` on each session's tracking (``--jobs`` at once).
3. **gait** — the model with its default (CatWalk) bounds, the rat's size and mass from its weight
   that day (``--mass``, TactileArena's ``mass.csv``).
4. **measure** — each confident plate footfall (paw labelled, confidence > ``--min-confidence``,
   not a fragment), at mid-stance: on the floor (the camera), against the model's girdles and
   heading there (ahead of / beside the girdle pair's midpoint), the limb's speed; stance, swing
   and stride of consecutive footfalls; touch-downs within the stride.
5. **fit** — on the training sessions (``--test`` of each rat's sessions are held out, ``--seed``):
   stance and swing laws (``a · speed^b``) per limb, the stride law, the shortest stance and the
   swing range, the speeds the laws hold over, base of support and how far ahead of the girdles the
   paws land, fore and hind, and the interlimb phases. Written as ``tactile_gait_bounds.json``
   (``mufasa-pose3d gait --bounds-file``, :func:`mufasa.pose3d.gait.load_bounds`).
   And how far ahead of the model's centre of mass the plates have the weight, at rest and walking (122mx).
   And the **stride clock** (122mv, :mod:`mufasa.pose3d.stride_clock`): the walking touch-downs teach it to
   read each limb pair's place in the stride from the body's sway. Written as ``stride_clock.json``
   (``mufasa-pose3d gait --stride-clock``).
6. **refit** — the model again, with the fitted bounds, and with the fitted bounds and the stride clock
   ("sway").
7. **score** — each footfall against the model's stances, default, fitted and sway: whether the model
   has that paw down at mid-stance, how far its stance is (mm), whether the nearest planted paw
   is the right one, the onset's error.
8. **report** — ``report.md``, the tables and the figures.

Outputs (``--out``)
-------------------
``sessions.csv`` (each session: split, camera, mass, status per stage), ``cameras/``,
``pose3d/``, ``gait/`` (``<stem>.default_gait.parquet``, ``<stem>.fitted_gait.parquet`` and their
steps), ``footfalls_measured.parquet``, ``tactile_gait_bounds.json``, ``stride_clock.json``, ``scores_footfalls.parquet``,
``scores_sessions.csv``, ``qc/<stem>.png`` (the floor and the timeline: plates against the model),
``fit_laws.png``, ``fit_offsets.png``, ``scores.png``, ``report.md``.

Usage
-----
::

    python scripts/tactile_gait_calibration.py /data/source/video/thakorN \\
        --selection tactile_sessions_selected.csv --mass /data/tactilearena/annotations/mass.csv \\
        --box 1=/data/source/video/thakorN/tactile-box-cam1/box/sources/annotations/empty-cam1/labels.parquet \\
        --wall-height 200 --out /data/proc/tactile-gait --jobs 4

The positional folders hold the sessions' ``.paws.parquet`` (from ``tactile_paws.py``); each one
names its tracking and plates (``--tracking-root`` / ``--tactile-root`` find them if they moved).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import tactile_paws as TP  # noqa: E402

PAWS = ("LF", "RF", "LH", "RH")
PARTNER = {"LF": "RF", "RF": "LF", "LH": "RH", "RH": "LH"}
COLORS = {"LF": "#1f77b4", "RF": "#ff7f0e", "LH": "#2ca02c", "RH": "#d62728"}
PLATE_MM = (TP.COLS * TP.PITCH_MM, TP.ROWS * TP.PITCH_MM)
STAGES = ("cameras", "pose3d", "gait", "measure", "fit", "refit", "score", "report")


# ---------------------------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------------------------
def find_sessions(roots, selection=None, tracking_root=None, tactile_root=None) -> pd.DataFrame:
    """Each ``.paws.parquet`` under ``roots``, with its tracking and plates (from its metadata, or
    found again under the roots given), kept if ``selection`` (a CSV with ``session`` and ``good``)
    says so."""
    files = []
    for r in roots:
        p = Path(r)
        files += sorted(p.rglob("*.paws.parquet")) if p.is_dir() else [p]
    keep = None
    if selection is not None:
        sel = pd.read_csv(selection)
        keep = set(sel.session[sel.good.astype(str).str.lower().isin(("true", "1"))]) if "good" in sel \
            else set(sel.session)
    rows = []
    for f in files:
        _, info = TP.read_paws(f)
        stem, cam = info["session"], int(info["camera"])
        if keep is not None and stem not in keep:
            continue
        trk, tac = Path(info["tracking"]), Path(info["tactile"])
        if not trk.is_file() and tracking_root:
            hits = sorted(h for h in Path(tracking_root).rglob(f"{stem}.cam{cam}*.fdlc.parquet") if ".paws." not in h.name and ".testes." not in h.name
                          and ".runway." not in h.name)
            trk = next((h for h in hits if "-triplet" in h.name), hits[0] if hits else trk)
        if not tac.is_file() and tactile_root:
            tac = TP.find_partner(tactile_root, stem, ".*tactile-grid.parquet") or tac
        rows.append({"session": stem, "camera": cam, "paws": str(f), "tracking": str(trk), "tactile": str(tac)})
    return pd.DataFrame(rows, columns=["session", "camera", "paws", "tracking", "tactile"])


def split_sessions(df: pd.DataFrame, test: float, seed: int) -> pd.Series:
    """``test`` of each rat's sessions held out (at least one when it has three or more)."""
    rng = np.random.default_rng(seed)
    out = pd.Series("train", index=df.index)
    rat = df.session.str.split("-").str[-3]
    for _, idx in df.groupby(rat).groups.items():
        idx = list(idx)
        n = int(round(test * len(idx)))
        if len(idx) >= 3:
            n = max(n, 1)
        for i in rng.permutation(idx)[:n]:
            out[i] = "test"
    return out


def rat_mass(mass_csv, stem: str) -> float:
    if not mass_csv:
        return float("nan")
    parts = stem.split("-")
    return TP.body_weight(mass_csv, parts[-3], parts[-2])


# ---------------------------------------------------------------------------------------------
# 1. cameras
# ---------------------------------------------------------------------------------------------
def box_geometry(labels, scale: float) -> dict:
    """A box's ``floor_1…4`` / ``top_1…4`` (FreeDLC labels, full-video pixels) × ``scale`` (to the
    tracking's pixels): the floor and top corners, the vertical edges, the point they spread from
    (below the camera) and the spread ``s`` (top distance / floor distance from it)."""
    from scipy.optimize import least_squares
    d = pd.read_parquet(labels) if str(labels).endswith(".parquet") else pd.read_csv(labels)
    d = d.groupby("bodypart")[["x", "y"]].mean()
    F = np.array([d.loc[f"floor_{i}"] for i in range(1, 5)], float) * scale
    T = np.array([d.loc[f"top_{i}"] for i in range(1, 5)], float) * scale

    def res(p):
        return ((T - p[:2]) - p[2] * (F - p[:2])).ravel()
    sol = least_squares(res, np.r_[F.mean(0), 1.3])
    return {"floor": F, "top": T, "edges": [[F[i].tolist(), T[i].tolist()] for i in range(4)],
            "nadir": sol.x[:2], "spread": float(sol.x[2]), "fit_px": float(np.sqrt(np.mean(sol.fun ** 2)))}


def camera_height_from_box(spread: float, wall_mm: float) -> float:
    """The camera's height from how far a box's tops spread from its floor corners (``spread`` =
    top distance / floor distance from the point below the camera) and the walls' height."""
    if not spread > 1.0:
        raise ValueError(f"the box's tops do not spread from its floor ({spread:.3f}): check the top corners")
    return wall_mm * spread / (spread - 1.0)


def plate_corners_px(paws_file) -> np.ndarray:
    """The plates' corners in the tracking's pixels, from the session's floor mapping."""
    _, info = TP.read_paws(paws_file)
    H = np.asarray(info["floor"]["H"], float)
    c = np.array([[0, 0], [TP.COLS, 0], [TP.COLS, TP.ROWS], [0, TP.ROWS]], float) - 0.5
    return TP.apply_h(H, c)


def make_camera(paws_file, height_mm: float, image_size, box: dict | None, out_dir: Path, stem: str):
    from mufasa.pose3d.camera import calibrate_from_box_marks
    corners = plate_corners_px(paws_file)
    marks = {"image_size": list(image_size), "floor_corners": corners.tolist(),
             "vertical_edges": box["edges"] if box else []}
    cam, rep = calibrate_from_box_marks(corners, floor_length_mm=PLATE_MM[0], floor_width_mm=PLATE_MM[1],
                                        camera_height_mm=height_mm, vertical_edges_px=box["edges"] if box else None,
                                        image_size=tuple(image_size), trust="length")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.marks.json").write_text(json.dumps(marks, indent=1))
    path = cam.save(out_dir / f"{stem}.camera.toml")
    return path, rep


# ---------------------------------------------------------------------------------------------
# 2–3. 3-D and the gait model
# ---------------------------------------------------------------------------------------------
def run_pose3d(tracking, camera, out, device="auto", fps=30.0) -> tuple[int, str]:
    env = {**os.environ, "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    cmd = [sys.executable, "-m", "mufasa.tools.pose3d_cli", "infer", "--pose", str(tracking), "--camera", str(camera),
           "--out", str(out), "--fps", f"{fps:g}", "--device", device, "--workers", "1"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-4000:]


def run_gait(pose3d, out, mass_g: float, bounds: dict, fps: float = 30.0, clock=None) -> dict:
    from mufasa.pose3d.gait import gait_from_pose3d, write_gait
    res = gait_from_pose3d(pose3d, fps=fps, mass_g=mass_g if np.isfinite(mass_g) else None, bounds=bounds,
                           clock=clock)
    write_gait(res, out, {"pose3d": str(pose3d)})
    return res.summary


def plate_pressure(tactile, floor_H, camera, cam_t: np.ndarray, half_s: float = 0.05) -> pd.DataFrame:
    """The plates' centre of pressure per video frame (``cx``, ``cy``: mm on the floor in the camera's world;
    ``col``, ``row``: taxels), over ± ``half_s``, each taxel weighted by its reading above the threshold;
    ``gap``: how much of that time a board sent nothing (122mx)."""
    df, meta = TP.load_tactile(tactile)
    rw = TP.Runway(df, meta)
    v = rw.val - float(meta.get("threshold", 700))
    add = lambda q: np.r_[0.0, np.cumsum(q)]  # noqa: E731
    W, X, Y = add(v), add(v * (rw.flat % TP.COLS)), add(v * (rw.flat // TP.COLS))
    a = np.clip(((cam_t - half_s) / rw.dt).astype(int), 0, rw.n_bins - 1)
    z = np.clip(((cam_t + half_s) / rw.dt).astype(int) + 1, a + 1, rw.n_bins)
    i, j = rw.starts[a], rw.starts[z]
    w = W[j] - W[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.c_[(X[j] - X[i]) / w, (Y[j] - Y[i]) / w]
    xy = camera.point_at_height(TP.apply_h(np.asarray(floor_H, float), np.nan_to_num(q)), np.zeros(len(w)))[:, :2]
    xy[~(w > 0)] = np.nan
    g = add(rw.gap.mean(1))
    return pd.DataFrame({"cx": xy[:, 0], "cy": xy[:, 1], "col": q[:, 0], "row": q[:, 1], "gap": (g[z] - g[a]) / (z - a)})


def load_offsets(gait_frames: pd.DataFrame, plates: pd.DataFrame) -> pd.DataFrame:
    """Per usable frame (the whole rat on the plates, both hind paws' boards sending): how far the plates have
    the weight ahead of the model's (``ahead_mm`` along hips → shoulders, ``share`` of that distance), and
    ``what`` the rat does: "walk" (> 100 mm/s), "rest" (< 15 mm/s, shoulders low), "up" (rearing), "slow".
    At rest the plates miss a lightly set fore paw; its load is small (122mx)."""
    from mufasa.pose3d.gait import BOUNDS, rearing
    if "rearing" not in gait_frames:                         # a gait file from before 122mx
        z = (gait_frames.LF_girdle_z + gait_frames.RF_girdle_z) / 2
        gait_frames = gait_frames.assign(shoulder_height_mm=z, rearing=rearing(
            z, 30.0, BOUNDS["rear_height_mm"], BOUNDS["rear_down_mm"], BOUNDS["rear_min_s"]))
    n = min(len(gait_frames), len(plates))
    g, c = gait_frames.iloc[:n], plates.iloc[:n].reset_index(drop=True)
    m = lambda L: np.c_[(g[f"L{L}_girdle_x"] + g[f"R{L}_girdle_x"]) / 2, (g[f"L{L}_girdle_y"] + g[f"R{L}_girdle_y"]) / 2]  # noqa: E731
    d = m("F") - m("H")
    ln = np.linalg.norm(d, axis=1)
    e = c[["cx", "cy"]].to_numpy() - g[["zmp_x", "zmp_y"]].to_numpy(float)
    ahead = (e * d).sum(1) / np.maximum(ln, 1e-6)
    v, z = g.speed_mm_s.to_numpy(float), g.shoulder_height_mm.to_numpy(float)
    what = np.select([g.rearing.to_numpy(bool), v > 100, (v < 15) & (z < 65)], ["up", "walk", "rest"], "slow")
    ok = (c.col.between(20, TP.COLS - 21) & c.row.between(6, TP.ROWS - 7) & (c.gap < 0.05)).to_numpy() \
        & (np.linalg.norm(e, axis=1) < 130) & (ln > 40)
    return pd.DataFrame({"frame": g.frame.to_numpy(), "ahead_mm": ahead, "share": ahead / np.maximum(ln, 1e-6),
                         "what": what})[ok]


def _load_job(kw):
    try:
        from mufasa.pose3d.camera import Camera
        from mufasa.pose3d.gait import read_gait
        info = TP.read_paws(kw["paws"])[1]
        p = plate_pressure(kw["tactile"], info["floor"]["H"], Camera.load(kw["camera_file"]),
                           _cam_t(kw["tactile"], kw["camera"]))
        out = []
        for which, f in kw["gaits"].items():
            o = load_offsets(read_gait(f)[0], p)
            out.append(o.assign(session=kw["session"], bounds=which, split=kw["split"]))
        return pd.concat(out, ignore_index=True)
    except Exception as e:  # noqa: BLE001 - one session's failure is reported, the rest go on
        return f"{kw['session']}: {type(e).__name__}: {e}"


def fit_load(o: pd.DataFrame, min_frames: int = 20) -> tuple[dict, dict]:
    """The load's shift ahead of the centre of mass, at rest and walking: the median over the sessions'
    medians (122mx)."""
    b, info = {}, {}
    for what, key in (("rest", "load_ahead_still"), ("walk", "load_ahead_walk")):
        q = o[o.what == what].groupby("session").share.agg(["size", "median"])
        q = q[q["size"] >= min_frames]
        if len(q):
            b[key] = round(float(np.clip(q["median"].median(), 0, 0.6)), 3)
            info[key] = {"sessions": len(q), "frames": int(q["size"].sum()),
                         "iqr": [round(float(x), 3) for x in np.percentile(q["median"], [25, 75])]}
    return b, info


def fit_clock(m: pd.DataFrame, pose3d, stride, fps: float = 30.0, walk_mm_s: float = 100.0):
    """The stride clock (122mv) from the walking touch-downs of the measured footfalls ``m``; ``pose3d``:
    session → its 3-D pose file."""
    from mufasa.pose3d.io import marker_names, read_pose3d
    from mufasa.pose3d.stride_clock import fit_stride_clock
    recs = []
    w = m[m.moving.astype(bool) & (m[SPEED] > walk_mm_s)]
    for stem, g in w.groupby("session"):
        d, _ = read_pose3d(pose3d(stem))
        names = marker_names(d)
        xyz = np.stack([d[[f"{k}_x", f"{k}_y", f"{k}_z"]].to_numpy(float) for k in names], 1)
        recs.append((names, xyz, fps, list(zip(g.paw, np.searchsorted(d["frame"].to_numpy(), g.frame_on),
                                               strict=True))))
    return fit_stride_clock(recs, stride, info={"sessions": sorted(w.session.unique())})


def _gait_job(kw):
    try:
        s = run_gait(**kw)
        return {"ok": True, "steps": s["steps"], "size": s["size_vs_model"], "size_from": s.get("size_from")}
    except Exception as e:  # noqa: BLE001 - one session's failure is reported, the rest go on
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------------------------
# 4. measure
# ---------------------------------------------------------------------------------------------
def unit_heading(deg):
    a = np.radians(np.asarray(deg, float))
    return np.stack([np.cos(a), np.sin(a)], -1)


def limb_headings(g: pd.DataFrame) -> dict:
    """Each limb pair's heading and forward speed per frame, as the model drives them (hind: the
    lower section and half the mid; fore: the mid; :data:`mufasa.pose3d.gait.LIMB_DRIVE`)."""
    from mufasa.pose3d.gait import LIMB_DRIVE
    out = {}
    for L, w in LIMB_DRIVE.items():
        h = sum(wt * np.nan_to_num(unit_heading(g[f"{s}_heading_deg"])) for s, wt in w.items())
        n = np.linalg.norm(h, axis=1, keepdims=True)
        h = np.where(n > 1e-9, h / np.maximum(n, 1e-9), np.nan)
        v = sum(wt * g[f"{s}_v_fwd_mm_s"].to_numpy(float) for s, wt in w.items()) / sum(w.values())
        out[L] = (h, np.abs(v))
    return out


def plate_footfalls(paws_file, camera, cam_t: np.ndarray, min_conf: float) -> pd.DataFrame:
    """The session's confident paw footfalls, on the floor in the camera's world (mm), with their
    mid-stance frame."""
    from mufasa.pose3d.camera import Camera
    d, _ = TP.read_paws(paws_file)
    d = d[d.paw.isin(PAWS) & (d.confidence > min_conf) & (d.part_of < 0)].copy()
    cam = camera if not isinstance(camera, (str, Path)) else Camera.load(camera)
    w = cam.point_at_height(d[["x", "y"]].to_numpy(float), np.zeros(len(d))) if len(d) else np.zeros((0, 3))
    d["wx"], d["wy"] = w[:, 0], w[:, 1]
    d["t_mid"] = d.t_on + np.minimum(d.dur, 0.3) / 2
    d["frame_on"] = np.searchsorted(cam_t, d.t_on.to_numpy()).clip(0, len(cam_t) - 1)
    d["frame_mid"] = np.searchsorted(cam_t, d.t_mid.to_numpy()).clip(0, len(cam_t) - 1)
    return d


def measure_session(ff: pd.DataFrame, gait_frames: pd.DataFrame) -> pd.DataFrame:
    """Each footfall against the model's girdles at mid-stance: ``ahead_mm`` (along the limb's
    heading, from the girdle pair's midpoint), ``out_mm`` (to the paw's own side), the limb's
    speed; and stance, swing and stride from the paw's previous footfall."""
    g = gait_frames.set_index("frame") if "frame" in gait_frames else gait_frames
    idx = g.index.to_numpy()
    hv = limb_headings(g)
    rows = []
    for _, r in ff.iterrows():
        k = int(np.searchsorted(idx, r.frame_mid).clip(0, len(idx) - 1))
        p, q = r.paw, PARTNER[r.paw]
        gp = np.array([g[f"{p}_girdle_x"].iloc[k], g[f"{p}_girdle_y"].iloc[k]])
        gq = np.array([g[f"{q}_girdle_x"].iloc[k], g[f"{q}_girdle_y"].iloc[k]])
        h, v = hv[p[1]][0][k], hv[p[1]][1][k]
        mid = (gp + gq) / 2
        rel = np.array([r.wx, r.wy]) - mid
        lat = np.array([-h[1], h[0]])
        side = 1.0 if p[0] == "L" else -1.0
        rows.append((float(rel @ h), float(side * (rel @ lat)), float(v)))
    m = ff.copy()
    m[["ahead_mm", "out_mm", "limb_speed_mm_s"]] = np.array(rows) if rows else np.zeros((0, 3))
    m = m.sort_values(["paw", "t_on"])
    prev_off = m.groupby("paw").t_off.shift()
    prev_on = m.groupby("paw").t_on.shift()
    m["swing_s"] = m.t_on - prev_off
    m["stride_s"] = m.t_on - prev_on
    m["stride_mm"] = np.hypot(m.wx - m.groupby("paw").wx.shift(), m.wy - m.groupby("paw").wy.shift())
    m["stance_s"] = m.dur
    return m.sort_values("t_on")


# ---------------------------------------------------------------------------------------------
# 5. fit
# ---------------------------------------------------------------------------------------------
def power_law(v: np.ndarray, y: np.ndarray, b_range=(-1.5, 0.5)) -> tuple[float, float, int]:
    """``y = a · v^b``, a robust fit in logs (twice, dropping points past 2.5 robust SDs)."""
    ok = np.isfinite(v) & np.isfinite(y) & (v > 0) & (y > 0)
    lv, ly = np.log(v[ok]), np.log(y[ok])
    if len(lv) < 10:
        raise ValueError(f"too few points for a law ({len(lv)})")
    keep = np.ones(len(lv), bool)
    for _ in range(3):
        b, la = np.polyfit(lv[keep], ly[keep], 1)
        r = ly - (la + b * lv)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        keep = np.abs(r) < 2.5 * s
    b = float(np.clip(b, *b_range))
    la = float(np.median(ly[keep] - b * lv[keep]))
    return float(np.exp(la)), b, int(keep.sum())


def line_fit(x, y) -> tuple[float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    keep = np.ones(len(x), bool)
    for _ in range(3):
        c1, c0 = np.polyfit(x[keep], y[keep], 1)
        r = y - (c0 + c1 * x)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        keep = np.abs(r) < 2.5 * s
    return float(c0), float(c1), int(keep.sum())


def phases(m: pd.DataFrame) -> dict:
    """Touch-downs within the stride from each walking LH touch-down to the next (0…1), within each
    session (every session's clock starts at 0: pooled, one session's touch-downs would fall in
    another's strides)."""
    out = {p: [] for p in ("RH", "LF", "RF")}
    groups = m[m.walking].groupby("session") if "session" in m else [(None, m[m.walking])]
    for _, w in groups:
        w = w.sort_values("t_on")
        lh = w[w.paw == "LH"].t_on.to_numpy()
        for a, b in zip(lh[:-1], lh[1:], strict=True):
            if not 0.2 < b - a < 1.0:
                continue
            for p in out:
                t = w[(w.paw == p) & (w.t_on >= a) & (w.t_on < b)].t_on.to_numpy()
                if len(t):
                    out[p].append((t[0] - a) / (b - a))
    res = {"LH": 0.0}
    for p, v in out.items():
        if len(v) >= 5:
            ang = 2 * np.pi * np.asarray(v)
            res[p] = float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi)) % 1.0)
    return res


def phase_spread(m: pd.DataFrame) -> dict:
    """Per paw: strides and how tightly their phases agree (the mean resultant length, 0…1)."""
    out = {}
    for p in ("RH", "LF", "RF"):
        v = []
        for _, w in (m[m.walking].groupby("session") if "session" in m else [(None, m[m.walking])]):
            w = w.sort_values("t_on")
            lh = w[w.paw == "LH"].t_on.to_numpy()
            for a, b in zip(lh[:-1], lh[1:], strict=True):
                t = w[(w.paw == p) & (w.t_on >= a) & (w.t_on < b)].t_on.to_numpy()
                if 0.2 < b - a < 1.0 and len(t):
                    v.append((t[0] - a) / (b - a))
        ang = 2 * np.pi * np.asarray(v)
        out[p] = {"strides": len(v), "R": round(float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())), 2)
                  if len(v) else None}
    return out


SPEED = "speed_mm_s"        # the laws' speed: the plates' (the walking path's), not the 3-D limb speed (noisier)


def recover_status(S: pd.DataFrame, out: Path) -> int:
    """Fill each session's empty camera and stage statuses from what an earlier run left in ``out``
    (an earlier ``--overwrite`` run of later stages could have saved them empty). Returns how many."""
    n = 0
    for i, r in S.iterrows():
        cam = out / "cameras" / f"{r.session}.camera.toml"
        have = {"camera_file": str(cam) if cam.exists() else "",
                "pose3d_status": "ok" if (out / "pose3d" / f"{r.session}_3d.parquet").exists() else "",
                "default_status": "ok" if (out / "gait" / f"{r.session}.default_gait.parquet").exists() else "",
                "fitted_status": "ok" if (out / "gait" / f"{r.session}.fitted_gait.parquet").exists() else "",
                "sway_status": "ok" if (out / "gait" / f"{r.session}.sway_gait.parquet").exists() else ""}
        for c, v in have.items():
            if v and c in S and not str(S.at[i, c]):
                S.at[i, c] = v
                n += 1
    return n


RELAX_SHIFT_MM = 25.0       # slower than walking, a paw is moved once the body has left it by this (15, 25 and 35
                            # mm tried on the 48 training sessions; 15 steps more, 35 places walking paws worse)


def fit_bounds(m: pd.DataFrame, walk_mm_s: float = 100.0) -> tuple[dict, dict]:
    """Gait bounds from measured footfalls (the training sessions'), and how each was fitted.
    Speeds are the plates' (the centre of pressure's path at touch-down)."""
    from mufasa.pose3d.gait import BOUNDS
    m = m.copy()
    m["walking"] = m.moving.astype(bool) & (m[SPEED] > walk_mm_s)
    w = m[m.walking]
    b, info = {}, {}
    for L, name in (("F", "fore"), ("H", "hind")):
        wl = w[w.paw.str[1] == L]
        stn = wl[wl.stance_s <= 1.0]                          # a paw held while barely moving isn't a step
        a_, b_, n = power_law(stn[SPEED].to_numpy(), stn.stance_s.to_numpy(), b_range=(-1.5, 0.0))
        b[f"stance_law_{name}"] = (round(a_, 4), round(b_, 4))
        info[f"stance_law_{name}"] = {"n": n}
        sw = wl[(wl.swing_s > 0.04) & (wl.swing_s < 0.4) & (wl.stride_s < 1.0)]
        a_, b_, n = power_law(sw[SPEED].to_numpy(), sw.swing_s.to_numpy(), b_range=(-0.6, 0.3))
        b[f"swing_law_{name}"] = (round(a_, 4), round(b_, 4))
        info[f"swing_law_{name}"] = {"n": n}
        al = m[m.paw.str[1] == L]
        use = wl if len(wl) >= 30 else al
        b[f"base_of_support_{name}_mm"] = round(2 * float(np.median(use.out_mm)), 1)
        b[f"neutral_ahead_{name}_mm"] = round(float(np.median(use.ahead_mm)), 1)
        info[f"offsets_{name}"] = {"n": int(len(use)), "from": "walking" if use is wl else "all",
                                   "ahead_iqr_mm": [round(float(x), 1) for x in np.percentile(use.ahead_mm, [25, 75])],
                                   "out_iqr_mm": [round(float(x), 1) for x in np.percentile(use.out_mm, [25, 75])],
                                   "standing_ahead_mm": round(float(np.median(al[~al.walking].ahead_mm)), 1)
                                   if (~al.walking).any() else None}
    st = w[(w.stride_s > 0.2) & (w.stride_s < 1.0) & (w.stride_mm > 30) & (w.stride_mm < 400)]   # > 30 mm: not a paw re-placed
    c0, c1, n = line_fit(st[SPEED].to_numpy(), st.stride_mm.to_numpy())
    b["stride_at_rest_mm"], b["stride_per_speed_s"] = round(max(c0, 0.0), 1), round(max(c1, 0.0), 4)
    b["stride_max_mm"] = round(float(np.percentile(st.stride_mm, 99)), 1)
    info["stride"] = {"n": n}
    b["stance_min_s"] = round(float(np.percentile(w.stance_s, 5)), 3)
    sw = w[(w.swing_s > 0.04) & (w.swing_s < 0.4)]
    b["swing_min_s"] = round(float(np.percentile(sw.swing_s, 1)), 3)
    b["swing_max_s"] = round(float(np.percentile(sw.swing_s, 99)), 3)
    b["law_speed_mm_s"] = tuple(round(float(x), 1) for x in np.percentile(w[SPEED], [5, 95]))
    ok = w[[SPEED, "limb_speed_mm_s"]].dropna()
    info["speed_check"] = {"n": int(len(ok)), "corr": round(float(np.corrcoef(ok[SPEED], ok.limb_speed_mm_s)[0, 1]), 3)
                           if len(ok) > 2 else None,
                           "limb_over_plates_median": round(float(np.median(ok.limb_speed_mm_s / ok[SPEED])), 3)
                           if len(ok) else None}
    ph = phases(m)
    if len(ph) == 4:
        b["phase_offsets"] = {p: round(v, 3) for p, v in ph.items()}
    info["phase_offsets"] = phase_spread(m)
    b["duty_fore"] = None
    b["duty_hind"] = None
    # 122mu: the laws and phases come from walking footfalls only, so they hold from that speed up
    b["clock_min_speed_mm_s"], b["relax_shift_mm"] = float(walk_mm_s), RELAX_SHIFT_MM
    unknown = set(b) - set(BOUNDS)
    assert not unknown, unknown
    info["footfalls"] = {"all": int(len(m)), "walking": int(len(w))}
    return b, info


# ---------------------------------------------------------------------------------------------
# 7. score
# ---------------------------------------------------------------------------------------------
CHANCE_S = np.array([0.5, 0.7, 0.9, 1.1, 1.3, 1.5])


def score_session(ff: pd.DataFrame, steps: pd.DataFrame, cam_t: np.ndarray) -> pd.DataFrame:
    """Each footfall against the model's stances: ``down`` (its paw in stance at mid-stance),
    ``err_mm`` (from that stance), ``nearest_right`` (the nearest planted paw is the same paw),
    ``onset_err_s`` (model − plates), ``down_chance`` (how often its paw is in stance ½–1½ s before and
    after: what ``down`` would be if the model's timing knew nothing, 122mu)."""
    s = steps.copy()
    on, off = s.on_frame.to_numpy(), s.off_frame.to_numpy()
    dt = float(np.median(np.diff(cam_t))) if len(cam_t) > 1 else 1 / 30
    shift = np.unique(np.round(np.r_[-CHANCE_S, CHANCE_S] / dt)).astype(int)
    rows = []
    for _, r in ff.iterrows():
        f = r.frame_mid
        cur = (on <= f) & (off >= f)
        same = cur & (s.paw.to_numpy() == r.paw)
        err = np.hypot(s.x.to_numpy() - r.wx, s.y.to_numpy() - r.wy)
        down = bool(same.any())
        e = float(err[same].min()) if down else np.nan
        onset = float(cam_t[min(int(on[same][np.argmin(err[same])]), len(cam_t) - 1)] - r.t_on) if down else np.nan
        near = s.paw.to_numpy()[cur][np.argmin(err[cur])] if cur.any() else None
        mine = s.paw.to_numpy() == r.paw
        ch = float(np.mean([(mine & (on <= f + k) & (off >= f + k)).any() for k in shift]))
        rows.append((down, e, near == r.paw if near is not None else False, onset, ch))
    out = ff[["session", "contact", "paw", "t_on", "t_off", "moving", "wx", "wy"]].copy()
    out[["down", "err_mm", "nearest_right", "onset_err_s", "down_chance"]] = pd.DataFrame(rows, index=ff.index)
    out["down"] = out.down.astype(bool)
    out["nearest_right"] = out.nearest_right.astype(bool)
    return out


def summarise(sc: pd.DataFrame) -> dict:
    return {"footfalls": int(len(sc)), "down": round(float(sc.down.mean()), 3) if len(sc) else np.nan,
            "down_chance": round(float(sc.down_chance.mean()), 3) if len(sc) and "down_chance" in sc else np.nan,
            "within_20mm": round(float((sc.err_mm < 20).mean()), 3) if len(sc) else np.nan,
            "median_err_mm": round(float(np.nanmedian(sc.err_mm)), 1) if sc.err_mm.notna().any() else np.nan,
            "nearest_right": round(float(sc.nearest_right.mean()), 3) if len(sc) else np.nan,
            "median_abs_onset_s": round(float(np.nanmedian(np.abs(sc.onset_err_s))), 3)
            if sc.onset_err_s.notna().any() else np.nan}


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def qc_session(path, stem, ff, steps_default, steps_fitted, cam_t, split, best="fitted"):
    """The floor (plates filled, the fitted model's stances hollow, joined when matched) and the
    timeline (per paw: plates, default, fitted)."""
    plt = _plt()
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(2, 1, 1)
    for p in PAWS:
        a = ff[ff.paw == p]
        ax.scatter(a.wx, a.wy, s=28, c=COLORS[p], label=f"{p} plates", alpha=0.85)
        if steps_fitted is not None:
            b = steps_fitted[steps_fitted.paw == p]
            ax.scatter(b.x, b.y, s=40, facecolors="none", edgecolors=COLORS[p], lw=1.2)
    ax.set_aspect("equal")
    ax.set(xlabel="x (mm)", ylabel="y (mm)",
           title=f"{stem} ({split}) — the floor: plates (filled), {best} model's stances (rings)")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    tl = fig.add_subplot(2, 1, 2)
    tf = lambda fr: cam_t[np.clip(np.asarray(fr, int), 0, len(cam_t) - 1)]  # noqa: E731
    y = 0
    ticks, labels = [], []
    for p in PAWS:
        for name, src in (("plates", None), ("default", steps_default), (best, steps_fitted)):
            if src is None and name != "plates":
                y += 1
                continue
            if name == "plates":
                a = ff[ff.paw == p]
                segs = list(zip(a.t_on, a.t_off - a.t_on, strict=True))
            else:
                b = src[src.paw == p]
                segs = list(zip(tf(b.on_frame), tf(b.off_frame) - tf(b.on_frame), strict=True))
            tl.broken_barh(segs, (y - 0.35, 0.7), color=COLORS[p], alpha=1.0 if name == "plates" else 0.45)
            ticks.append(y)
            labels.append(f"{p} {name}")
            y += 1
        y += 0.5
    tl.set_yticks(ticks)
    tl.set_yticklabels(labels, fontsize=7)
    tl.invert_yaxis()
    tl.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def fig_laws(path, m: pd.DataFrame, fitted: dict, walk_mm_s=100.0):
    from mufasa.pose3d.gait import BOUNDS, gait_laws
    plt = _plt()
    w = m[m.moving.astype(bool) & (m[SPEED] > walk_mm_s)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    v = np.linspace(80, 700, 100)
    for L, mk in (("F", "o"), ("H", "s")):
        wl = w[w.paw.str[1] == L]
        axs[0].scatter(wl[SPEED], wl.stance_s, s=6, alpha=0.3, marker=mk, label=f"{'fore' if L == 'F' else 'hind'}")
        sw = wl[(wl.swing_s > 0.04) & (wl.swing_s < 0.4)]
        axs[1].scatter(sw[SPEED], sw.swing_s, s=6, alpha=0.3, marker=mk)
        for bnd, ls, nm in ((BOUNDS, ":", "CatWalk"), ({**BOUNDS, **fitted}, "-", "fitted")):
            law = [gait_laws(x, L, bnd) for x in v]
            axs[0].plot(v, [q["stance_s"] for q in law], ls, label=f"{nm} {L}")
            axs[1].plot(v, [q["swing_s"] for q in law], ls)
    st = w[(w.stride_s > 0.2) & (w.stride_s < 1.0) & (w.stride_mm > 30) & (w.stride_mm < 400)]
    axs[2].scatter(st[SPEED], st.stride_mm, s=6, alpha=0.3)
    for bnd, ls in ((BOUNDS, ":"), ({**BOUNDS, **fitted}, "-")):
        axs[2].plot(v, [gait_laws(x, "F", bnd)["stride_mm"] for x in v], ls)
    for a, t in zip(axs, ("stance (s)", "swing (s)", "stride (mm)"), strict=True):
        a.set(xlabel="speed on the plates (mm/s)", ylabel=t)
    axs[0].legend(fontsize=7)
    fig.suptitle("plates (points) against the gait laws: CatWalk (dotted), fitted here (solid)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def fig_speed(path, m: pd.DataFrame):
    """The model's limb speed (3-D markers) against the plates' at each walking footfall: the gait
    model times its stances and strides by the first."""
    plt = _plt()
    w = m[m.moving.astype(bool)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for L, mk in (("F", "o"), ("H", "s")):
        q = w[w.paw.str[1] == L]
        axs[0].scatter(q[SPEED], q.limb_speed_mm_s, s=6, alpha=0.4, marker=mk, label="fore" if L == "F" else "hind")
    hi = float(np.nanpercentile(np.r_[w[SPEED], w.limb_speed_mm_s], 98)) if len(w) else 1.0
    axs[0].plot([0, hi], [0, hi], "k:", lw=0.8)
    axs[0].set(xlim=(0, hi), ylim=(0, hi), xlabel="plates (mm/s)", ylabel="3-D limb speed (mm/s)",
               title="walking footfalls: the model's speed against the plates'")
    axs[0].legend(fontsize=8)
    c = w.groupby("session").apply(lambda g: np.corrcoef(g[SPEED], g.limb_speed_mm_s)[0, 1] if len(g) > 4 else np.nan,
                                   include_groups=False).dropna().sort_values()
    axs[1].barh(range(len(c)), c.to_numpy())
    axs[1].set_yticks(range(len(c)))
    axs[1].set_yticklabels([s.replace("thakorN-wl-", "") for s in c.index], fontsize=6)
    axs[1].set(xlim=(-1, 1), xlabel="correlation", title="per session")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def fig_offsets(path, m: pd.DataFrame, fitted: dict):
    from mufasa.pose3d.gait import BOUNDS
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for a, (L, name) in zip(axs, (("F", "fore"), ("H", "hind")), strict=True):
        for p in PAWS:
            if p[1] != L:
                continue
            q = m[m.paw == p]
            a.scatter(q.out_mm, q.ahead_mm, s=6, alpha=0.3, c=COLORS[p], label=p)
        a.scatter([BOUNDS[f"base_of_support_{name}_mm"] / 2], [BOUNDS.get(f"neutral_ahead_{name}_mm", 0.0)], marker="x",
                  s=120, c="k", label="CatWalk")
        a.scatter([fitted[f"base_of_support_{name}_mm"] / 2], [fitted[f"neutral_ahead_{name}_mm"]], marker="*", s=200,
                  c="m", label="fitted")
        a.axhline(0, c="0.7", lw=0.8)
        a.axvline(0, c="0.7", lw=0.8)
        a.set(xlabel="out to its side (mm)", title=f"{name} paws at mid-stance, from the girdle pair's midpoint")
        a.legend(fontsize=8)
    axs[0].set_ylabel("ahead along the heading (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def fig_scores(path, sc: pd.DataFrame):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for split, ls in (("train", ":"), ("test", "-")):
        for which, c in (("default", "0.4"), ("fitted", "m"), ("sway", "tab:green")):
            e = np.sort(sc[(sc.split == split) & (sc.bounds == which)].err_mm.dropna().to_numpy())
            if len(e):
                axs[0].plot(e, np.arange(1, len(e) + 1) / len(e), ls, c=c, label=f"{which}, {split}")
    axs[0].set(xlim=(0, 80), xlabel="distance from the model's stance of that paw (mm)", ylabel="share of footfalls",
               title="where the model has the paw down")
    axs[0].legend(fontsize=8)
    t = sc[sc.split == "test"].groupby(["bounds", "paw"])[["down", "nearest_right"]].mean().unstack(0)
    t.plot.bar(ax=axs[1])
    axs[1].set(ylim=(0, 1), title="held-out sessions: paw down / nearest planted paw right", xlabel="")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------
def _cam_t(tactile, cam) -> np.ndarray:
    return np.asarray(TP.load_tactile_meta(tactile)["cameras"][str(cam)]["frame_timestamps"], float)


def _write_bounds(path: Path, bounds: dict, info: dict, sessions: list[str]):
    path.write_text(json.dumps({"source": "TactileArena footfalls (tactile_gait_calibration.py, 122mn)",
                                "fitted_from": {"sessions": sessions, **info}, "bounds": bounds}, indent=1,
                               default=lambda o: list(o) if isinstance(o, tuple) else str(o)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Usage"):])
    ap.add_argument("paws", nargs="+", help="folders of .paws.parquet (tactile_paws.py), or the files")
    ap.add_argument("--out", required=True, help="the calibration's folder")
    ap.add_argument("--selection", help="tactile_sessions_selected.csv: only the sessions marked good")
    ap.add_argument("--tracking-root", help="find each session's tracking here if it moved")
    ap.add_argument("--tactile-root", help="find each session's plates here if they moved")
    ap.add_argument("--mass", help="TactileArena's annotations/mass.csv: each rat's weight that day")
    ap.add_argument("--box", action="append", default=[], metavar="CAM=LABELS",
                    help="a camera's empty-box labels (FreeDLC labels.parquet/.csv: floor_1…4, top_1…4), "
                         "in the full video's pixels; repeat per camera")
    ap.add_argument("--wall-height", type=float, help="the box's walls (mm): the camera's height from the box")
    ap.add_argument("--camera-height", type=float, help="the camera above the floor (mm), instead")
    ap.add_argument("--video-size", default="1920x1080", help="the full video's size (the box labels' pixels)")
    ap.add_argument("--track-size", default="640x360", help="the tracking's pixel size")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--device", default="auto", help="mufasa-pose3d infer --device")
    ap.add_argument("--jobs", type=int, default=2, help="sessions at once")
    ap.add_argument("--min-confidence", type=float, default=0.8)
    ap.add_argument("--test", type=float, default=1 / 3, help="share of each rat's sessions held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default=",".join(STAGES), help=f"which, of {','.join(STAGES)}")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = set(stages) - set(STAGES)
    if bad:
        ap.error(f"unknown stages {sorted(bad)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vw, vh = (int(x) for x in a.video_size.lower().split("x"))
    tw, th = (int(x) for x in a.track_size.lower().split("x"))
    t0 = time.time()

    S = find_sessions(a.paws, a.selection, a.tracking_root, a.tactile_root)
    if S.empty:
        print("no sessions found", file=sys.stderr)
        return 2
    sp = out / "sessions.csv"
    if sp.exists():                  # carry on from an earlier run (--overwrite redoes the stages asked, not the rest)
        old = pd.read_csv(sp).set_index("session")
        for c in ("split", "camera_file", "camera_note", "pose3d_status", "default_status", "fitted_status",
              "sway_status"):
            if c in old:
                S[c] = S.session.map(old[c])
    if "split" not in S or S.split.isna().any():
        S["split"] = split_sessions(S, a.test, a.seed)
    S["mass_g"] = [rat_mass(a.mass, s) for s in S.session]
    for c in ("camera_file", "camera_note", "pose3d_status", "default_status", "fitted_status",
              "sway_status"):
        if c not in S:
            S[c] = ""
        S[c] = S[c].fillna("").astype(str)

    def save():
        S.to_csv(sp, index=False)
    print(f"{len(S)} sessions ({(S.split == 'test').sum()} held out), out: {out}")

    # 1. cameras ---------------------------------------------------------------------------- #
    if "cameras" in stages:
        boxes = {}
        for spec in a.box:
            cam_id, path = spec.split("=", 1)
            boxes[int(cam_id)] = box_geometry(path, tw / vw)
        heights = {}
        for c, b in boxes.items():
            if a.wall_height:
                heights[c] = camera_height_from_box(b["spread"], a.wall_height)
                print(f"camera {c}: tops spread ×{b['spread']:.3f} from the floor corners (fit {b['fit_px']:.1f} px): "
                      f"{heights[c]:.0f} mm above the floor; below it ({b['nadir'][0]:.0f}, {b['nadir'][1]:.0f}) px")
        Z_default = a.camera_height or (float(np.mean(list(heights.values()))) if heights else None)
        if Z_default is None:
            ap.error("the camera's height: --camera-height, or --box with --wall-height")
        rows = []
        for i, r in S.iterrows():
            f = out / "cameras" / f"{r.session}.camera.toml"
            if f.exists() and not a.overwrite:
                continue
            Z = a.camera_height or heights.get(r.camera, Z_default)
            try:
                path, rep = make_camera(r.paws, Z, (tw, th), boxes.get(r.camera), out / "cameras", r.session)
                S.at[i, "camera_file"] = str(path)
                S.at[i, "camera_note"] = (f"{rep.method}; {rep.px_per_mm:.3f} px/mm; aspect {rep.measured_aspect:.2f}; "
                                          f"keystone {rep.keystone_pct:.1f}%; {Z:.0f} mm"
                                          + ("" if r.camera in boxes else "; below the camera: the image centre"))
                rows.append({"session": r.session, "camera": r.camera, "height_mm": Z, "px_per_mm": rep.px_per_mm,
                             "principal_x": rep.principal_px[0], "principal_y": rep.principal_px[1],
                             "aspect": rep.measured_aspect, "keystone_pct": rep.keystone_pct,
                             "from_box": r.camera in boxes})
            except Exception as e:  # noqa: BLE001
                S.at[i, "camera_note"] = f"failed: {e}"
        if rows:
            cf = out / "cameras" / "cameras.csv"
            old = pd.read_csv(cf) if cf.exists() and not a.overwrite else None
            new = pd.DataFrame(rows)
            (pd.concat([old[~old.session.isin(new.session)], new]) if old is not None else new).to_csv(cf, index=False)
        S["camera_file"] = [str(out / "cameras" / f"{s}.camera.toml") if (out / "cameras" / f"{s}.camera.toml").exists()
                            else "" for s in S.session]
        save()
        print(f"cameras: {(S.camera_file != '').sum()}/{len(S)}")

    p3 = lambda s: out / "pose3d" / f"{s}_3d.parquet"  # noqa: E731
    gpath = lambda s, w: out / "gait" / f"{s}.{w}_gait.parquet"  # noqa: E731
    spath = lambda s, w: out / "gait" / f"{s}.{w}_steps.csv"  # noqa: E731
    if recover_status(S, out):
        save()

    # 2. 3-D -------------------------------------------------------------------------------- #
    if "pose3d" in stages:
        (out / "pose3d").mkdir(exist_ok=True)
        todo = [(i, r) for i, r in S.iterrows() if r.camera_file and (a.overwrite or not p3(r.session).exists())]
        (out / "pose3d" / "logs").mkdir(exist_ok=True)

        def one(ir):
            i, r = ir
            rc, log = run_pose3d(r.tracking, r.camera_file, p3(r.session), a.device, a.fps)
            (out / "pose3d" / "logs" / f"{r.session}.log").write_text(log)
            return i, rc, log.strip().splitlines()[-1] if log.strip() else ""
        with ThreadPoolExecutor(max(1, a.jobs)) as ex:
            for n, (i, rc, last) in enumerate(ex.map(one, todo), 1):
                S.at[i, "pose3d_status"] = "ok" if rc == 0 else f"failed: {last}"
                print(f"  3-D {n}/{len(todo)} {S.at[i, 'session']}: {S.at[i, 'pose3d_status']}")
        for i, r in S.iterrows():
            if p3(r.session).exists() and not r.pose3d_status:
                S.at[i, "pose3d_status"] = "ok"
        save()
        print(f"3-D: {(S.pose3d_status == 'ok').sum()}/{len(S)}")

    from mufasa.pose3d.gait import BOUNDS, load_bounds, read_gait

    def gait_stage(which: str, bounds: dict, clock=None):
        (out / "gait").mkdir(exist_ok=True)
        jobs = [(i, dict(pose3d=p3(r.session), out=gpath(r.session, which), mass_g=r.mass_g, bounds=bounds, fps=a.fps,
                         clock=clock))
                for i, r in S.iterrows() if p3(r.session).exists()
                and (a.overwrite or which != "default" or not gpath(r.session, which).exists())]
        col = f"{which}_status"
        with ProcessPoolExecutor(max(1, a.jobs)) as ex:
            for (i, _), res in zip(jobs, ex.map(_gait_job, [j for _, j in jobs]), strict=True):
                S.at[i, col] = "ok" if res["ok"] else f"failed: {res['error']}"
        for i, r in S.iterrows():
            if gpath(r.session, which).exists() and not S.at[i, col]:
                S.at[i, col] = "ok"
        save()
        print(f"gait ({which}): {(S[col] == 'ok').sum()}/{len(S)}")

    def load_stage(which: dict, split: str | None = None) -> pd.DataFrame:
        jobs = [dict(session=r.session, paws=r.paws, tactile=r.tactile, camera=r.camera, camera_file=r.camera_file,
                     split=r.split, gaits={k: str(gpath(r.session, k)) for k in which if gpath(r.session, k).exists()})
                for _, r in S[S.default_status == "ok"].iterrows() if split in (None, r.split)]
        parts = []
        with ProcessPoolExecutor(max(1, a.jobs)) as ex:
            for res in ex.map(_load_job, [j for j in jobs if j["gaits"]]):
                if isinstance(res, str):
                    print(f"load: {res}", file=sys.stderr)
                elif len(res):
                    parts.append(res)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # 3. gait, default bounds --------------------------------------------------------------- #
    if "gait" in stages:
        gait_stage("default", dict(BOUNDS))

    # 4. measure ---------------------------------------------------------------------------- #
    mpath = out / "footfalls_measured.parquet"
    if "measure" in stages:
        parts = []
        for _, r in S[S.default_status == "ok"].iterrows():
            cam_t = _cam_t(r.tactile, r.camera)
            ff = plate_footfalls(r.paws, r.camera_file, cam_t, a.min_confidence)
            ff["session"] = r.session
            g, _ = read_gait(gpath(r.session, "default"))
            mm = measure_session(ff, g)
            mm["split"] = r.split
            parts.append(mm)
        M = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        M.to_parquet(mpath, index=False)
        print(f"measured: {len(M)} footfalls from {M.session.nunique() if len(M) else 0} sessions")

    # 5. fit -------------------------------------------------------------------------------- #
    bpath, cpath = out / "tactile_gait_bounds.json", out / "stride_clock.json"
    if "fit" in stages:
        M = pd.read_parquet(mpath)
        tr = M[M.split == "train"]
        fitted, info = fit_bounds(tr)
        off = load_stage({"default": "default"}, "train")
        if len(off):
            lb, li = fit_load(off)
            fitted.update(lb)
            info["load"] = li
            print(f"load ahead of the centre of mass: {lb} ({li})")
        _write_bounds(bpath, fitted, info, sorted(tr.session.unique()))
        fig_laws(out / "fit_laws.png", tr, fitted)
        fig_offsets(out / "fit_offsets.png", tr, fitted)
        fig_speed(out / "speed_check.png", M)
        try:
            clk = fit_clock(tr, p3, (fitted["stride_at_rest_mm"], fitted["stride_per_speed_s"]), a.fps)
            clk.save(cpath)
            print(f"stride clock: {clk.info['touch_downs']} walking touch-downs -> {cpath}")
        except ValueError as e:                              # too few touch-downs: the bounds alone
            cpath.unlink(missing_ok=True)
            print(f"no stride clock: {e}", file=sys.stderr)
        print(f"fitted on {tr.session.nunique()} sessions, {len(tr)} footfalls -> {bpath}")

    # 6. the model with the fitted bounds -------------------------------------------------- #
    if "refit" in stages:
        gait_stage("fitted", load_bounds(bpath))
        if cpath.exists():
            gait_stage("sway", load_bounds(bpath), str(cpath))

    # 7. score ------------------------------------------------------------------------------ #
    if "score" in stages:
        parts = []
        (out / "qc").mkdir(exist_ok=True)
        for _, r in S[S.default_status == "ok"].iterrows():
            cam_t = _cam_t(r.tactile, r.camera)
            ff = plate_footfalls(r.paws, r.camera_file, cam_t, a.min_confidence)
            ff["session"] = r.session
            st = {}
            for which in ("default", "fitted", "sway"):
                if spath(r.session, which).exists():
                    st[which] = pd.read_csv(spath(r.session, which))
                    sc = score_session(ff, st[which], cam_t)
                    sc["bounds"], sc["split"] = which, r.split
                    parts.append(sc)
            qc_session(out / "qc" / f"{r.session}.png", r.session, ff, st.get("default"),
                       st.get("sway", st.get("fitted")), cam_t, r.split,
                       "sway" if "sway" in st else "fitted")
        if not parts:
            print("score: no session with its model's steps to score (the gait stage has not run, or failed: see "
                  "sessions.csv)", file=sys.stderr)
            return 1
        SC = pd.concat(parts, ignore_index=True)
        SC.to_parquet(out / "scores_footfalls.parquet", index=False)
        per = pd.DataFrame([{"session": s, "bounds": b, "split": sp_, **summarise(g)}
                            for (s, b, sp_), g in SC.groupby(["session", "bounds", "split"])])
        per.to_csv(out / "scores_sessions.csv", index=False)
        LO = load_stage(dict.fromkeys(("default", "fitted", "sway")))
        if len(LO):
            LO.to_parquet(out / "scores_load.parquet", index=False)
        fig_scores(out / "scores.png", SC)
        print("scores:")
        for (b, sp_), g in SC.groupby(["bounds", "split"]):
            print(f"  {b:8s} {sp_:5s} {summarise(g)}")

    # 8. report ----------------------------------------------------------------------------- #
    if "report" in stages:
        write_report(out, S, a)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


def write_report(out: Path, S: pd.DataFrame, a) -> None:
    from mufasa.pose3d.gait import BOUNDS
    L = ["# Gait model calibration on TactileArena footfalls", "",
         f"`tactile_gait_calibration.py` (122mn), {time.strftime('%Y-%m-%d %H:%M')}.", "",
         f"* sessions: {len(S)} ({(S.split == 'train').sum()} to fit, {(S.split == 'test').sum()} held out, "
         f"seed {a.seed}); 3-D {(S.pose3d_status == 'ok').sum()}, gait default {(S.default_status == 'ok').sum()}, "
         f"fitted {(S.fitted_status == 'ok').sum()}",
         f"* footfalls: confidence > {a.min_confidence}, paws only, no fragments",
         "* scored from the plates' side: each footfall the plates saw, against the model. Stances the model has where "
         "the plates saw none (off the plates, or a contact not confidently labelled) are not counted against it, so "
         "these are hits, not false alarms.", ""]
    fails = S[S.pose3d_status.str.startswith("failed") | S.default_status.str.startswith("failed")
              | S.fitted_status.str.startswith("failed") | S.camera_note.str.startswith("failed")]
    if len(fails):
        L += ["## Failed", ""] + [f"* {r.session}: {r.camera_note if r.camera_note.startswith('failed') else ''} "
                                  f"{r.pose3d_status if r.pose3d_status.startswith('failed') else ''} "
                                  f"{r.default_status if r.default_status.startswith('failed') else ''}".strip()
                                  for _, r in fails.iterrows()] + [""]
    cf = out / "cameras" / "cameras.csv"
    if cf.exists():
        c = pd.read_csv(cf)
        L += ["## Cameras", "", f"* height {c.height_mm.median():.0f} mm; floor {c.px_per_mm.median():.3f} px/mm "
              f"(tracking pixels; {c.px_per_mm.min():.3f}–{c.px_per_mm.max():.3f}); plates' aspect in the image "
              f"{c.aspect.median():.2f} (true 4.00); keystone ≤ {c.keystone_pct.max():.1f}%",
              f"* below the camera from the box: {int(c.from_box.sum())} sessions; the image centre: "
              f"{int((~c.from_box).sum())}", ""]
    bpath = out / "tactile_gait_bounds.json"
    if bpath.exists():
        fit = json.loads(bpath.read_text())
        b, info = fit["bounds"], fit["fitted_from"]
        L += ["## Fitted bounds", "", f"From {len(info['sessions'])} sessions, {info['footfalls']['all']} footfalls "
              f"({info['footfalls']['walking']} walking). `mufasa-pose3d gait --bounds-file {bpath.name}`.", "",
              "| bound | CatWalk | fitted |", "|---|---|---|"]
        for k, v in b.items():
            L.append(f"| {k} | {BOUNDS.get(k)} | {v} |")
        sc_ = info.get("speed_check", {})
        L += ["", "Laws against the plates' speed (the path of the centre of pressure). The model times them by its "
              f"3-D limb speed, which follows the plates' with correlation {sc_.get('corr')} "
              f"(median ratio {sc_.get('limb_over_plates_median')}; `speed_check.png`).", "",
              "![laws](fit_laws.png)", "", "![offsets](fit_offsets.png)", "", "![speed](speed_check.png)", ""]
    sp = out / "scores_sessions.csv"
    if (out / "scores_footfalls.parquet").exists():
        SC = pd.read_parquet(out / "scores_footfalls.parquet")
        pct = lambda x: f"{x:.0%}" if np.isfinite(x) else "–"  # noqa: E731
        L += ["## Scores", "", "| bounds | sessions | footfalls | paw down | by chance | within 20 mm | median error (mm) | "
              "nearest planted paw right | onset error (s) |", "|---|---|---|---|---|---|---|---|---|"]
        for (b_, sp_), g in SC.groupby(["bounds", "split"]):
            s = summarise(g)
            L.append(f"| {b_} | {sp_} | {s['footfalls']} | {s['down']:.0%} | {pct(s['down_chance'])} | {s['within_20mm']:.0%} | "
                     f"{s['median_err_mm']} | {s['nearest_right']:.0%} | {s['median_abs_onset_s']} |")
        L += ["", "default: CatWalk's bounds; fitted: the bounds above; sway: those, with the stride clock read from "
              "the body's sway (`stride_clock.json`; `mufasa-pose3d gait --stride-clock`).",
              "", "By chance: the same model's steps shifted ½–1½ s in time. Paw down no higher than this says the "
              "model's timing does not follow the rat's.",
              "", "Walking and standing (held out):", "", "| bounds | walking | footfalls | paw down | by chance | "
              "median error (mm) | nearest right |", "|---|---|---|---|---|---|---|"]
        for (b_, mv), g in SC[SC.split == "test"].groupby(["bounds", "moving"]):
            s = summarise(g)
            L.append(f"| {b_} | {bool(mv)} | {s['footfalls']} | {s['down']:.0%} | {pct(s['down_chance'])} | {s['median_err_mm']} | "
                     f"{s['nearest_right']:.0%} |")
        L += ["", "![scores](scores.png)", ""]
        lf = out / "scores_load.parquet"
        if lf.exists():
            q = pd.read_parquet(lf)
            q = q[q.split == "test"].groupby(["what", "bounds"]).ahead_mm.agg(
                ["size", "median", lambda x: x.abs().median()])
            L += ["## Load (held out)", "", "How far the plates' centre of pressure is ahead (+) of the model's, along "
                  "hips to shoulders. At rest the plates often miss a lightly set fore paw.", "",
                  "| | bounds | frames | median (mm) | median size (mm) |", "|---|---|---|---|---|"]
            L += [f"| {w} | {b_} | {int(r.iloc[0])} | {r.iloc[1]:+.1f} | {r.iloc[2]:.1f} |" for (w, b_), r in q.iterrows()]
            L += [""]
        if sp.exists():
            per = pd.read_csv(sp)
            best = "sway" if (per.bounds == "sway").any() else "fitted"
            w = per[per.bounds == best].sort_values("median_err_mm", ascending=False).head(10)
            L += [f"Worst sessions ({best}; `qc/<session>.png`):", ""] + \
                 [f"* {r.session} ({r.split}): {r.median_err_mm} mm, paw down {r.down:.0%}, nearest right "
                  f"{r.nearest_right:.0%}" for _, r in w.iterrows()] + [""]
    (out / "report.md").write_text("\n".join(L))
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
