#!/usr/bin/env python3
"""Refine pose labels with the body: where the virtual rodent cannot explain a label, propose where it puts it (122mp).

One round, per session:

1. **Merge**: the session's 2-D pose (a model's tracking, FreeDLC's long ``.fdlc.parquet``) with the
   labels made so far in the FreeDLC project (``sources/annotations/<video>/labels.parquet``): a labelled
   frame's markers replace the tracking's there, with likelihood 1.
2. **3-D**: Mufasa's single-camera inference (:func:`mufasa.pose3d.mono.reconstruct_mono`) on the
   markers the body has (:data:`mufasa.pose3d.rodent_model.LABELS`), through the session's camera
   (``tactile_gait_calibration.py``'s ``cameras/``, or any ``camera.toml``).
3. **The body**: the virtual rodent fitted to every frame (:func:`mufasa.biomech.smoother.smooth_pose3d`:
   bones keep their lengths, joints stay in range, motion smooth, labels it cannot explain down-weighted
   and flagged), its size from the rat's weight (``--mass``, TactileArena's ``mass.csv``, or ``--mass-g``).
4. **Back into the image**: the body's markers projected through the camera; each marker's distance
   from where it was (``d_px``). A marker disagrees past ``--threshold-mm`` (at the floor's scale) or
   ``--relative`` × its own median distance on the tracked frames, whichever is larger (a marker the
   body places differently from the labeller, as ``back_V2``, sits off it everywhere).
5. **Proposals**, in the video's own pixels, for ``fdlc import labels … --propose``:

   * **review** — labelled frames: each labelled marker the body disagrees with, at the body's place
     (a label error, a left/right swap — or the body is wrong there; you decide in napari);
   * **new** — unlabelled frames where the tracking and the body disagree most (``--new`` frames, spread
     over the session as ``fdlc extract --from-run`` spreads them): the body's place for the markers it
     disagrees on, the tracking's for the rest.

Markers the body does not have (``testes``, ``paw_*``) are left as labelled: they are not fitted, and
the paws come from the plates instead (``tactile_paws.py``'s ``.paws.fdlc.parquet``, ``fdlc import labels
--propose``).

Each round starts again from the tracking, with the labels as they are now, so the body never feeds on
its own output: correct and accept the proposals in napari, save, and run the next round
(``--round 2`` …). Stop when ``summary.json``'s disagreements stop falling.

Outputs (``--out``), per session and round ``r``: ``<stem>.r<r>.body_3d.parquet`` (the body, 3-D),
``<stem>.r<r>.body.fdlc.parquet`` (the body's markers in the image, with the rest as labelled or
tracked: ``fdlc import run`` shows it in napari), ``<stem>.r<r>.propose_review.fdlc.parquet`` and
``…propose_new.fdlc.parquet``, ``<stem>.r<r>.review.csv`` (each disagreement: frame, marker, labelled or
tracked, distance), ``<stem>.r<r>.summary.json``, ``<stem>.r<r>.png`` (per marker; over the session),
and ``round<r>_import.sh``: the ``fdlc import`` commands.

``--method sweeps`` (122mr) first sweeps the virtual rodent through the session forwards and backwards with
its momentum (:mod:`mufasa.biomech.sweeps`): a label the body's motion cannot reach from the frames before it
or from the frames after it is rejected on its own (``flagged``), and a left/right pair that fits crossed is
a ``swap``. Step 3's windowed fit then places the body on the labels kept, the swaps crossed back. Flagged
labels beyond their marker's usual distance and swaps are proposed for review even under the threshold.

Usage
-----
::

    # every video of a FreeDLC project (each found by its source file's name)
    python scripts/body_model_refine.py --project /data/fdlc/thakorN-wl-tactgrid2 \\
        --tracking-root /data/source/video/thakorN --cameras /data/proc/tactile-gait/cameras \\
        --mass /data/tactilearena/annotations/mass.csv --out /data/proc/body-refine --round 1 --jobs 4
    bash /data/proc/body-refine/round1_import.sh          # then review in napari, save; next round
    # one session
    python scripts/body_model_refine.py --pose S.cam1-triplet.fdlc.parquet --camera S.camera.toml \\
        --labels …/labels.parquet --mass-g 400 --out /tmp/r --round 1
    # the body swept with its momentum
    python scripts/body_model_refine.py … --method sweeps
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

FRAME_RE = re.compile(r"(\d+)")


# ---------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------
def read_long(path) -> pd.DataFrame:
    """FreeDLC's long pose (frame, [individual,] bodypart, x, y[, likelihood]) → wide ``<m>_x/_y/_p``,
    one row per frame from 0."""
    d = pd.read_parquet(path)
    if "individual" in d and d.individual.nunique() > 1:
        d = d[d.individual == d.individual.iloc[0]]
    if "likelihood" not in d:
        d = d.assign(likelihood=1.0)
    n = int(d.frame.max()) + 1
    out = {"frame": np.arange(n)}
    for m, g in d.groupby("bodypart"):
        g = g.drop_duplicates("frame").set_index("frame").reindex(range(n))
        out[f"{m}_x"], out[f"{m}_y"], out[f"{m}_p"] = g.x.to_numpy(float), g.y.to_numpy(float), \
            g.likelihood.to_numpy(float)
    return pd.DataFrame(out)


def map_px(xy, space) -> np.ndarray:
    """Points (N, 2) by ``space``: a scale, or a 3 × 3 homography."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if np.ndim(space) == 0:
        return xy * float(space)
    q = np.c_[xy, np.ones(len(xy))] @ np.asarray(space, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(q[:, 2:] > 0, q[:, :2] / q[:, 2:], np.nan)


def inverse(space):
    return 1.0 / float(space) if np.ndim(space) == 0 else np.linalg.inv(np.asarray(space, float))


def runway_space(toml, track_width: int = 640, video_width: int = 1920) -> np.ndarray:
    """3 × 3: the tracking's pixels → the runway video's, from its ``.runway.toml`` (122mw). ``video_width``:
    the camera video's it was made from."""
    M = np.asarray(tomllib.loads(Path(toml).read_text())["output_to_video"], float)       # runway px → camera px
    k = video_width / track_width
    A = np.linalg.inv(M) @ np.diag([k, k, 1.0])
    c = A @ np.array([track_width / 2, track_width * 9 / 32, 1.0])        # positive in front of the camera
    return A / np.sign(c[2])


def video_space(v: dict, track_width: int = 640):
    """The tracking's pixels → a registered video's (:func:`project_videos`): a scale for a camera video, a
    homography for a ``.runway.mp4`` (122mw)."""
    if v.get("runway"):
        return runway_space(v["runway"], track_width)
    return (v["width"] or track_width) / track_width


def read_labels(path, scale=1.0) -> pd.DataFrame:
    """A FreeDLC video's ``labels.parquet`` (image, individual, bodypart, x, y) → frame, bodypart, x, y
    in the tracking's pixels (by ``scale``: a number or a homography, :func:`map_px`); unplaced markers
    dropped."""
    d = pd.read_parquet(path)
    d = d[np.isfinite(d.x) & np.isfinite(d.y)].copy()
    d["frame"] = [int(FRAME_RE.findall(Path(str(i)).stem)[-1]) for i in d.image]
    q = map_px(d[["x", "y"]].to_numpy(float), scale)
    d["x"], d["y"] = q[:, 0], q[:, 1]
    return d[["frame", "bodypart", "x", "y"]]


def merge(wide: pd.DataFrame, labels: pd.DataFrame | None) -> pd.DataFrame:
    """The tracking with the labels in place of its markers on their frames (likelihood 1); markers only
    labelled get columns of their own (NaN, likelihood 0, elsewhere)."""
    w = wide.copy()
    if labels is None or labels.empty:
        return w
    n = len(w)
    for m, g in labels.groupby("bodypart"):
        if f"{m}_x" not in w:
            w[f"{m}_x"], w[f"{m}_y"], w[f"{m}_p"] = np.nan, np.nan, 0.0
        f = g.frame.to_numpy()
        ok = f < n
        w.loc[f[ok], f"{m}_x"] = g.x.to_numpy()[ok]
        w.loc[f[ok], f"{m}_y"] = g.y.to_numpy()[ok]
        w.loc[f[ok], f"{m}_p"] = 1.0
    return w


def to_long(wide: pd.DataFrame, names, frames=None) -> pd.DataFrame:
    rows = []
    fr = wide.frame.to_numpy() if "frame" in wide else np.arange(len(wide))
    keep = np.ones(len(wide), bool) if frames is None else np.isin(fr, list(frames))
    for m in names:
        x, y = wide[f"{m}_x"].to_numpy(float), wide[f"{m}_y"].to_numpy(float)
        p = wide[f"{m}_p"].to_numpy(float) if f"{m}_p" in wide else np.ones(len(wide))
        ok = keep & np.isfinite(x) & np.isfinite(y)
        rows.append(pd.DataFrame({"frame": fr[ok], "individual": "single", "bodypart": m, "x": x[ok], "y": y[ok],
                                  "likelihood": p[ok]}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["frame", "individual", "bodypart", "x", "y", "likelihood"])
    return out.sort_values(["frame", "bodypart"]).reset_index(drop=True)


def spread_pick(frames: np.ndarray, score: np.ndarray, n: int) -> list[int]:
    """``n`` frames among ``frames``: split in time order into ``n`` runs of equal count, the
    highest-scoring of each (as ``fdlc extract --from-run`` spreads its picks)."""
    if n <= 0 or len(frames) == 0:
        return []
    order = np.argsort(frames)
    frames, score = frames[order], score[order]
    out = []
    for chunk in np.array_split(np.arange(len(frames)), min(n, len(frames))):
        if len(chunk):
            out.append(int(frames[chunk[np.argmax(score[chunk])]]))
    return out


def frame_list(frames) -> str:
    """120,450,900-910."""
    f = sorted(set(int(x) for x in frames))
    out, i = [], 0
    while i < len(f):
        j = i
        while j + 1 < len(f) and f[j + 1] == f[j] + 1:
            j += 1
        out.append(str(f[i]) if i == j else f"{f[i]}-{f[j]}")
        i = j + 1
    return ",".join(out)


# ---------------------------------------------------------------------------------------------
# a round
# ---------------------------------------------------------------------------------------------
def refine_session(pose, camera, out, *, stem=None, labels=None, label_scale=1.0, mass_g=None,
                   round_: int = 1, threshold_mm: float = 10.0, relative: float = 2.5, n_new: int = 20, fps: float = 30.0,
                   video_id: str | None = None, video_scale=1.0, project=None, method: str = "smooth",
                   progress=None) -> dict:
    """One round for one session (see the module's help). ``label_scale``: labels' pixels → the
    tracking's; ``video_scale``: the tracking's → the video's registered pixels (for the proposals);
    each a number or a homography (a runway video, 122mw); ``method``: the body by ``smooth`` (windowed fit) or ``sweeps`` (forwards and backwards with its
    momentum, :mod:`mufasa.biomech.sweeps`)."""
    from mufasa.biomech.smoother import smooth_pose3d
    from mufasa.biomech.sweeps import sweep_pose3d
    from mufasa.pose3d.camera import Camera
    from mufasa.pose3d.io import write_pose3d
    from mufasa.pose3d.mono import MonoConfig, load_pose2d, reconstruct_mono
    from mufasa.pose3d.rodent_model import LABELS
    t0 = time.time()
    say = progress or (lambda *_: None)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or Path(pose).name.split(".")[0]
    base = out / f"{stem}.r{round_}"
    cam = camera if isinstance(camera, Camera) else Camera.load(camera)
    wide = read_long(pose)
    lab = read_labels(labels, label_scale) if labels and Path(labels).exists() else None
    m = merge(wide, lab)
    names = [c[:-2] for c in m.columns if c.endswith("_x")]
    body_names = [k for k in LABELS if k in names]
    if len(body_names) < 8:
        raise ValueError(f"{stem}: only {len(body_names)} of the body's markers in the pose ({body_names})")
    labelled = set(lab.frame.unique()) if lab is not None else set()
    # 3-D on the body's markers
    say(f"{stem}: 3-D")
    df3, rep = reconstruct_mono(load_pose2d(m[[c for k in body_names for c in (f"{k}_x", f"{k}_y", f"{k}_p")]]),
                                cam, MonoConfig())
    p3 = Path(f"{base}.pose_3d.parquet")
    write_pose3d(df3, p3, {"fps": fps, "camera": cam.to_dict(), "method": "body_model_refine.py: single camera"})
    # the body
    say(f"{stem}: the body")
    bodyf = Path(f"{base}.body_3d.parquet")
    if method == "sweeps":
        summ = sweep_pose3d(p3, bodyf, fps=fps, camera=cam, mass_g=mass_g, progress=say)
    elif method == "smooth":
        summ = smooth_pose3d(p3, bodyf, fps=fps, mass_g=mass_g)
    else:
        raise ValueError(f"method {method!r}: smooth or sweeps")
    p3.unlink(missing_ok=True)
    body = pd.read_parquet(bodyf)
    used = summ["labels"]
    # back into the image
    n = min(len(m), len(body))
    proj = {k: cam.project(body[[f"{k}_x", f"{k}_y", f"{k}_z"]].to_numpy(float)[:n]) for k in used}
    px_mm = cam.focal / cam.height                       # at the floor
    frames = m.frame.to_numpy()[:n]
    is_lab = np.isin(frames, list(labelled))
    rows = []
    dist, thr_k = {}, {}
    for k in used:
        xy = m[[f"{k}_x", f"{k}_y"]].to_numpy(float)[:n]
        p = m[f"{k}_p"].to_numpy(float)[:n]
        d = np.linalg.norm(proj[k] - xy, axis=1)
        dist[k] = np.where(p >= 0.6, d, np.nan)              # only where the marker was placed with some confidence
        # each marker against its own usual distance from the body (a marker the body places
        # differently from the labeller, as back_V2, sits off it everywhere)
        base_d = dist[k][~is_lab] if np.isfinite(dist[k][~is_lab]).sum() >= 50 else dist[k]
        thr_k[k] = max(threshold_mm * px_mm, relative * float(np.nanmedian(base_d)) if np.isfinite(base_d).any() else 0.0)
    thr = float(np.median(list(thr_k.values())))
    for k in used:
        p = m[f"{k}_p"].to_numpy(float)[:n]
        flag = body[f"{k}_flag"].to_numpy(bool)[:n] if f"{k}_flag" in body else np.zeros(n, bool)
        mm = body[f"{k}_model_mm"].to_numpy(float)[:n] if f"{k}_model_mm" in body else np.full(n, np.nan)
        swap = body[f"{k}_swap"].to_numpy(bool)[:n] if f"{k}_swap" in body else np.zeros(n, bool)
        bad = np.isfinite(dist[k]) & (dist[k] > thr_k[k])
        if method == "sweeps":                  # its pair's swap; or the momentum rejects it, by more than
            usual = np.nanmedian(mm[~is_lab]) if np.isfinite(mm[~is_lab]).sum() >= 50 else np.nanmedian(mm)
            bad |= np.isfinite(dist[k]) & (swap | (flag & (mm > relative * usual)))     # its usual distance
        for i in np.flatnonzero(bad):
            rows.append((int(frames[i]), k, bool(is_lab[i]), round(float(dist[k][i]), 2),
                         round(float(dist[k][i] / px_mm), 1), round(float(mm[i]), 1), bool(flag[i]),
                         bool(swap[i]), round(float(p[i]), 3)))
    rv = pd.DataFrame(rows, columns=["frame", "marker", "labelled", "d_px", "d_mm_floor", "body_mm_3d", "flagged",
                                     "swap", "likelihood"]).sort_values(["frame", "marker"])
    rv.to_csv(f"{base}.review.csv", index=False)
    # proposals: in the video's registered pixels
    def prop(sel_frames, use_body) -> pd.DataFrame:
        recs = []
        for k in used:
            xy = m[[f"{k}_x", f"{k}_y"]].to_numpy(float)[:n]
            for f in sel_frames:
                i = int(f)
                if i >= n:
                    continue
                b = use_body(k, i)
                if b is None:
                    continue
                x, y = (proj[k][i] if b else xy[i])
                x, y = map_px([[x, y]], video_scale)[0]
                if np.isfinite(x) and np.isfinite(y):
                    recs.append((i, "single", k, x, y, 1.0 if not b else 0.9))
        return pd.DataFrame(recs, columns=["frame", "individual", "bodypart", "x", "y", "likelihood"])
    bad_set = {(int(r.frame), r.marker) for r in rv.itertuples()}
    rev_frames = sorted(int(f) for f in rv.loc[rv.labelled.astype(bool), "frame"].unique())   # (none: an empty table)
    rev = prop(rev_frames, lambda k, i: True if (int(frames[i]), k) in bad_set else None)
    score = np.zeros(n)
    for k in used:
        score += (np.nan_to_num(dist[k] > thr_k[k]).astype(float)
                  + np.nan_to_num(np.minimum(dist[k], 5 * thr_k[k]) / thr_k[k]) * 0.1)
    cand = np.flatnonzero(~is_lab & (score >= 1.0))
    new_frames = spread_pick(frames[cand], score[cand], n_new)
    new = prop(new_frames, lambda k, i: (int(frames[i]), k) in bad_set)
    rev.to_parquet(f"{base}.propose_review.fdlc.parquet", index=False)
    new.to_parquet(f"{base}.propose_new.fdlc.parquet", index=False)
    # the body in the image, the rest as labelled / tracked
    bw = m.iloc[:n].copy()
    for k in used:
        ok = np.isfinite(proj[k]).all(1)
        bw.loc[ok, f"{k}_x"], bw.loc[ok, f"{k}_y"] = proj[k][ok, 0], proj[k][ok, 1]
    bl = to_long(bw, names)
    bl[["x", "y"]] = map_px(bl[["x", "y"]].to_numpy(float), video_scale)
    bl.to_parquet(f"{base}.body.fdlc.parquet", index=False)
    # the summary and the figure
    per = {k: {"tracked_median_px": round(float(np.nanmedian(dist[k][~is_lab])), 2) if (~is_lab).any() else None,
               "labelled_median_px": round(float(np.nanmedian(dist[k][is_lab])), 2)
               if is_lab.any() and np.isfinite(dist[k][is_lab]).any() else None,
               "threshold_px": round(thr_k[k], 2),
               "tracked_disagree": round(float(np.nanmean(dist[k][~is_lab] > thr_k[k])), 4) if (~is_lab).any() else None,
               "labelled_disagree": int(np.nansum(dist[k][is_lab] > thr_k[k])) if is_lab.any() else 0}
           for k in used}
    s = {"session": stem, "round": round_, "frames": int(n), "labelled_frames": len(labelled),
         "threshold_px_median": round(float(thr), 2), "threshold_mm": threshold_mm, "relative": relative,
         "method": method, "size": summ["size"],
         **({k: summ[k] for k in ("rejected_fwd", "rejected_bwd", "swaps", "filled") if k in summ}),
         "mass_g": mass_g, "body_mm_median": summ["model_mm_median"], "flagged": summ["flagged"],
         "review": {"frames": len(rev_frames), "markers": int(len(rev))},
         "new": {"frames": len(new_frames), "markers": int(len(new)), "list": frame_list(new_frames)},
         "per_marker": per, "seconds": round(time.time() - t0, 1)}
    Path(f"{base}.summary.json").write_text(json.dumps(s, indent=1))
    figure(f"{base}.png", stem, round_, dist, is_lab, thr_k, frames, new_frames, rev_frames)
    s["commands"] = []
    if project and video_id:
        if rev_frames:
            s["commands"].append(f"fdlc import labels {base}.propose_review.fdlc.parquet -p {project} --video-id "
                                 f"{video_id} --frames {frame_list(rev_frames)} --propose")
        if new_frames:
            s["commands"].append(f"fdlc import labels {base}.propose_new.fdlc.parquet -p {project} --video-id "
                                 f"{video_id} --frames {frame_list(new_frames)} --propose")
    return s


def figure(path, stem, round_, dist, is_lab, thr_k, frames, new_frames, rev_frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(13, 8))
    ks = list(dist)
    thr = float(np.median(list(thr_k.values())))
    data_t = [np.clip(dist[k][~is_lab][np.isfinite(dist[k][~is_lab])], 0, 10 * thr) for k in ks]
    axs[0].boxplot(data_t, showfliers=False)
    if is_lab.any():
        for j, k in enumerate(ks, 1):
            v = dist[k][is_lab]
            v = v[np.isfinite(v)]
            axs[0].scatter(np.full(len(v), j) + 0.15, np.clip(v, 0, 10 * thr), s=8, c="m", alpha=0.6)
    axs[0].scatter(range(1, len(ks) + 1), [thr_k[k] for k in ks], marker="_", s=400, c="r")
    axs[0].set_xticks(range(1, len(ks) + 1))
    axs[0].set_xticklabels(ks, rotation=40, fontsize=8)
    axs[0].set(ylabel="distance from the body (px)",
               title=f"{stem}, round {round_}: tracked markers (boxes), labelled (magenta); each marker's threshold (red)")
    cnt = sum(np.nan_to_num(dist[k] > thr_k[k]).astype(int) for k in ks)
    axs[1].plot(frames, cnt, lw=0.6, c="0.3")
    axs[1].scatter(new_frames, np.full(len(new_frames), max(cnt.max(), 1) + 0.5), marker="v", c="C1",
                   label="new frames proposed")
    axs[1].scatter(rev_frames, np.full(len(rev_frames), max(cnt.max(), 1) + 1.0), marker="v", c="m",
                   label="labelled frames to review")
    axs[1].set(xlabel="frame", ylabel="markers off the body")
    axs[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _job(kw):
    try:
        return {"ok": True, **refine_session(**kw)}
    except Exception as e:  # noqa: BLE001 - one session's failure is reported, the rest go on
        return {"ok": False, "session": kw.get("stem"), "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------------------------
# a FreeDLC project's videos
# ---------------------------------------------------------------------------------------------
def project_videos(project) -> list[dict]:
    """The project's registered videos (``sources/videos/<kind>/*.toml``): id, kind, width, the
    session (the source file's name up to its first dot), its labels if any, and for a ``.runway.mp4``
    (``tactile_runway_video.py``) its ``.runway.toml`` beside it (122mw)."""
    project = Path(project)
    out = []
    for kind in ("original", "processed"):
        for t in sorted((project / "sources" / "videos" / kind).glob("*.toml")):
            v = tomllib.loads(t.read_text())
            src = Path(v.get("source_path", t.name))
            lab = project / "sources" / "annotations" / v["video_id"] / "labels.parquet"
            side = None
            if src.name.endswith(".runway.mp4"):
                side = src.with_suffix(".toml")
                if not side.exists():
                    raise FileNotFoundError(f"{side}: the runway video's mapping is not beside it")
            out.append({"video_id": v["video_id"], "kind": kind, "width": v.get("width"),
                        "session": src.name.split(".")[0], "labels": lab if lab.exists() else None,
                        "runway": side})
    return out


def one_per_session(videos: list[dict]) -> list[dict]:
    """One video per session: with labels before without, a runway video before a camera's (122mw)."""
    best: dict[str, dict] = {}
    for v in videos:
        b = best.get(v["session"])
        rank = lambda q: (q["labels"] is not None, q.get("runway") is not None)  # noqa: E731
        if b is None or rank(v) > rank(b):
            best[v["session"]] = v
    return list(best.values())


def find_tracking(root, stem: str):
    hits = sorted(h for h in Path(root).rglob(f"{stem}.cam*.fdlc.parquet") if ".paws." not in h.name and ".testes." not in h.name
                  and ".runway." not in h.name)
    return next((h for h in hits if "-triplet" in h.name), hits[0] if hits else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Usage"):])
    ap.add_argument("--project", help="a FreeDLC project: refine each of its registered videos")
    ap.add_argument("--tracking-root", help="with --project: find each session's tracking here")
    ap.add_argument("--cameras", help="with --project: a folder of <session>.camera.toml")
    ap.add_argument("--pose", help="one session's tracking (FreeDLC long .fdlc.parquet)")
    ap.add_argument("--camera", help="one session's camera.toml")
    ap.add_argument("--labels", help="one session's labels.parquet (FreeDLC)")
    ap.add_argument("--video-id", help="one session's registered video id (for the import commands)")
    ap.add_argument("--track-width", type=int, default=640, help="the tracking's pixel width (default 640)")
    ap.add_argument("--video-width", type=int, help="one session: the registered video's width (default: the "
                    "tracking's)")
    ap.add_argument("--mass", help="TactileArena's mass.csv: each rat's weight that day (its size)")
    ap.add_argument("--mass-g", type=float, help="one session: the rat's weight (g)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--threshold-mm", type=float, default=10.0, help="a marker this far from the body (at the "
                    "floor's scale) disagrees (default 10)")
    ap.add_argument("--relative", type=float, default=2.5, help="… or this many times the marker's own median "
                    "distance from the body, whichever is larger (default 2.5)")
    ap.add_argument("--new", type=int, default=20, help="new frames to propose per session (default 20)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--method", choices=("smooth", "sweeps"), default="smooth",
                    help="the body: smooth (a windowed fit) or sweeps (forwards and backwards with its momentum; "
                         "labels the momentum cannot reach either way, and left/right swaps, are proposed too)")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, results = [], []
    if a.project:
        if not (a.tracking_root and a.cameras):
            ap.error("--project needs --tracking-root and --cameras")
        import tactile_paws as TP
        for v in one_per_session(project_videos(a.project)):
            stem = v["session"]
            trk = find_tracking(a.tracking_root, stem)
            camf = Path(a.cameras) / f"{stem}.camera.toml"
            if trk is None or not camf.exists():
                results.append({"ok": False, "session": stem, "error": "no tracking" if trk is None else "no camera"})
                continue
            vs = video_space(v, a.track_width)
            mass = TP.body_weight(a.mass, stem.split("-")[-3], stem.split("-")[-2]) if a.mass else None
            jobs.append(dict(pose=trk, camera=camf, out=out, stem=stem, labels=v["labels"], label_scale=inverse(vs),
                             mass_g=mass if mass and np.isfinite(mass) else None, round_=a.round,
                             threshold_mm=a.threshold_mm, relative=a.relative, n_new=a.new, fps=a.fps, method=a.method,
                             video_id=v["video_id"],
                             video_scale=vs, project=a.project))
    else:
        if not (a.pose and a.camera):
            ap.error("--pose and --camera (one session), or --project")
        vs = (a.video_width or a.track_width) / a.track_width
        jobs.append(dict(pose=a.pose, camera=a.camera, out=out, labels=a.labels, label_scale=1 / vs,
                         mass_g=a.mass_g, round_=a.round, threshold_mm=a.threshold_mm, relative=a.relative,
                         n_new=a.new, fps=a.fps, method=a.method,
                         video_id=a.video_id, video_scale=vs, project=None))
    run = ProcessPoolExecutor(a.jobs).map if a.jobs > 1 and len(jobs) > 1 else map
    cmds = []
    for r in run(_job, jobs):
        results.append(r)
        if r["ok"]:
            print(f"{r['session']}: body {r['body_mm_median']} mm from the labels (median), size {r['size']}×; "
                  f"review {r['review']['markers']} markers on {r['review']['frames']} labelled frames, "
                  f"{r['new']['frames']} new frames; {r['seconds']} s")
            cmds += r["commands"]
        else:
            print(f"{r['session']}: failed: {r['error']}")
    sh = out / f"round{a.round}_import.sh"
    sh.write_text(f"#!/bin/sh\n# body_model_refine.py round {a.round}: stage the body's proposals in the FreeDLC "
                  "project\n" + "\n".join(cmds) + "\n")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("per_marker", "commands")} for r in results]).to_csv(
        out / f"round{a.round}_sessions.csv", index=False)
    n_ok = sum(r["ok"] for r in results)
    print(f"{n_ok} done, {len(results) - n_ok} not; the imports: {sh}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
