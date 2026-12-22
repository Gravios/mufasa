#!/usr/bin/env python3
"""The testes in every frame, estimated from the hips and the tail's base: proposals to correct, and a
marker for ``tactile_paws.py`` (122mq).

A pose model of the 15-marker rig does not track the testes, and labelling them in every frame is not
practical. Seen from above they sit on the midline behind the hips, toward the tail's base, and move
with the pelvis. So in each frame::

    testes = hips' midpoint + f · (tail_V6 − hips' midpoint) + g · |tail_V6 − hips' midpoint| · left

``left`` is the unit vector to the animal's left (the hip_right → hip_left side). ``f`` and ``g`` are
fitted from the testes labelled so far in a FreeDLC project (``--project``; the median over the
labelled frames, per session where it has ``--min-labels`` or more, else pooled over the sessions);
with none, ``--f`` (0.5) and ``--g`` (0).

Per session it writes:

* ``<tracking>.testes.fdlc.parquet`` beside the tracking (or in ``--out``): the estimate in every frame,
  FreeDLC's long layout, the likelihood the least of its three markers' × 0.9. ``tactile_paws.py``
  uses it for the session when its tracking has no ``testes`` marker;
* with ``--project``: ``<stem>.testes.propose.fdlc.parquet``, the estimate on the labelled frames that
  have no testes yet, in the video's pixels, and ``testes_import.sh``: the ``fdlc import labels …
  --frames … --propose`` commands. Accepting them in napari and moving the ones that are off gives
  ``f`` and ``g`` the next time this runs.

``testes_fit.csv`` lists each session's ``f``, ``g``, where they came from (its labels, the pool, the
default) and how far the labels sit from the estimate (px).

Usage
-----
::

    python scripts/estimate_testes.py /data/source/video/thakorN --project /data/fdlc/thakorN-wl-tactgrid2
    bash testes_import.sh          # then napari: accept, move the ones that are off, save; run it again
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TRACKING_RE = re.compile(r"^(?P<stem>[^.]+)\.cam\d+[^.]*\.fdlc\.parquet$")     # not .paws./.testes. files
NAME = "testes"


def frame_axes(w: pd.DataFrame, hl="hip_left", hr="hip_right", tail="tail_V6"):
    """Per frame: the hips' midpoint, the vector to the tail's base, its length, the unit vector to the
    animal's left, and the least likelihood of the three markers."""
    H = (w[[f"{hl}_x", f"{hl}_y"]].to_numpy(float) + w[[f"{hr}_x", f"{hr}_y"]].to_numpy(float)) / 2
    U = w[[f"{tail}_x", f"{tail}_y"]].to_numpy(float) - H
    ln = np.linalg.norm(U, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = U / ln[:, None]
    n = np.c_[-u[:, 1], u[:, 0]]
    side = np.sign(np.einsum("ij,ij->i", w[[f"{hl}_x", f"{hl}_y"]].to_numpy(float) - H, n))
    n = n * np.where(side == 0, 1.0, side)[:, None]                      # toward hip_left: the animal's left
    lk = np.minimum.reduce([w[f"{m}_p"].to_numpy(float) for m in (hl, hr, tail)])
    return H, U, ln, n, lk


def fit_offsets(H, U, ln, n, xy) -> tuple[np.ndarray, np.ndarray]:
    """Each labelled testes' (f, g): along hips → tail base (fraction), across (in its length)."""
    rel = xy - H
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.einsum("ij,ij->i", rel, U) / ln ** 2
        g = np.einsum("ij,ij->i", rel, n) / ln
    return f, g


def estimate(H, U, ln, n, f: float, g: float) -> np.ndarray:
    return H + f * U + g * ln[:, None] * n


def read_wide(path) -> pd.DataFrame:
    sys.path.insert(0, str(HERE))
    from body_model_refine import read_long
    return read_long(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Usage"):])
    ap.add_argument("tracking", nargs="+", help="tracking files (<stem>.camN….fdlc.parquet) or folders of them")
    ap.add_argument("--project", help="a FreeDLC project: fit from its testes labels, propose on its labelled frames")
    ap.add_argument("--out", help="write here instead of beside each tracking file")
    ap.add_argument("--f", type=float, default=0.5, help="without labels: the fraction from the hips toward tail_V6")
    ap.add_argument("--g", type=float, default=0.0, help="without labels: across, to the left, in that length")
    ap.add_argument("--min-labels", type=int, default=5, help="a session's own labels fit it from this many")
    ap.add_argument("--track-width", type=int, default=640)
    ap.add_argument("--hip-left", default="hip_left")
    ap.add_argument("--hip-right", default="hip_right")
    ap.add_argument("--tail", default="tail_V6")
    a = ap.parse_args(argv)
    files = []
    for t in a.tracking:
        p = Path(t)
        files += sorted(f for f in p.rglob("*.fdlc.parquet") if TRACKING_RE.match(f.name)) if p.is_dir() else [p]
    # prefer a session's -triplet tracking when it has several
    by_stem: dict[str, Path] = {}
    for f in files:
        m = TRACKING_RE.match(f.name)
        stem = m["stem"] if m else f.name.split(".")[0]
        if stem not in by_stem or "-triplet" in f.name:
            by_stem[stem] = f
    if not by_stem:
        print("no tracking files found", file=sys.stderr)
        return 2
    videos = {}
    if a.project:
        from body_model_refine import inverse, map_px, one_per_session, project_videos, read_labels, video_space
        for v in one_per_session(project_videos(a.project)):
            videos[v["session"]] = v
    # 1. the labels: each labelled testes' offsets
    geo, offs = {}, []
    for stem, f in by_stem.items():
        w = read_wide(f)
        geo[stem] = (w, frame_axes(w, a.hip_left, a.hip_right, a.tail))
        v = videos.get(stem)
        if v and v["labels"] is not None:
            vs = video_space(v, a.track_width)
            lab = read_labels(v["labels"], inverse(vs))
            te = lab[lab.bodypart == NAME]
            te = te[te.frame < len(w)]
            if len(te):
                H, U, ln, n, _ = geo[stem][1]
                i = te.frame.to_numpy()
                fo, go = fit_offsets(H[i], U[i], ln[i], n[i], te[["x", "y"]].to_numpy(float))
                ok = np.isfinite(fo) & np.isfinite(go)
                offs.append(pd.DataFrame({"session": stem, "frame": i[ok], "f": fo[ok], "g": go[ok]}))
    labs = pd.concat(offs, ignore_index=True) if offs else pd.DataFrame(columns=["session", "frame", "f", "g"])
    pool = (float(labs.f.median()), float(labs.g.median())) if len(labs) >= a.min_labels else None
    # 2. the estimate, per session
    rows, cmds = [], []
    for stem, f in by_stem.items():
        w, (H, U, ln, n, lk) = geo[stem]
        mine = labs[labs.session == stem]
        if len(mine) >= a.min_labels:
            fs, gs, src = float(mine.f.median()), float(mine.g.median()), f"its {len(mine)} labels"
        elif pool:
            fs, gs, src = pool[0], pool[1], f"pooled, {len(labs)} labels"
        else:
            fs, gs, src = a.f, a.g, "default"
        est = estimate(H, U, ln, n, fs, gs)
        resid = np.nan
        if len(mine):
            i = mine.frame.to_numpy()
            lab_xy = H[i] + mine.f.to_numpy()[:, None] * U[i] + (mine.g.to_numpy() * ln[i])[:, None] * n[i]
            resid = float(np.nanmedian(np.linalg.norm(est[i] - lab_xy, axis=1)))
        ok = np.isfinite(est).all(1)
        out_dir = Path(a.out) if a.out else f.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / (f.name[: -len(".fdlc.parquet")] + f".{NAME}.fdlc.parquet")
        frames = w.frame.to_numpy()
        pd.DataFrame({"frame": frames[ok], "individual": "single", "bodypart": NAME, "x": est[ok, 0],
                      "y": est[ok, 1], "likelihood": np.clip(0.9 * lk[ok], 0, 1)}).to_parquet(dest, index=False)
        n_prop = 0
        v = videos.get(stem)
        if v and v["labels"] is not None:
            vs = video_space(v, a.track_width)
            lab = read_labels(v["labels"], inverse(vs))
            have = set(lab[lab.bodypart == NAME].frame)
            fr = sorted(set(lab.frame) - have)
            fr = [x for x in fr if x < len(est) and ok[x]]
            if fr:
                pp = Path(a.out or f.parent) / f"{stem}.{NAME}.propose.fdlc.parquet"
                q = map_px(est[fr], vs)
                pd.DataFrame({"frame": fr, "individual": "single", "bodypart": NAME, "x": q[:, 0],
                              "y": q[:, 1], "likelihood": 0.5}).to_parquet(pp, index=False)
                from body_model_refine import frame_list
                cmds.append(f"fdlc import labels {pp} -p {a.project} --video-id {v['video_id']} "
                            f"--frames {frame_list(fr)} --propose")
                n_prop = len(fr)
        rows.append({"session": stem, "f": round(fs, 3), "g": round(gs, 3), "from": src, "labels": int(len(mine)),
                     "labels_off_px_median": round(resid, 1) if np.isfinite(resid) else None,
                     "frames": int(ok.sum()), "proposed": n_prop, "out": str(dest)})
        print(f"{stem}: f {fs:.2f}, g {gs:+.2f} ({src}); {int(ok.sum())} frames -> {dest.name}"
              + (f"; {n_prop} labelled frames to place it on" if n_prop else ""))
    where = Path(a.out) if a.out else Path(".")
    pd.DataFrame(rows).to_csv(where / "testes_fit.csv", index=False)
    if cmds:
        (where / "testes_import.sh").write_text("#!/bin/sh\n# estimate_testes.py: the testes on the labelled frames, "
                                                "to accept or move in napari\n" + "\n".join(cmds) + "\n")
        print(f"the imports: {where / 'testes_import.sh'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
