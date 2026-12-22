#!/usr/bin/env python3
"""The body, the testes and the paws as markers on the runway videos, to correct the paws there (122mw).

A runway video (``tactile_runway_video.py``) is the camera's view warped onto the floor with the pressure
drawn on it. The same warp takes any marker from the tracking's pixels to its own place in that video:
the body's markers land on the body as the video shows it, a paw on its own pressure.

Per runway video it reads, beside it or under ``--tracking-root``:

* the tracking (``<stem>.camN-triplet.fdlc.parquet``): the body and the head;
* ``….testes.fdlc.parquet`` (``estimate_testes.py``), if there;
* ``….paws.fdlc.parquet`` and ``<stem>.camN.paws.parquet`` (``tactile_paws.py``): each paw on the floor,
  its likelihood here how sure its footfall's label is;

and writes ``<stem>.camN.runway.fdlc.parquet``: all of them, every frame, in the runway video's pixels.

With ``--project`` (a FreeDLC project with the runway videos registered) it also picks ``--count`` frames per
video, spread over the session, each the one of its stretch with the most doubtful paws, and writes
``runway_import.sh``: the ``fdlc import labels … --propose`` commands. Frames already labelled are left out.
Accept or move the markers in napari and save.

``estimate_testes.py`` and ``body_model_refine.py`` read labels made on runway videos, and write their
proposals for them, through the same warp. A runway video keeps its ``.runway.toml`` beside it.

Usage
-----
::

    python scripts/tactile_runway_labels.py /data/source/video/thakorN --project /data/fdlc/PROJECT --count 20
    sh runway_import.sh
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tactile_paws as TP  # noqa: E402
from body_model_refine import frame_list, map_px, project_videos, runway_space, spread_pick  # noqa: E402

COLS = ["frame", "individual", "bodypart", "x", "y", "likelihood"]


def session_files(toml: Path, root=None) -> dict:
    """The runway video's tracking (``-triplet`` first), testes, paw markers and footfalls."""
    d = tomllib.loads(toml.read_text())
    base = f"{d['session']}.cam{d['camera']}"
    where = [toml.parent] + ([Path(root)] if root else [])

    def find(pattern, drop=()):
        for w in where:
            hits = sorted(h for h in w.rglob(pattern) if not any(x in h.name for x in drop))
            if hits:
                return next((h for h in hits if "-triplet" in h.name), hits[0])
        return None
    return {"meta": d, "base": base,
            "tracking": find(f"{base}*.fdlc.parquet", (".paws.", ".testes.", ".runway.")),
            "testes": find(f"{base}*.testes.fdlc.parquet"), "paws": find(f"{base}*.paws.fdlc.parquet"),
            "footfalls": find(f"{base}.paws.parquet")}


def paw_confidence(paws: pd.DataFrame, contacts: pd.DataFrame, cam_t: np.ndarray) -> np.ndarray:
    """Each paw marker's footfall's confidence (the contact of that paw on the floor at that frame; the
    nearest in time where the frame falls just outside it)."""
    out = np.full(len(paws), np.nan)
    t = cam_t[np.clip(paws.frame.to_numpy(int), 0, len(cam_t) - 1)]
    for p in TP.PAWS:
        i = np.flatnonzero((paws.bodypart == f"paw_{p}").to_numpy())
        c = contacts[contacts.paw == p]
        if not len(i) or not len(c):
            continue
        on, off = c.t_on.to_numpy()[None], c.t_off.to_numpy()[None]
        gap = np.maximum(np.maximum(on - t[i, None], t[i, None] - off), 0.0)
        far = np.hypot(c.x.to_numpy()[None] - paws.x.to_numpy()[i, None], c.y.to_numpy()[None] - paws.y.to_numpy()[i, None])
        out[i] = c.confidence.to_numpy()[np.argmin(gap * 1e6 + far, 1)]     # two at once: the nearer
    return out


def runway_markers(toml, *, root=None, track_width: int = 640, video_width: int = 1920,
                   min_likelihood: float = 0.3) -> tuple[pd.DataFrame, dict]:
    """Every marker of the session in the runway video's pixels (FreeDLC's long layout), and what it was
    made from. Body markers the tracking puts below ``min_likelihood`` are left out (to be placed by hand);
    the paws all stay."""
    toml = Path(toml)
    f = session_files(toml, root)
    if f["tracking"] is None:
        raise FileNotFoundError(f"{f['base']}: no tracking (.fdlc.parquet) beside the runway video"
                                + ("" if root else "; give --tracking-root"))
    parts = [pd.read_parquet(f["tracking"])]
    if f["testes"] is not None and not (parts[0].bodypart == "testes").any():
        parts.append(pd.read_parquet(f["testes"]))
    if f["paws"] is not None:
        p = pd.read_parquet(f["paws"])
        if f["footfalls"] is not None and len(p):
            c, info = TP.read_paws(f["footfalls"])
            tac = next((x for x in (f["meta"]["tactile"], info.get("tactile", "")) if x and Path(x).is_file()), None)
            if tac:
                cams = TP.load_tactile_meta(tac)["cameras"][str(f["meta"]["camera"])]
                k = paw_confidence(p, c, np.asarray(cams["frame_timestamps"], float))
                p = p.assign(likelihood=np.where(np.isfinite(k), k, 1.0))
        parts.append(p)
    d = pd.concat([x.assign(individual="single")[COLS] for x in parts if len(x)], ignore_index=True)
    d = d[d.bodypart.str.startswith("paw_") | (d.likelihood >= min_likelihood)].copy()
    q = map_px(d[["x", "y"]].to_numpy(float), runway_space(toml, track_width, video_width))
    d["x"], d["y"] = q[:, 0], q[:, 1]
    d = d[np.isfinite(d.x) & np.isfinite(d.y) & (d.frame < int(f["meta"]["frames"]))]
    return d.sort_values(["frame", "bodypart"]).reset_index(drop=True), f


def pick_frames(d: pd.DataFrame, n: int, labelled=(), min_body: float = 0.6) -> list[int]:
    """``n`` frames spread over those with a paw down and the body tracked, each the one of its stretch
    with the most doubt about its paws (the sum of 1 − confidence, a little for each paw down)."""
    paw = d.bodypart.str.startswith("paw_")
    s = (1.05 - d.likelihood[paw]).groupby(d.frame[paw]).sum()
    body = d.likelihood[~paw].groupby(d.frame[~paw]).median()
    s = s[s.index.isin(body.index[body >= min_body]) & ~s.index.isin(list(labelled))]
    return spread_pick(s.index.to_numpy(int), s.to_numpy(float), n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Usage"):])
    ap.add_argument("videos", nargs="+", help="runway videos, their .runway.toml, or folders of them")
    ap.add_argument("--tracking-root", help="find the tracking, testes and paws here if not beside the runway video")
    ap.add_argument("--project", help="the FreeDLC project with the runway videos: pick frames, write runway_import.sh")
    ap.add_argument("--count", type=int, default=20, help="frames to propose per video (default 20)")
    ap.add_argument("--out", help="write here (default: beside each runway video; runway_import.sh in the current folder)")
    ap.add_argument("--track-width", type=int, default=640, help="the tracking's pixel width (default 640)")
    ap.add_argument("--video-width", type=int, default=1920, help="the camera video's the runway video was made from")
    ap.add_argument("--min-likelihood", type=float, default=0.3, help="leave out body markers the tracking is less sure "
                    "of than this (default 0.3); the paws all stay")
    a = ap.parse_args(argv)
    tomls = []
    for v in a.videos:
        p = Path(v)
        tomls += sorted(p.rglob("*.runway.toml")) if p.is_dir() else [p.with_suffix(".toml")]
    if not tomls:
        print("no .runway.toml files found (tactile_runway_video.py writes them)", file=sys.stderr)
        return 2
    reg = {}
    if a.project:
        # by the camera too: a session can have two runway videos
        reg = {Path(v["runway"]).name: v for v in project_videos(a.project) if v["runway"]}
    cmds, bad, unregistered = [], 0, 0
    for t in tomls:
        try:
            d, f = runway_markers(t, root=a.tracking_root, track_width=a.track_width, video_width=a.video_width,
                                  min_likelihood=a.min_likelihood)
        except (OSError, KeyError, ValueError) as e:
            print(f"{t.name}: failed: {e}", file=sys.stderr)
            bad += 1
            continue
        out = Path(a.out) if a.out else t.parent
        out.mkdir(parents=True, exist_ok=True)
        dest = (out / t.name.replace(".runway.toml", ".runway.fdlc.parquet")).resolve()
        d.to_parquet(dest, index=False)
        paws = d[d.bodypart.str.startswith("paw_")]
        line = (f"{f['base']}: {d.bodypart.nunique()} markers, {d.frame.nunique()} frames"
                + ("" if f["testes"] is not None or (d.bodypart == "testes").any() else "; no testes (estimate_testes.py)")
                + (f"; a paw down in {paws.frame.nunique()}" if len(paws) else "; no paws (tactile_paws.py)"))
        v = reg.get(t.name)
        if a.project and v is None:
            unregistered += 1
            line += "; not in the project"
        elif v is not None:
            done = set()
            if v["labels"] is not None:
                from body_model_refine import read_labels
                done = set(read_labels(v["labels"]).frame)
            fr = pick_frames(d, a.count, done)
            if fr:
                cmds.append(f"fdlc import labels '{dest}' -p '{Path(a.project).resolve()}' --video-id {v['video_id']} "
                            f"--frames {frame_list(fr)} --propose")
            line += f"; {len(fr)} frames to correct"
        print(line)
    if a.project:
        sh = (Path(a.out) if a.out else Path(".")) / "runway_import.sh"
        sh.write_text("#!/bin/sh\n# tactile_runway_labels.py: every marker on the runway videos, to correct in napari\n"
                      + "\n".join(cmds) + "\n")
        print(f"the imports: {sh} ({len(cmds)} videos)")
        if unregistered:
            print(f"{unregistered} runway video(s) not in the project: fdlc add-video adds them", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
