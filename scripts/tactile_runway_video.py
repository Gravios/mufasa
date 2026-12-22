#!/usr/bin/env python3
"""The TactileArena runway seen from straight above, with its pressure: a video to label footfalls on (122ml).

For each session it writes ``<stem>.camN.runway.mp4``: the camera's view warped onto the runway
through the floor's homography, so the floor is to scale and square to the frame, with the pressed
taxels drawn over it. One output frame per video frame (same count, same rate), so a frame number
here is the same moment as in the camera video and in its tracking. Beside it,
``<stem>.camN.runway.toml`` says how its pixels map to taxels and millimetres.

What it shows
-------------
* **The floor**, rectified: the runway's 64 × 256 taxels at ``--px-per-taxel`` pixels each
  (default 4: 2 px per mm), with ``--margin`` taxels around the plates (default 16, 32 mm) so a
  paw just off them is still seen. Only the floor is true to scale: what stands above it (the
  back, the head, the walls) is displaced outward from the point below the camera, as in the
  camera. A paw on the plates sits on its own pressure.
* **The pressure**: each taxel above threshold, coloured by its value on a log scale (inferno,
  threshold → 4095), the most each taxel reached during the frame (the plates run at ~850 Hz, a
  frame lasts ~33 ms, so a brief touch is not lost between frames).
* The plates' outline and the four boards' seams; the time and frame number in the margin.

The view is turned to match the camera's (the runway's first column on the side where the
camera sees it), unless ``--runway-up``: then the first column is on the left and the first row at
the top, as the runway's own coordinates.

Pixels to the runway (written in the ``.toml``)::

    col = (u + 0.5) / px_per_taxel - 0.5 - margin       # u, v: pixel, from the top-left
    row = (v + 0.5) / px_per_taxel - 0.5 - margin
    if turned: col = 255 - col; row = 63 - row
    mm along = col * 2, mm across = row * 2

:func:`runway_px_to_taxel` does it.

The floor's homography
----------------------
TactileArena's per-recording ``*_homography.mat`` (``--homography``, or ``--annotations`` /
``--homography-dir`` to find each session's), or the floor mapping a ``tactile_paws.py`` run
stored in its ``.paws.parquet`` (``--from-paws``: its ``floor`` H, in tracking pixels, scaled by
the video's width over ``--track-width``).

Usage
-----
::

    # one session
    python scripts/tactile_runway_video.py TACTILE.tactile-grid.parquet --video-root /data/source/video \\
        --annotations /data/tactilearena/annotations
    # every session under a folder
    python scripts/tactile_runway_video.py /data/source/tactile-grid/thakorN --video-root /data/source/video \\
        --annotations /data/tactilearena/annotations --workers 2

To label on it with FreeDLC / napari-freedlc, register the ``.runway.mp4`` in a project whose
markers are the paws (``paw_LF paw_RF paw_LH paw_RH``) and extract the frames to label.
``tactile_runway_labels.py`` puts the body's, the testes' and the paws' markers on it (122mw).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tactile_paws as TP  # noqa: E402

ROWS, COLS = TP.ROWS, TP.COLS


def runway_px_to_taxel(u, v, px_per_taxel: float, margin: float, turned: bool) -> tuple[np.ndarray, np.ndarray]:
    """A runway video's pixel (``u`` right, ``v`` down, from the top-left) → runway (column, row) taxels."""
    col = (np.asarray(u, float) + 0.5) / px_per_taxel - 0.5 - margin
    row = (np.asarray(v, float) + 0.5) / px_per_taxel - 0.5 - margin
    if turned:
        col, row = (COLS - 1) - col, (ROWS - 1) - row
    return col, row


def output_to_runway(px_per_taxel: float, margin: float, turned: bool) -> np.ndarray:
    """3 × 3: output pixel (u, v, 1) → runway (column, row, 1)."""
    s = 1.0 / px_per_taxel
    o = 0.5 * s - 0.5 - margin
    S = np.array([[s, 0, o], [0, s, o], [0, 0, 1.0]])
    if turned:
        S = np.array([[-1, 0, COLS - 1], [0, -1, ROWS - 1], [0, 0, 1.0]]) @ S
    return S


def camera_turned(H: np.ndarray) -> bool:
    """Does the runway's column axis run right-to-left in the camera (TactileArena's rig: yes)?"""
    q = TP.apply_h(H, np.array([[0.0, ROWS / 2], [COLS - 1.0, ROWS / 2]]))
    return bool(q[1, 0] < q[0, 0])


def pressure_lut(threshold: int) -> np.ndarray:
    """Taxel value 0…4095 → BGR (inferno on a log scale from the threshold up; black below)."""
    import cv2
    v = np.arange(4096, dtype=float)
    t = np.clip(np.log(np.maximum(v, 1) / threshold) / np.log(4095.0 / threshold), 0, 1)
    idx = np.round(55 + 200 * t).astype(np.uint8)              # skip inferno's near-black start
    cmap = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_INFERNO).reshape(256, 3)
    out = cmap[idx]
    out[v < threshold] = 0
    return out


def frame_window(rw: TP.Runway, t0: float, t1: float) -> np.ndarray:
    """The most each taxel reached between ``t0`` and ``t1`` (s)."""
    b0 = max(0, int(np.floor(t0 / rw.dt)))
    b1 = min(rw.n_bins - 1, max(b0, int(np.ceil(t1 / rw.dt)) - 1))
    a, z = rw.starts[b0], rw.starts[b1 + 1]
    img = np.zeros(ROWS * COLS, np.int64)
    np.maximum.at(img, rw.flat[a:z], rw.val[a:z])
    return img.reshape(ROWS, COLS)


def render_session(tactile, video, homography, out=None, *, px_per_taxel: int = 4, margin: int = 16,
                   runway_up: bool = False, video_size=(1920, 1080), track_width: int = 640,
                   alpha: float = 0.8, crf: int = 18, max_frames: int | None = None) -> dict:
    import cv2
    t_start = time.time()
    tactile, video = Path(tactile), Path(video)
    df, meta = TP.load_tactile(tactile)
    cap = cv2.VideoCapture(str(video))
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stem, cam = TP.parse_tracking_name(video)
    cams = meta.get("cameras", {})
    if str(cam) not in cams:
        raise RuntimeError(f"camera {cam} has no timestamps in {tactile.name}")
    cam_t = np.asarray(cams[str(cam)]["frame_timestamps"], float)
    # the floor: runway taxels → this video's pixels
    if isinstance(homography, np.ndarray):
        H, h_src = homography, "given matrix (video pixels)"
    elif str(homography).endswith(".paws.parquet"):
        info = TP.read_paws(homography)[1]
        H = np.diag([vw / track_width, vw / track_width, 1.0]) @ np.asarray(info["floor"]["H"], float)
        h_src = f"{homography} (floor, x {vw / track_width:g})"
    else:
        H = TP.load_homography(homography, video_size=(vw, vh), track_width=vw)
        h_src = str(homography)
    turned = camera_turned(H) and not runway_up
    S = output_to_runway(px_per_taxel, margin, turned)
    M = H @ S                                                   # output pixel → video pixel
    W, Hh = (COLS + 2 * margin) * px_per_taxel, (ROWS + 2 * margin) * px_per_taxel
    rw = TP.Runway(df, meta)
    thr = int(meta.get("threshold", 700))
    lut = pressure_lut(thr)
    # the plates' outline and seams, drawn once
    deco = np.zeros((Hh, W, 3), np.uint8)
    mask = np.zeros((Hh, W), np.uint8)
    p0, p1 = margin * px_per_taxel, (margin + COLS) * px_per_taxel - 1
    q0, q1 = margin * px_per_taxel, (margin + ROWS) * px_per_taxel - 1
    cv2.rectangle(deco, (p0, q0), (p1, q1), (200, 200, 0), 1)
    cv2.rectangle(mask, (p0, q0), (p1, q1), 255, 1)
    for k in range(1, 4):
        x = p0 + k * 64 * px_per_taxel
        cv2.line(deco, (x, q0), (x, q1), (120, 120, 0), 1)
        cv2.line(mask, (x, q0), (x, q1), 255, 1)
    out_dir = Path(out) if out else video.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"{stem}.cam{cam}"
    out_mp4 = out_dir / f"{base}.runway.mp4"
    n = min(n_video, len(cam_t)) if n_video else len(cam_t)
    if max_frames:
        n = min(n, max_frames)
    half = 0.5 * np.median(np.diff(cam_t)) if len(cam_t) > 1 else 0.5 / fps
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{Hh}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset",
                             "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             str(out_mp4)], stdin=subprocess.PIPE)
    written = 0
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        floor = cv2.warpPerspective(img, M, (W, Hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT)
        t = cam_t[f]
        P = frame_window(rw, t - half, t + half)
        pad = np.zeros((ROWS + 2 * margin, COLS + 2 * margin), np.int64)
        pad[margin:margin + ROWS, margin:margin + COLS] = P
        if turned:
            pad = pad[::-1, ::-1]
        big = np.repeat(np.repeat(np.clip(pad, 0, 4095), px_per_taxel, 0), px_per_taxel, 1)
        on = big >= thr
        if on.any():
            col = lut[big[on]]
            floor[on] = (alpha * col + (1 - alpha) * floor[on]).astype(np.uint8)
        floor[mask > 0] = deco[mask > 0]
        if margin * px_per_taxel >= 24:                         # the time, in the margin above the plates
            for colr, th in (((0, 0, 0), 3), ((230, 230, 230), 1)):
                cv2.putText(floor, f"{t:7.3f} s   frame {f}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colr, th,
                            cv2.LINE_AA)
        proc.stdin.write(floor.tobytes())
        written += 1
    proc.stdin.close()
    proc.wait()
    cap.release()
    side = out_dir / f"{base}.runway.toml"
    side.write_text(
        "# tactile_runway_video.py (122ml): the runway seen from above, with its pressure\n"
        f'session = "{stem}"\ncamera = {cam}\nvideo = "{video}"\ntactile = "{tactile}"\nhomography = "{h_src}"\n'
        f"frames = {written}\nfps = {fps:g}\n"
        "# a frame's time on the plates' clock is the tactile file's cameras.<camera>.frame_timestamps[frame]\n"
        f"px_per_taxel = {px_per_taxel}\nmargin_taxels = {margin}\nturned = {str(turned).lower()}\n"
        f"pitch_mm = {TP.PITCH_MM}\nrows = {ROWS}\ncols = {COLS}\n"
        "# col = (u + 0.5) / px_per_taxel - 0.5 - margin_taxels; row = (v + 0.5) / px_per_taxel - 0.5 - margin_taxels\n"
        "# turned: col = cols - 1 - col, row = rows - 1 - row; mm = taxel * pitch_mm\n"
        f"output_to_video = {np.round(M, 9).tolist()}"
        "   # 3x3: output pixel (u, v, 1) -> video pixel\n")
    return {"session": stem, "status": "ok", "frames": written, "turned": turned, "out": str(out_mp4),
            "seconds": round(time.time() - t_start, 1)}


def _job(kw):
    try:
        return render_session(**kw)
    except Exception as e:  # one bad session doesn't stop the rest
        return {"session": Path(kw["tactile"]).name.split(".")[0], "status": f"failed: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Usage"):])
    ap.add_argument("tactile", nargs="+", help="tactile-grid parquets, or folders of them")
    ap.add_argument("--video", help="the session's camera video (one session)")
    ap.add_argument("--video-root", help="find each session's <stem>.camN.mp4 under here")
    ap.add_argument("--camera", type=int, help="which camera's video (default: the one found, camera 1 first)")
    ap.add_argument("--homography", help="the floor's homography for one session (TactileArena .mat, .npy, .json)")
    ap.add_argument("--homography-dir", help="TactileArena's annotations/homographies/")
    ap.add_argument("--annotations", help="TactileArena's annotations/ (its homographies/)")
    ap.add_argument("--from-paws", help="a tactile_paws.py .paws.parquet (one session), or a folder to find each "
                    "session's: use its floor mapping")
    ap.add_argument("--track-width", type=int, default=640, help="with --from-paws: the tracking's width (default 640)")
    ap.add_argument("--px-per-taxel", type=int, default=4, help="pixels per 2 mm taxel (default 4)")
    ap.add_argument("--margin", type=int, default=16, help="taxels shown around the plates (default 16)")
    ap.add_argument("--runway-up", action="store_true", help="runway coordinates (first column left) instead of "
                    "turned to match the camera")
    ap.add_argument("--alpha", type=float, default=0.8, help="opacity of the pressure (default 0.8)")
    ap.add_argument("--out", help="write here instead of beside each video")
    ap.add_argument("--max-frames", type=int, help="only the first N frames (a quick look)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    files: list[Path] = []
    for t in a.tactile:
        p = Path(t)
        files += sorted(p.rglob("*.tactile-grid.parquet")) if p.is_dir() else [p]
    if not files:
        print("no tactile-grid files found", file=sys.stderr)
        return 2
    if (a.video or a.homography) and len(files) > 1:
        ap.error("--video/--homography name one session's files; for several, use --video-root/--annotations")
    hdir = a.homography_dir or (Path(a.annotations) / "homographies" if a.annotations else None)
    jobs, results = [], []
    for tac in files:
        stem = tac.name.split(".")[0]
        meta = TP.load_tactile_meta(tac)
        cams = [int(c) for c in meta.get("cameras", {})] or [1]
        order = [a.camera] if a.camera is not None else sorted(cams, key=lambda c: (c != 1, c))
        vid, cam = (Path(a.video), order[0]) if a.video else (None, None)
        if vid is None:
            for c in order:
                vid = TP.find_partner(a.video_root, stem, f".cam{c}.mp4")
                if vid is not None:
                    cam = c
                    break
        if vid is None:
            results.append({"session": stem, "status": "skipped: no video found"})
            print(f"{stem}: {results[-1]['status']}")
            continue
        out_dir = Path(a.out) if a.out else vid.parent
        if not a.overwrite and (out_dir / f"{stem}.cam{cam}.runway.mp4").exists():
            results.append({"session": stem, "status": "skipped (exists)"})
            print(f"{stem}: skipped (exists)")
            continue
        hom = a.homography
        if hom is None and hdir:
            hom = TP.find_homography(hdir, tac, cam)
        if hom is None and a.from_paws:
            fp = Path(a.from_paws)
            hom = fp if fp.is_file() else TP.find_partner(fp, stem, f".cam{cam}.paws.parquet")
        if hom is None:
            results.append({"session": stem, "status": "skipped: no floor homography"})
            print(f"{stem}: {results[-1]['status']}")
            continue
        jobs.append(dict(tactile=tac, video=vid, homography=hom, out=a.out, px_per_taxel=a.px_per_taxel,
                         margin=a.margin, runway_up=a.runway_up, track_width=a.track_width, alpha=a.alpha,
                         max_frames=a.max_frames))
    run = (ProcessPoolExecutor(a.workers).map if a.workers > 1 and len(jobs) > 1 else map)
    for r in run(_job, jobs):
        results.append(r)
        print(f"{r['session']}: {r['status']}" + (f", {r['frames']} frames, {r['seconds']} s -> {r['out']}"
                                                   if r["status"] == "ok" else ""))
    n_ok = sum(r["status"] == "ok" for r in results)
    n_fail = sum(r["status"].startswith("failed") for r in results)
    print(f"{n_ok} done, {len(results) - n_ok - n_fail} skipped, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
