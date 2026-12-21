"""Smoke test for patch 122ml — ``scripts/tactile_runway_video.py``: the TactileArena runway seen from
straight above, the camera warped onto it through the floor's homography, with the pressure drawn on.

User: "Could you make aux data image/video of the tactile sensor which I can use to label the
pressures myself" → "Rectified runway + pressure".

The synthetic session of ``smoke_122ma_tactile_paws`` (a rat walking the runway, its footfalls written
as board packets, a camera turned 178° against the runway), with a camera video made for it: the
floor painted in stripes eight taxels wide along the runway, as the camera would see them.

* the pixel ↔ taxel mapping goes there and back, turned or not;
* the camera's turn is found (178°: turned to match it), and ``--runway-up`` keeps the runway's own;
* the floor comes out rectified: each output column shows the stripe of its taxel;
* the pressure lands where the footfalls are, at the right moments;
* a touch shorter than a frame still shows (the most over the frame's time);
* one output frame per video frame, and the ``.toml`` maps pixels back to the video;
* batch: the homography found by the video's name (``--homography-dir``), or taken from a
  ``tactile_paws.py`` run (``--from-paws``); a session done is skipped.
"""
from __future__ import annotations

import io
import sys
import tempfile
import tomllib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import numpy as np  # noqa: E402
import smoke_122ma_tactile_paws as S  # noqa: E402  (its synthetic session)
import tactile_paws as TP  # noqa: E402
import tactile_runway_video as RV  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def run(*args) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = RV.main([str(a) for a in args])
    return rc, out.getvalue() + err.getvalue()


def stripe(col: np.ndarray) -> np.ndarray:
    """The painted floor: white where the runway column's eight-taxel band is even, black where odd."""
    return np.where((np.floor((np.asarray(col) + 0.5) / 8) % 2) == 0, 235, 20)


def write_video(path: Path, H: np.ndarray, n: int, size=(640, 360)) -> None:
    import cv2
    w, h = size
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rc = TP.apply_h(np.linalg.inv(H), np.c_[u.ravel(), v.ravel()])
    g = stripe(rc[:, 0]).reshape(h, w).astype(np.uint8)
    img = np.repeat(g[:, :, None], 3, 2)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for _ in range(n):
        vw.write(img)
    vw.release()


def main() -> int:
    import cv2

    # the mapping on its own
    for turned in (False, True):
        Sx = RV.output_to_runway(4, 16, turned)
        u, v = np.array([0.0, 17.0, 1151.0]), np.array([0.0, 99.0, 383.0])
        c1, r1 = RV.runway_px_to_taxel(u, v, 4, 16, turned)
        c2 = Sx @ np.vstack([u, v, np.ones(3)])
        ok = np.allclose(c1, c2[0]) and np.allclose(r1, c2[1])
        check(f"pixel → taxel: the formula and the matrix agree ({'turned' if turned else 'runway up'})", ok)
    c, r = RV.runway_px_to_taxel(np.array([64 + 2.0]), np.array([64 + 2.0]), 4, 16, False)
    check("a taxel's block of pixels maps to its centre (taxel 0's middle pixel → 0.125, ≈ 0)",
          abs(c[0] - 0.125) < 1e-9 and abs(r[0] - 0.125) < 1e-9)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stem = "thakorN-wl-rat9-20260301-120000"
        _tf, tg, H, _Hi, truth = S.simulate(td, stem, mirror=False, seed=1)
        df, meta = TP.load_tactile(tg)
        cam_t = np.asarray(meta["cameras"]["1"]["frame_timestamps"])
        check("the camera's turn is found (178° against the runway: turned)", RV.camera_turned(H))
        vdir = td / "video" / "thakorN" / stem
        vdir.mkdir(parents=True)
        vid = vdir / f"{stem}.cam1.mp4"
        write_video(vid, H, len(cam_t))
        np.save(td / "H.npy", H)
        rc, out = run(tg, "--video", vid, "--homography", td / "H.npy", "--out", td / "rv", "--alpha", "1")
        mp4, side = td / "rv" / f"{stem}.cam1.runway.mp4", td / "rv" / f"{stem}.cam1.runway.toml"
        cap = cv2.VideoCapture(str(mp4))
        n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        check(f"one output frame per video frame ({n_out} of {len(cam_t)}), {W}×{Hh}: the runway at 4 px a taxel "
              "with 16 taxels around", rc == 0 and n_out == len(cam_t) and (W, Hh) == ((256 + 32) * 4, (64 + 32) * 4))
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(img)
        cap.release()
        # the floor rectified: away from the time text and the pressure, each column's stripe
        f0 = 0
        on0 = truth[(truth.t_on <= cam_t[f0]) & (truth.t_off >= cam_t[f0])]
        g = frames[f0][:, :, 1].astype(float)
        uu, vv = np.meshgrid(np.arange(80, W - 80, 6), np.arange(90, Hh - 70, 6))
        cc, rr = RV.runway_px_to_taxel(uu.ravel(), vv.ravel(), 4, 16, True)
        far = np.ones(len(cc), bool)
        for p in on0.pos_mm:
            far &= np.hypot(cc - p[0] / 2, rr - p[1] / 2) > 6
        inside = far & (np.abs(((cc + 0.5) / 8) - np.round((cc + 0.5) / 8)) > 0.2)    # not on a stripe's edge
        want = stripe(cc[inside])
        got = g[vv.ravel()[inside], uu.ravel()[inside]]
        agree = np.mean(np.abs(got - want) < 60)
        check(f"the floor comes out rectified: each pixel shows its taxel's stripe ({agree:.1%} of {inside.sum()} "
              "sampled)", agree > 0.97)
        # the pressure where and when the footfalls are
        errs, n_frames_checked, missing = [], 0, 0
        for f in range(0, len(cam_t), 7):
            img = frames[f].astype(int)
            spread = img.max(2) - img.min(2)
            mask = (spread > 70).astype(np.uint8)
            mask[:30] = 0                                      # the time text
            n_c, lab, st, cen = cv2.connectedComponentsWithStats(mask)
            blobs = [cen[i] for i in range(1, n_c) if st[i, cv2.CC_STAT_AREA] >= 20]
            t = cam_t[f]
            on = truth[(truth.t_on <= t - 0.02) & (truth.t_off >= t + 0.02)]
            if on.empty:
                continue
            n_frames_checked += 1
            bc = np.array([RV.runway_px_to_taxel(b[0], b[1], 4, 16, True) for b in blobs]) if blobs else np.zeros((0, 2))
            for p in on.pos_mm:
                if len(bc) == 0:
                    missing += 1
                    continue
                d = np.hypot(bc[:, 0] - p[0] / 2, bc[:, 1] - p[1] / 2).min()
                errs.append(d)
                missing += d > 3
        errs = np.array(errs)
        check(f"the pressure lands on the footfalls: {len(errs)} in {n_frames_checked} frames, median "
              f"{np.median(errs) * 2:.1f} mm off, {missing} not found",
              len(errs) > 50 and np.median(errs) < 1.0 and missing <= 0.02 * len(errs))
        # the most over a frame: a touch between frames
        rw = TP.Runway(df, meta)
        P_at = rw.frame(int(round(cam_t[40] / rw.dt)))
        Pw = RV.frame_window(rw, cam_t[40] - 0.0167, cam_t[40] + 0.0167)
        check("a frame shows the most each taxel reached over its time (never less than at its instant)",
              (Pw >= P_at).all() and Pw.sum() >= P_at.sum())
        side_t = tomllib.loads(side.read_text())
        M = np.asarray(side_t["output_to_video"])
        q = TP.apply_h(M, np.array([[300.0, 200.0]]))[0]
        col, row = RV.runway_px_to_taxel(300.0, 200.0, side_t["px_per_taxel"], side_t["margin_taxels"],
                                         side_t["turned"])
        q2 = TP.apply_h(H, np.array([[float(col), float(row)]]))[0]
        check("the .toml maps a pixel to the video the same way as to the runway and through the homography",
              np.allclose(q, q2, atol=1e-3) and side_t["frames"] == len(cam_t) and side_t["turned"] is True)
        rc2, out2 = run(tg, "--video", vid, "--homography", td / "H.npy", "--out", td / "up", "--runway-up",
                        "--max-frames", "5")
        check("--runway-up keeps the runway's own orientation, --max-frames a quick look",
              rc2 == 0 and "turned = false" in (td / "up" / f"{stem}.cam1.runway.toml").read_text()
              and "5 frames" in out2)
        # batch: by the video's name in a homographies folder; from a paws file; skip what's done
        hdir = td / "annotations" / "homographies"
        hdir.mkdir(parents=True)
        import scipy.io as sio
        src = TP.apply_h(H, np.array([[0, 0], [256, 0], [256, 64], [0, 64]], float) - 0.5) * 3   # 1920-px video
        src = np.c_[1919 - src[:, 0], 1079 - src[:, 1]] + 1.0                             # MATLAB, turned 180°
        sio.savemat(hdir / f"2026_03_01_rat9_camera_1_{stem.split('-')[-2]}_{stem.split('-')[-1]}_homography.mat",
                    {"src_pts": src, "dst_pts": np.array([[0, 0], [256, 0], [256, 64], [0, 64]], float) - 0.5,
                     "calibration_frame_transform": "rot180"})
        big = vdir / "big"
        big.mkdir()
        write_video(big / f"{stem}.cam1.mp4", np.diag([3, 3, 1.0]) @ H, 6, size=(1920, 1080))
        rc3, out3 = run(td / "tactile", "--video-root", big, "--annotations", td / "annotations", "--out", td / "b",
                        "--max-frames", "6")
        side3 = tomllib.loads((td / "b" / f"{stem}.cam1.runway.toml").read_text())
        M3 = np.asarray(side3["output_to_video"])
        q3 = TP.apply_h(M3, np.array([[300.0, 200.0]]))[0]
        check(f"batch: the homography found by the video's name, TactileArena's .mat on a 1920-px video "
              f"(a pixel lands {np.linalg.norm(q3 - 3 * q):.2f} px from the true place)",
              rc3 == 0 and "1 done" in out3 and np.linalg.norm(q3 - 3 * q) < 0.5)
        rc4, out4 = run(td / "tactile", "--video-root", big, "--annotations", td / "annotations", "--out", td / "b")
        check("a session already rendered is skipped", "skipped (exists)" in out4)
        TP.run_session(S.simulate(td / "p", stem, mirror=False, seed=1)[0], tg, out_dir=td / "paws", qc=False)
        rc5, out5 = run(tg, "--video", vid, "--from-paws", td / "paws", "--out", td / "fp", "--max-frames", "3")
        side5 = tomllib.loads((td / "fp" / f"{stem}.cam1.runway.toml").read_text())
        check("--from-paws: a tactile_paws.py run's floor mapping, from its folder",
              rc5 == 0 and side5["homography"].endswith("x 1)") and side5["frames"] == 3)
        rc6, out6 = run(tg, "--video-root", td / "nowhere", "--out", td / "x")
        check("a session without its video is skipped with a reason", "no video found" in out6)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122ml_tactile_runway_video: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
