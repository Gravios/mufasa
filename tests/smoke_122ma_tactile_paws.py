"""Smoke test for patch 122ma — ``scripts/tactile_paws.py``: paw placements on the TactileArena
runway from the pressure plates and the FreeDLC body markers.

User: "fdlc data, can you register the paw placement from the plates now? … Or a script I can run
on my side?"

A synthetic session, built the way the real ones are: a rat walks the runway one way in a
lateral-sequence walk (LH → LF → RH → RF), stands, and walks back. Its footprints are written as
board packets (TactileArena's taxel indices, boards 4·3·2·1 along the runway, 850 Hz, only the
measured taxels), its body markers as a FreeDLC table at 30 fps through a known camera transform.
A stray pressed taxel far from the animal adds noise.

* the taxel index → row/column mapping is TactileArena's;
* the registration found from the data matches the camera's (scale, rotation, shift);
* every footfall is found, with its onset;
* the paws are right: walking (against the path) and standing (against the markers);
* the noise is "off", away from the animal;
* the paws as FreeDLC markers sit on the true footprints;
* a mirrored camera is found to be mirrored, and the paws are still right;
* batch mode: finds each session's plates under the root, skips what's done, ``--overwrite``.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import tactile_paws as TP  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def board_index(r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(row, column) on a 64 × 64 module → TactileArena's taxel index (the inverse of taxel_rc)."""
    return np.where(c < 32, r * 32 + c, 2048 + r * 32 + (c - 32))


PX_PER_TAXEL = 2.0
ROT = np.radians(178.0)


def camera(mirror: bool) -> np.ndarray:
    """Runway (column, row) taxels → tracking pixels."""
    s = -1.0 if mirror else 1.0
    a, b = PX_PER_TAXEL * np.cos(ROT), PX_PER_TAXEL * np.sin(ROT)
    ty = 210.0 if not mirror else 80.0
    return np.array([[a, -s * b, 580.0], [b, s * a, ty], [0, 0, 1.0]])


def simulate(td: Path, stem: str, mirror: bool, seed: int):
    """Write a session's tactile-grid and tracking files; return the truth."""
    rng = np.random.default_rng(seed)
    H = camera(mirror)
    Hi = np.linalg.inv(H)
    # the body's path along the runway (mm): walk right, stand, walk back
    T, dt_sim = 13.0, 0.002
    t = np.arange(0, T, dt_sim)
    v = 150.0
    x = np.empty_like(t)
    heading = np.empty_like(t)
    for i, tt in enumerate(t):
        if tt < 0.4:
            x[i], heading[i] = 100.0, 1
        elif tt < 2.4:
            x[i], heading[i] = 100.0 + v * (tt - 0.4), 1
        elif tt < 6.5:
            x[i], heading[i] = 400.0, (1 if tt < 4.5 else -1)
        elif tt < 8.5:
            x[i], heading[i] = 400.0 - v * (tt - 6.5), -1
        else:
            x[i], heading[i] = 100.0, -1
    y = 64.0 + 16.0 * np.sin(2 * np.pi * t / 5.0)     # wandering across the runway (mm)

    def to_img(px_mm, py_mm):
        return TP.apply_h(H, np.c_[np.asarray(px_mm) / 2.0, np.asarray(py_mm) / 2.0])

    def left_mm(h):
        """The animal's left (runway mm) for heading h along the columns, via the top view."""
        hi = (H[:2, :2] @ np.array([h, 0.0]))
        li = np.array([hi[1], -hi[0]])
        lr = np.linalg.inv(H[:2, :2]) @ li
        return lr / np.linalg.norm(lr)

    # footfalls: lateral-sequence walk, stride 0.5 s, duty 0.6; fore 45 mm ahead of the body
    # centre, hind 25 mm behind, 18 mm to each side
    offs = {"LF": (45, 18), "RF": (45, -18), "LH": (-25, 18), "RH": (-25, -18)}
    phase = {"LH": 0.0, "LF": 0.25, "RH": 0.5, "RF": 0.75}
    falls = []
    for w0, w1 in ((0.4, 2.4), (6.5, 8.5)):
        for k in range(int((w1 - w0) / 0.5)):
            for paw in ("LH", "LF", "RH", "RF"):
                on = w0 + 0.5 * k + 0.5 * phase[paw] + 0.02
                off = on + 0.3
                if off > w1 + 0.1:
                    continue
                i = int(on / dt_sim)
                h = heading[i]
                f, lat = offs[paw]
                p = np.array([x[i], y[i]]) + f * np.array([h, 0.0]) + lat * left_mm(h)
                falls.append((paw, on, off, p, True))
    # standing 2.6–6.3 s: four paws down, the hind ones longer; turns at 4.5 s
    for (a, b), h in (((2.6, 4.4), 1), ((4.6, 6.3), -1)):
        for paw, (f, lat) in offs.items():
            i = int(a / dt_sim)
            p = np.array([400.0, y[i]]) + f * 0.8 * np.array([h, 0.0]) + lat * left_mm(h)
            falls.append((paw, a, b, p, False))
    truth = pd.DataFrame(falls, columns=["paw", "t_on", "t_off", "pos_mm", "walking"])

    # the plates: each board at ~850 Hz, footprints 3 × 4 taxels (6 × 8 mm), long along the runway
    rows = []
    for b_name, hid in ((1, 4), (2, 3), (3, 2), (4, 1)):
        k = TP.LAYOUT.index(hid)
        ts = np.cumsum(rng.uniform(1 / 900, 1 / 800, int(T * 850)))
        ts = ts[ts < T]
        for f, tt in enumerate(ts):
            pix, val = [], []
            for _, r in truth[(truth.t_on <= tt) & (truth.t_off > tt)].iterrows():
                c0, r0 = r.pos_mm / 2.0
                cc, rr = np.meshgrid(np.arange(round(c0) - 2, round(c0) + 2), np.arange(round(r0) - 1, round(r0) + 2))
                cc, rr = cc.ravel(), rr.ravel()
                on_board = (cc >= 64 * k) & (cc < 64 * (k + 1)) & (rr >= 0) & (rr < 64)
                if on_board.any():
                    idx = board_index(rr[on_board], cc[on_board] - 64 * k)
                    pix += idx.tolist()
                    val += rng.integers(1800, 3600, on_board.sum()).tolist()
            if k == 0 and 9.0 < tt < 9.6:                     # stray taxels far from the animal
                pix += board_index(np.array([60, 60, 61, 61]), np.array([3, 4, 3, 4])).tolist()
                val += [2500] * 4
            rows.append((b_name, hid, f, tt, np.array(pix, np.uint16), np.array(val, np.uint16)))
    df = pd.DataFrame(rows, columns=["board", "board_id", "frame", "t", "pixel", "value"])
    cam_t = np.arange(0, T - 0.05, 1 / 30.0) + 0.01
    ymd, hms = stem.split("-")[-2:]
    meta = {"format": "tactile-grid", "threshold": 700, "M": 200, "duration": T, "camera": 1,
            "cameras": {str(c): {"frame_timestamps": cam_t.tolist(), "filename": f"camera_{c}_{ymd}_{hms}.mp4"}
                        for c in (0, 1)}}
    tab = pa.Table.from_pandas(df, preserve_index=False)
    tab = tab.replace_schema_metadata({b"tactile_grid": json.dumps(meta).encode()})
    tg = td / "tactile" / "thakorN" / stem / f"{stem}.M200_T700.tactile-grid.parquet"
    tg.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tab, tg)

    # the markers at 30 fps, through the camera
    parts = {"back_T4": (40, 0), "back_T8": (15, 0), "back_L2": (-10, 0), "back_L6": (-25, 0), "back_V2": (-35, 0),
             "hip_left": (-40, 12), "hip_right": (-40, -12), "tail_V6": (-70, 0), "head_nose": (80, 0)}
    rec = []
    for fr, tt in enumerate(cam_t):
        i = min(int(tt / dt_sim), len(t) - 1)
        h = heading[i]
        for bp, (f, lat) in parts.items():
            p = np.array([x[i], y[i]]) + f * np.array([h, 0.0]) + lat * left_mm(h)
            q = to_img(p[0], p[1])[0] + rng.normal(0, 0.7, 2)
            rec.append((fr, "single", bp, q[0], q[1], 0.95))
    trk = pd.DataFrame(rec, columns=["frame", "individual", "bodypart", "x", "y", "likelihood"])
    tf = td / "fdlc" / f"{stem}.cam1-triplet.fdlc.parquet"
    tf.parent.mkdir(parents=True, exist_ok=True)
    trk.to_parquet(tf)
    truth["img"] = list(to_img(np.stack(truth.pos_mm)[:, 0], np.stack(truth.pos_mm)[:, 1]))
    return tf, tg, H, Hi, truth


def match(found: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Each true footfall's found contact: the main (not fragment) contact on the floor at its
    onset + 50 ms, nearest to it."""
    out = []
    main = found[found.part_of < 0]
    for _, r in truth.iterrows():
        tt = r.t_on + 0.05
        c = main[(main.t_on <= tt) & (main.t_off >= tt)]
        if c.empty:
            out.append((r.paw, None, np.nan, np.nan))
            continue
        d = np.hypot(c.col_mm - r.pos_mm[0], c.row_mm - r.pos_mm[1])
        j = d.to_numpy().argmin()
        out.append((r.paw, c.paw.iloc[j], d.iloc[j], c.t_on.iloc[j] - r.t_on))
    return pd.DataFrame(out, columns=["truth", "found", "dist_mm", "onset_err"])


def run(*args) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = TP.main([str(a) for a in args])
    return rc, out.getvalue() + err.getvalue()


def main() -> int:
    # the taxel mapping, against TactileArena's docs/data.md
    r, c = TP.taxel_rc(np.array([0, 31, 32, 2047, 2048, 2080, 4095]))
    check("taxel index → (row, column) is TactileArena's (i//32, i%32; the upper half → columns 32–63)",
          r.tolist() == [0, 0, 1, 63, 0, 1, 63] and c.tolist() == [0, 31, 0, 31, 32, 32, 63])

    # the tracker on its own: three strides of a walk where one footfall's evidence points the wrong
    # way, and two hind paws planted together at standing
    t_on, pos, truth_k, ax, lat = [], [], [], [], []
    place = {0: (-25, 18), 1: (45, 18), 2: (-25, -18), 3: (45, -18)}         # CYCLE: LH LF RH RF
    for stride in range(3):
        for k in range(4):
            t = 0.5 * stride + 0.125 * k
            f, l = place[k]
            t_on.append(t), truth_k.append(k), pos.append((150 * t + f, 64 + l))
            ax.append(0.3 if k in (0, 2) else 0.95), lat.append(0.15 if k in (0, 1) else -0.15)
    t_on = np.array(t_on)
    t_off = t_on + 0.3
    fore_l = np.where(np.isin(truth_k, (1, 3)), 2.0, -2.0)
    left_l = np.where(np.isin(truth_k, (0, 1)), 2.0, -2.0)
    left_l[6] = 2.5                                   # an RH whose side evidence says left
    lab, _ = TP.track_paws(t_on, t_off, np.array(pos, float), fore_l, left_l, left_l, np.array(ax), np.array(lat),
                           np.ones(12, bool))
    lab2, _ = TP.track_paws(np.array([0.0, 0.1]), np.array([2.0, 2.0]), np.array([[100.0, 50], [100.0, 80]]),
                            np.array([-2.0, -2.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]),
                            np.array([0.3, 0.3]), np.array([0.1, -0.1]), np.zeros(2, bool))
    check(f"the tracker: a walk's footfalls right despite one misleading cue ({(lab == truth_k).sum()}/12), "
          f"and two hind paws planted together aren't the same paw ({[TP.CYCLE[k] for k in lab2]})",
          (lab == np.array(truth_k)).all() and set(lab2) == {0, 2})

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stem = "thakorN-wl-rat9-20260301-120000"
        tf, tg, H, Hi, truth = simulate(td, stem, mirror=False, seed=1)
        res = TP.run_session(tf, tg, out_dir=td / "out", qc=True)
        d, info = TP.read_paws(td / "out" / f"{stem}.cam1.paws.parquet")
        reg = info["registration"]
        Hf = np.array(reg["H"])
        corners = np.array([[0, 0], [256, 0], [256, 64], [0, 64]], float)
        err = np.abs(TP.apply_h(Hf, corners) - TP.apply_h(H, corners)).max()
        check(f"registration from the data matches the camera: {reg['scale_px_per_mm']:.3f} px/mm (true "
              f"{PX_PER_TAXEL / 2:.3f}), {reg['rotation_deg']:.1f}° (178), not mirrored; the runway's corners "
              f"within {err:.1f} px", abs(reg["scale_px_per_mm"] - 1.0) < 0.03 and abs(reg["rotation_deg"] - 178) < 1.5
              and not reg["mirror"] and err < 12)

        m = match(d, truth)
        found = m.found.notna()
        check(f"every footfall found ({found.sum()}/{len(m)}), where it was (median {m.dist_mm.median():.1f} mm) "
              f"and when (onset within {m.onset_err.abs().max() * 1000:.0f} ms)",
              found.all() and m.dist_mm.median() < 3 and m.onset_err.abs().max() < 0.03)
        w = truth.walking.to_numpy()
        acc_w = (m.found[w] == m.truth[w]).mean()
        acc_s = (m.found[~w] == m.truth[~w]).mean()
        check(f"the paws are right: walking {acc_w:.0%} ({w.sum()}), standing {acc_s:.0%} ({(~w).sum()})",
              acc_w >= 0.9 and acc_s >= 0.9)
        order, n = TP.walking_order(d)
        check(f"the walking sequence (LH → LF → RH → RF) reads as walked: {order:.0%} of {n} steps",
              order >= 0.85 and n >= 20)
        noise = d[(d.col < 8) & (d.row > 55)]
        check(f"the stray taxels, far from the animal, are 'off' ({noise.paw.tolist()})",
              len(noise) == 1 and noise.paw.iloc[0] == "off")

        pm, _ = TP.read_paws(td / "out" / f"{stem}.cam1-triplet.paws.fdlc.parquet")
        errs = []
        cam_t = np.arange(0, 13.0 - 0.05, 1 / 30.0) + 0.01
        for _, r in pm.iterrows():
            tt = cam_t[int(r.frame)]
            c = truth[(truth.t_on <= tt) & (truth.t_off > tt) & (truth.paw == r.bodypart[4:])]
            if len(c):
                errs.append(min(np.hypot(*(np.stack(c.img) - [r.x, r.y]).T)))
        check(f"the paws as FreeDLC markers ({len(pm)} rows; paw_LF … paw_RH) sit on their footprints "
              f"(median {np.median(errs):.1f} px)", set(pm.bodypart) == {f"paw_{p}" for p in TP.PAWS}
              and len(errs) > 0.95 * len(pm) and np.median(errs) < 3 and (pm.likelihood == 1).all())
        check("the QC figure is written, and the registration and settings are in the files' metadata",
              (td / "out" / f"{stem}.cam1.paws-qc.png").stat().st_size > 20_000 and info["layout"]["cols"] == 256
              and res["status"] == "ok")

        # a mirrored camera
        stem2 = "thakorN-wl-rat9-20260302-120000"
        tf2, tg2, H2, _, truth2 = simulate(td, stem2, mirror=True, seed=2)
        TP.run_session(tf2, tg2, out_dir=td / "out", qc=False, mirror=None)
        d2, info2 = TP.read_paws(td / "out" / f"{stem2}.cam1.paws.parquet")
        m2 = match(d2, truth2)
        acc2 = (m2.found == m2.truth).mean()
        TP.run_session(tf, tg, out_dir=td / "auto", qc=False, mirror=None)
        _, info3 = TP.read_paws(td / "auto" / f"{stem}.cam1.paws.parquet")
        check(f"--mirror auto: a mirrored camera is found mirrored ({info2['registration']['mirror']}), and the paws "
              f"are still right ({acc2:.0%}); the unmirrored one isn't ({info3['registration']['mirror']})",
              info2["registration"]["mirror"] and acc2 >= 0.9 and not info3["registration"]["mirror"])

        # the floor from TactileArena's homography (.mat: corners in the video turned 180°, 1-based)
        import scipy.io as sio
        corners = np.array([[0, 0], [256, 0], [256, 64], [0, 64]], float)
        img = TP.apply_h(H, corners) * 3.0                      # full-size video (1920 wide)
        src = np.c_[1920 - 1 - img[:, 0], 1080 - 1 - img[:, 1]] + 1.0
        hom = td / "hom" / "2026_03_01_rat9_camera_1_20260301_120000_homography.mat"
        hom.parent.mkdir()
        sio.savemat(hom, {"src_pts": src, "dst_pts": corners.astype(np.uint16), "calibration_frame_transform": "rot180"})
        Hl = TP.load_homography(hom)
        d4 = TP.run_session(tf, tg, out_dir=td / "hom_out", qc=False, homography=hom)
        dd, info4 = TP.read_paws(td / "hom_out" / f"{stem}.cam1.paws.parquet")
        check(f"a TactileArena homography (.mat) is read right (corners within "
              f"{np.abs(TP.apply_h(Hl, corners) - TP.apply_h(H, corners)).max():.2f} px), and places x, y on the floor "
              f"with it", np.allclose(TP.apply_h(Hl, corners), TP.apply_h(H, corners), atol=0.05)
              and info4["floor"]["source"].endswith("_homography.mat") and d4["status"] == "ok"
              and np.allclose(TP.apply_h(Hl, dd[["col", "row"]].to_numpy()), dd[["x", "y"]].to_numpy()))

        # batch: the tracking folder and the tactile root
        rc, out = run(td / "fdlc", "--tactile-root", td / "tactile", "--out", td / "batch", "--no-qc")
        rc2, out2 = run(td / "fdlc", "--tactile-root", td / "tactile", "--out", td / "batch", "--no-qc")
        rc3, out3 = run(td / "fdlc", "--tactile-root", td / "tactile", "--out", td / "batch", "--no-qc", "--overwrite")
        summ = pd.read_csv(td / "batch" / "paws_summary.csv")
        check("batch: each session's plates found under the root; done once, then skipped; --overwrite redoes; "
              "a summary", rc == 0 and "2 done" in out and "0 done, 2 skipped" in out2 and "2 done" in out3
              and len(summ) == 2)
        rc5, out5 = run(td / "fdlc", "--tactile-root", td / "tactile", "--out", td / "batch3", "--no-qc",
                        "--homography-dir", td / "hom")
        _, i5 = TP.read_paws(td / "batch3" / f"{stem}.cam1.paws.parquet")
        _, i6 = TP.read_paws(td / "batch3" / f"{stem2}.cam1.paws.parquet")
        check("--homography-dir: each session's homography found by its video's name; one without uses the markers'",
              rc5 == 0 and i5["floor"]["source"].endswith("120000_homography.mat")
              and i6["floor"]["source"].startswith("the markers'") and "no homography in" in out5)
        # TactileArena's annotations folder: the homographies and the blind labels, by the video's time
        ann = td / "annotations"
        (ann / "blind_labels").mkdir(parents=True)
        (ann / "homographies").symlink_to(td / "hom")
        bl = pd.DataFrame({"labeler": "VL", "recording": "x",
                           "label": truth.paw.map({v: k for k, v in TP.LABEL_NAMES.items()}),
                           "start_time": truth.t_on, "end_time": truth.t_off,
                           "centroid_x": [q[0] / 2 + 1 for q in truth.pos_mm], "centroid_y": [q[1] / 2 + 1 for q in truth.pos_mm]})
        bl.to_csv(ann / "blind_labels" / "2026_03_01_rat9_camera_0_20260301_120000_blind_VL.csv", index=False)
        rc6, out6 = run(td / "fdlc", "--tactile-root", td / "tactile", "--out", td / "batch4", "--no-qc",
                        "--annotations", ann)
        v = pd.read_csv(td / "batch4" / f"{stem}.cam1.paws-validation.csv")
        _, i7 = TP.read_paws(td / "batch4" / f"{stem}.cam1.paws.parquet")
        check(f"--annotations: the blind labels found by the session's time (any camera) and checked "
              f"({v.match.sum()}/{len(v)}; footprints within {v.distance_mm.max():.1f} mm), the homography used",
              rc6 == 0 and len(v) == len(truth) and v.match.mean() >= 0.9 and "blind labels, 1 sessions" in out6
              and i7["floor"]["source"].endswith("_homography.mat"))
        # grams: a calibration (linear here: 1 g per 1000 summed) and the rats' weights
        cal = td / "cal.json"
        cal.write_text(json.dumps({"boards": {f"board{h}": {"pixel_sum_knots": [0, 1_000_000],
                                                             "force_g_knots": [0, 1000]} for h in (1, 2, 3, 4)}}))
        (ann / "mass.csv").write_text(",rat8,rat9\n02/20/2026,350,380\n03/10/2026,370,420\n")
        rc7, out7 = run(td / "fdlc" / f"{stem}.cam1-triplet.fdlc.parquet", "--tactile", tg, "--out", td / "grams",
                        "--no-qc", "--calibration", cal, "--mass", ann / "mass.csv")
        dg, ig = TP.read_paws(td / "grams" / f"{stem}.cam1.paws.parquet")
        df_, meta_ = TP.load_tactile(tg)
        rw_ = TP.Runway(df_, meta_)
        _, pieces_ = TP.find_contacts(rw_)
        # expected, written out: per bin, the board's packets' mean summed value / 1000 g, shared out by
        # the footprint's part of that board's pressed taxels; the stance's peak
        packet_sum = {}
        for hid, grp in df_.groupby("board_id"):
            k = TP.LAYOUT.index(int(hid))
            b = np.minimum((grp.t.to_numpy() / rw_.dt).astype(int), rw_.n_bins - 1)
            sums = np.array([np.asarray(v, float).sum() for v in grp.value])
            for bb, ss in pd.Series(sums).groupby(b).mean().items():
                packet_sum[(bb, k)] = ss
        board_load = {}
        for bb in np.unique(pieces_.bin):
            a, z = rw_.starts[bb], rw_.starts[bb + 1]
            for k in range(4):
                sel = (rw_.flat[a:z] % 256) // 64 == k
                board_load[(bb, k)] = rw_.val[a:z][sel].sum()
        pg = [(r.contact, packet_sum.get((r.bin, int(r.col // 64)), np.nan) / 1000 * r.load
               / board_load[(r.bin, int(r.col // 64))]) for r in pieces_.itertuples()]
        expect = pd.DataFrame(pg, columns=["contact", "g"]).groupby("contact").g.max()
        walk = dg[dg.paw.isin(TP.PAWS) & dg.moving]
        err = np.abs(walk.peak_g.to_numpy() - walk.contact.map(expect).to_numpy()) / walk.peak_g.to_numpy()
        wc = ig["weight_check"]
        check(f"--calibration/--mass: each footfall's grams from its board's ({np.nanmedian(err):.1%} off) and as a "
              f"share of the day's weight (rat9 on 1 March: {wc['body_g']:.0f} g, between weighings); the check in "
              f"the metadata and the report", rc7 == 0 and np.nanmedian(err) < 0.02 and abs(wc["body_g"] - 400) < 1
              and np.allclose(dg.peak_bw, dg.peak_g / 400, equal_nan=True) and "weight 400 g" in out7
              and {"standing_s", "standing_over_range", "standing_bw", "walking_bw"} <= set(wc))
        rc4, out4 = run(td / "fdlc", "--tactile-root", td / "nowhere", "--out", td / "batch2")
        check("a session without plates is skipped with a reason", "no tactile-grid file found" in out4)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122ma_tactile_paws: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
