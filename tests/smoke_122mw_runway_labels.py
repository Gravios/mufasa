"""Smoke test for patch 122mw — ``scripts/tactile_runway_labels.py``: every marker on the runway videos, to correct
the paws there.

User: "I wanted the combinded markers on the runway so I could correct the paw labels"

A made-up session: a camera-to-runway warp with perspective, a tracking, testes and paws in the tracking's pixels.
The markers must land in the runway video where the video's own warp puts them, and labels made there must come
back to the tracking's pixels in ``body_model_refine.py`` and ``estimate_testes.py``.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import body_model_refine as R  # noqa: E402
import estimate_testes as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tactile_runway_labels as L  # noqa: E402

checks: list[tuple[str, bool]] = []
STEM = "thakorN-wl-rat1-20260301-120000"
M = [[1.348, 0.085, 136.2], [-0.029, 1.183, 195.5], [4.75e-05, 1.17e-04, 0.911]]       # runway px → camera px (a real one)


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def run(f, *args) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        rc = f([str(x) for x in args])
    return rc, out.getvalue()


def main() -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from smoke_122mq_estimate_testes import tracking
    T = 300
    cam_t = np.arange(T) / 30 + 0.5
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        toml = td / f"{STEM}.cam1.runway.toml"
        tac = td / f"{STEM}.tactile-grid.parquet"
        pq.write_table(pa.table({"a": [1]}).replace_schema_metadata({b"tactile_grid": json.dumps(
            {"cameras": {"1": {"frame_timestamps": cam_t.tolist()}}}).encode()}), tac)
        toml.write_text(f'session = "{STEM}"\ncamera = 1\ntactile = "{tac}"\nframes = {T}\noutput_to_video = {M}\n')
        (td / f"{STEM}.cam1.runway.mp4").write_bytes(b"")
        tr = tracking(T)
        tr.loc[(tr.bodypart == "tail_V6") & (tr.frame == 200), "likelihood"] = 0.2
        tr.to_parquet(td / f"{STEM}.cam1-triplet.fdlc.parquet")
        te = pd.DataFrame({"frame": np.arange(T), "individual": "single", "bodypart": "testes", "x": 300.0, "y": 180.0,
                           "likelihood": 0.8})
        te.to_parquet(td / f"{STEM}.cam1-triplet.testes.fdlc.parquet")
        # LF down on frames 30–59 (sure) and 100–129 (doubtful), RH on 40–140 (sure)
        fr = {"LF": [*range(30, 60), *range(100, 130)], "RH": list(range(40, 141))}
        pw = pd.concat([pd.DataFrame({"frame": v, "individual": "single", "bodypart": f"paw_{p}", "x": 320.0,
                                      "y": 170.0, "likelihood": 1.0}) for p, v in fr.items()])
        pw.to_parquet(td / f"{STEM}.cam1-triplet.paws.fdlc.parquet")
        ct = pd.DataFrame([("LF", .98, cam_t[30], cam_t[59]), ("LF", .2, cam_t[100], cam_t[129]),
                           ("RH", .95, cam_t[40], cam_t[140])], columns=["paw", "confidence", "t_on", "t_off"])
        ct.assign(x=320.0, y=170.0).to_parquet(td / f"{STEM}.cam1.paws.parquet")
        proj = td / "proj"
        (proj / "sources" / "videos" / "original").mkdir(parents=True)
        vid = STEM.lower() + "-cam1-runway"
        (proj / "sources" / "videos" / "original" / f"{vid}.toml").write_text(
            f'video_id = "{vid}"\nsource_path = "{td / (STEM + ".cam1.runway.mp4")}"\nwidth = 1152\n')

        rc, out = run(L.main, td, "--project", proj, "--count", "3", "--out", td / "o")
        dest = td / "o" / f"{STEM}.cam1.runway.fdlc.parquet"
        d = pd.read_parquet(dest) if dest.exists() else pd.DataFrame(columns=L.COLS)
        k = d[d.bodypart == "back_T4"].set_index("frame")
        o = tr[tr.bodypart == "back_T4"].set_index("frame")
        q = np.c_[k[["x", "y"]].to_numpy(float), np.ones(len(k))] @ np.array(M).T            # the video's own warp
        back = q[:, :2] / q[:, 2:] / 3
        check(f"every marker on the runway video ({sorted(d.bodypart.unique())}): the video's warp takes each back to "
              f"its place in the camera", rc == 0 and len(k) == T and np.abs(back - o[["x", "y"]].to_numpy()).max() < 1e-6
              and {"testes", "paw_LF", "paw_RH", "hip_left"} <= set(d.bodypart))
        gone = set(range(T)) - set(d[d.bodypart == "tail_V6"].frame)
        check(f"a body marker the tracking was unsure of (0.2) left out ({gone}); the doubtful paw kept",
              gone == {200} and 110 in set(d[d.bodypart == "paw_LF"].frame))
        lf = d[d.bodypart == "paw_LF"].set_index("frame").likelihood
        check(f"a paw's likelihood is how sure its footfall is ({lf.get(45)}, {lf.get(110)})",
              lf.get(45) == 0.98 and lf.get(110) == 0.2)
        picked = L.pick_frames(d, 3) if len(d) else []
        check(f"frames to correct, the doubtful paw among them ({picked}); the import commands",
              len(picked) == 3 and any(100 <= f <= 129 for f in picked)
              and f"--video-id {vid}" in (td / "o" / "runway_import.sh").read_text()
              and not set(L.pick_frames(d, 3, picked)) & set(picked))

        # labels corrected on the runway video ------------------------------------------------------------ #
        w = d.pivot(index="frame", columns="bodypart", values=["x", "y"])
        truth = E.read_wide(td / f"{STEM}.cam1-triplet.fdlc.parquet")
        H, U, ln, n, _ = E.frame_axes(truth)
        est = E.estimate(H, U, ln, n, 0.35, -0.05)
        space = R.runway_space(toml)
        rows = []
        for i, f in enumerate(range(10, 300, 20)):
            rows.append((f"img{f:04d}.png", "single", "hip_left", w["x"]["hip_left"][f], w["y"]["hip_left"][f]))
            if i < 8:
                rows.append((f"img{f:04d}.png", "single", "testes", *R.map_px(est[f], space)[0]))
        ann = proj / "sources" / "annotations" / vid
        ann.mkdir(parents=True)
        pd.DataFrame(rows, columns=["image", "individual", "bodypart", "x", "y"]).to_parquet(ann / "labels.parquet")
        v = R.one_per_session(R.project_videos(proj))[0]
        lab = R.read_labels(v["labels"], R.inverse(R.video_space(v)))
        hl = lab[lab.bodypart == "hip_left"]
        e = np.abs(hl[["x", "y"]].to_numpy() - truth.loc[hl.frame, ["hip_left_x", "hip_left_y"]].to_numpy()).max()
        check(f"labels made on the runway video, read in the tracking's pixels ({e:.1e} px off)", e < 1e-6)
        rc, out = run(E.main, td, "--project", proj, "--out", td / "t")
        fit = pd.read_csv(td / "t" / "testes_fit.csv").iloc[0]
        pp = pd.read_parquet(td / "t" / f"{STEM}.testes.propose.fdlc.parquet")
        f0 = int(pp.frame.iloc[0])
        want = R.map_px(est[f0], space)[0]
        check(f"estimate_testes.py on it: f {fit.f}, g {fit.g} from {fit['from']} (true 0.35, −0.05); proposals in the "
              f"runway video's pixels", rc == 0 and abs(fit.f - 0.35) < 0.01 and abs(fit.g + 0.05) < 0.01
              and np.hypot(pp.x.iloc[0] - want[0], pp.y.iloc[0] - want[1]) < 2)
        check("the runway file is not taken for a tracking",
              R.find_tracking(td, STEM).name == f"{STEM}.cam1-triplet.fdlc.parquet"
              and not E.TRACKING_RE.match(dest.name))
        toml.unlink()
        try:
            R.project_videos(proj)
            said = False
        except FileNotFoundError as ex:
            said = "mapping" in str(ex)
        check("a runway video without its .runway.toml: refused, saying what is missing", said)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mw_runway_labels: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
