"""Smoke test for patch 122mp — ``scripts/body_model_refine.py``: pose labels refined with the body, and the
body model's size from a weighed mass.

User: "Also could we refine the labels recursively using the biomechanical model?" → "Pick new frames to
label", "Review existing labels", "I will import the previous poses for the body and head. The new markers
should extend the current model. I will not be training a fdlc model."

* the body-model smoother takes its size from a weighed mass (the cube root over the model's), as the
  gait model does (122mm), where the nose to ``back_V2`` would mislead it;
* FreeDLC's labels are read by frame (``img…<frame>.png``) and scaled to the tracking's pixels; merged
  over the tracking (likelihood 1), markers only labelled get columns of their own;
* frames picked spread over the session; frame lists as FreeDLC writes them (``1,5-7``);
* a FreeDLC project's videos: their ids, sessions (the source file's name), sizes and labels;
* a round on a synthetic rat (single camera, MuJoCo's virtual rodent): labels with the hips swapped on
  three frames are sent to review, at the body's place; the proposals are in the video's pixels; new
  frames are proposed off the labelled ones; the files and the import commands are written.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import body_model_refine as R  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def main() -> int:
    try:
        import mujoco  # noqa: F401
        have_mj = True
    except ImportError:
        have_mj = False

    # labels, merging, picking ------------------------------------------------------------------ #
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd.DataFrame({"image": ["img0007.png", "img00123.png", "img0007.png", "img0009.png"],
                      "individual": "single", "bodypart": ["a", "a", "testes", "b"],
                      "x": [30.0, 60.0, 90.0, np.nan], "y": [3.0, 6.0, 9.0, 1.0]}).to_parquet(td / "labels.parquet")
        lab = R.read_labels(td / "labels.parquet", scale=1 / 3)
        check("FreeDLC labels by frame (any width of number), scaled to the tracking's pixels, unplaced dropped",
              lab.frame.tolist() == [7, 123, 7] and np.allclose(lab.x, [10, 20, 30]) and "b" not in set(lab.bodypart))
        wide = pd.DataFrame({"frame": np.arange(200), "a_x": 1.0, "a_y": 2.0, "a_p": 0.5})
        m = R.merge(wide, lab)
        check("merged: a label replaces the tracking on its frame (likelihood 1); a marker only labelled gets its own "
              "columns, empty elsewhere",
              m.a_x[7] == 10 and m.a_p[7] == 1 and m.a_x[8] == 1 and m.a_p[8] == 0.5 and m.testes_x[7] == 30
              and np.isnan(m.testes_x[8]) and m.testes_p[8] == 0)
    fr = np.arange(1000)
    sc = np.zeros(1000)
    sc[[50, 51, 300, 700, 701, 950]] = [5, 6, 3, 2, 9, 4]
    pick = R.spread_pick(fr[sc > 0], sc[sc > 0], 3)
    check(f"picks spread over the session, the worst of each run ({pick})", pick == [51, 300, 701])
    check("frame lists as FreeDLC reads them", R.frame_list([5, 1, 6, 7, 10]) == "1,5-7,10")

    # a FreeDLC project's videos ------------------------------------------------------------------ #
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "proj"
        (p / "sources" / "videos" / "original").mkdir(parents=True)
        (p / "sources" / "annotations" / "thakorn-wl-rat1-20260211-200452-cam1-triplet").mkdir(parents=True)
        (p / "sources" / "videos" / "original" / "v.toml").write_text(
            'video_id = "thakorn-wl-rat1-20260211-200452-cam1-triplet"\n'
            'source_path = "/data/x/thakorN-wl-rat1-20260211-200452.cam1-triplet.mp4"\nwidth = 640\n')
        pd.DataFrame({"image": ["img0001.png"], "individual": "single", "bodypart": ["a"], "x": [1.0], "y": [1.0]}
                     ).to_parquet(p / "sources" / "annotations" / "thakorn-wl-rat1-20260211-200452-cam1-triplet"
                                  / "labels.parquet")
        v = R.project_videos(p)
        check("a project's videos: id, the session from the source file's name, width, labels",
              len(v) == 1 and v[0]["session"] == "thakorN-wl-rat1-20260211-200452" and v[0]["width"] == 640
              and v[0]["labels"] is not None)

    if not have_mj:
        check("MuJoCo (mufasa[biomech]) for the body: not installed here, the body's checks skipped", True)
        return report()

    # the smoother's size from a weighed mass ---------------------------------------------------------- #
    from smoke_122kw_gait_physics import synth

    from mufasa.biomech.smoother import smooth_pose3d
    from mufasa.bodymodel.rodent_rig import stance_qpos
    from mufasa.pose3d.gait import BodyPhysics
    from mufasa.pose3d.io import write_pose3d
    from mufasa.pose3d.rodent_model import RodentModel
    model = RodentModel()
    names, xyz = synth(model, stance_qpos(model), 30.0, 30, size=1.2)
    xyz[:, names.index("back_V2"), :] = xyz[:, names.index("head_nose"), :] - [50, 0, 0]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cols = {"frame": np.arange(30)}
        for j, n in enumerate(names):
            for k, ax in enumerate("xyz"):
                cols[f"{n}_{ax}"] = xyz[:, j, k]
        write_pose3d(pd.DataFrame(cols), td / "a_3d.parquet", {"fps": 30.0})
        mass = BodyPhysics.virtual_rodent().mass_kg * 1000 * 1.2 ** 3
        s1 = smooth_pose3d(td / "a_3d.parquet", td / "b_3d.parquet", mass_g=mass, calibrate_frames=0)
        check(f"the body's size from a weighed mass ({mass:.0f} g → {s1['size']}×, true 1.2)", abs(s1["size"] - 1.2) < 0.01)

    # a round on a synthetic rat ------------------------------------------------------------------- #
    from smoke_122mm_gait_calibration_hooks import synthetic_rat

    from mufasa.pose3d.camera import Camera
    cam = Camera.straight_down((330, 190), 243.0, 430.0, (640, 360), center_xy=(-5, 15),
                               box={"x": [-340, 340], "y": [-260, 260], "z": [0, 300]})
    X, df = synthetic_rat(cam, T=240, seed=2)
    names2 = [c[:-2] for c in df.columns if c.endswith("_x")]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        long = pd.concat([pd.DataFrame({"frame": np.arange(240), "individual": "single", "bodypart": k,
                                        "x": df[f"{k}_x"], "y": df[f"{k}_y"], "likelihood": df[f"{k}_p"]})
                          for k in names2], ignore_index=True)
        long.to_parquet(td / "s.cam1-triplet.fdlc.parquet")
        cam.save(td / "cam.toml")
        lf = np.arange(20, 240, 20)
        rows = []
        for f in lf:
            for k in names2:
                x, y = df[f"{k}_x"][f], df[f"{k}_y"][f]
                if k in ("hip_left", "hip_right") and f in (40, 120, 200):
                    o = "hip_right" if k == "hip_left" else "hip_left"
                    x, y = df[f"{o}_x"][f], df[f"{o}_y"][f]
                rows.append((f"img{f:04d}.png", "single", k, x * 3, y * 3))
        pd.DataFrame(rows, columns=["image", "individual", "bodypart", "x", "y"]).to_parquet(td / "labels.parquet")
        s = R.refine_session(td / "s.cam1-triplet.fdlc.parquet", td / "cam.toml", td / "out", stem="s",
                             labels=td / "labels.parquet", label_scale=1 / 3, mass_g=400, round_=1, n_new=5,
                             video_id="vid", video_scale=3.0, project="P")
        rv = pd.read_csv(td / "out" / "s.r1.review.csv")
        hits = rv[rv.labelled & rv.marker.str.startswith("hip")]
        caught = sorted(set(hits.frame))
        others = rv[rv.labelled & ~rv.frame.isin([40, 120, 200])]
        prop = pd.read_parquet(td / "out" / "s.r1.propose_review.fdlc.parquet")
        pr = prop[(prop.frame == 40) & (prop.bodypart.str.startswith("hip"))]
        true_l = cam.project(X["hip_left"][40:41])[0] * 3
        near = pr[pr.bodypart == "hip_left"]
        err = float(np.hypot(*(near[["x", "y"]].to_numpy()[0] - true_l))) if len(near) else np.inf
        lab_err = float(np.hypot(*(cam.project(X["hip_right"][40:41])[0] * 3 - true_l)))   # the swapped label's
        check(f"the swapped hips sent to review on frames {caught} (swapped: 40, 120, 200); {len(others)} other "
              f"labelled markers flagged; the body's hip_left on frame 40, in the video's pixels, {err:.0f} px from "
              f"the true one (the swapped label: {lab_err:.0f} px)",
              caught == [40, 120, 200] and len(others) <= 3 and err < 0.5 * lab_err)
        new = pd.read_parquet(td / "out" / "s.r1.propose_new.fdlc.parquet")
        sm = json.loads((td / "out" / "s.r1.summary.json").read_text())
        files = [f"s.r1.{x}" for x in ("body_3d.parquet", "body.fdlc.parquet", "review.csv", "summary.json", "png")]
        check(f"new frames off the labelled ones ({sm['new']['list']}); the files; the import commands",
              not set(new.frame) & set(lf) and all((td / "out" / f).exists() for f in files)
              and any("--video-id vid" in c and "--propose" in c for c in s["commands"]))
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mp_body_model_refine: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
