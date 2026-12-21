"""Smoke test for patch 122mr — :mod:`mufasa.biomech.sweeps`: the virtual rodent swept forwards and backwards
through a recording with its momentum, to find, estimate and correct labels; ``body_model_refine.py --method
sweeps``.

User: "Can you use sweeps forwards and backwards in consideration of the rat's momentum to find/estimate/
correct the labels?"

A synthetic walk (the virtual rodent's labels, 3 mm noise) with the hips swapped on frames 40–45, one wild
label (``back_T8`` 60 mm off on frame 80) and a gap (frames 100–110, every label missing):

* the wild label is rejected forwards and backwards (flagged), and few others are;
* the swap is found on exactly its frames, and the hips there are where the body has them, not where
  they were labelled;
* the gap is filled from the motion into it and out of it;
* the fused body is nearer the truth than the labels and than the body fitted frame by frame;
* ``sweep_pose3d`` writes the body with its flags, rejections and swaps; by default the windowed fit places
  the body on the labels the sweeps kept, the swaps crossed back;
* a refine round with ``--method sweeps`` sends the swapped hips to review, marked as swaps.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def main() -> int:
    try:
        import mujoco  # noqa: F401
    except ImportError:
        check("MuJoCo (mufasa[biomech]) for the body: not installed here, the checks skipped", True)
        return report()
    import body_model_refine as R
    from smoke_122kw_gait_physics import synth

    from mufasa.biomech.fit import fit_trajectory
    from mufasa.biomech.mjmodel import build
    from mufasa.biomech.sweeps import _Filter, sweep_kinematics, sweep_pose3d
    from mufasa.bodymodel.rodent_rig import stance_qpos
    from mufasa.pose3d.rodent_model import RodentModel

    model = RodentModel()
    names, xyz = synth(model, stance_qpos(model), 30.0, 150, v=150.0)
    obs = xyz + np.random.default_rng(0).normal(0, 3, xyz.shape)
    il, ir, it8 = names.index("hip_left"), names.index("hip_right"), names.index("back_T8")
    for t in range(40, 46):
        obs[t, [il, ir]] = obs[t, [ir, il]]
    obs[80, it8] += [0, 60, 0]
    obs[100:111] = np.nan
    M = build(1.0)
    try:
        r = sweep_kinematics(M, names, obs, 30.0)
    except Exception as e:                                     # noqa: BLE001
        check(f"the sweeps run ({type(e).__name__}: {e})", False)
        return report()
    e = np.linalg.norm(r["labels_mm"] - xyz, axis=2)
    seen = np.isfinite(obs).all(2)
    other = r["flag"].copy()
    other[80, it8] = False
    check(f"the wild label rejected forwards ({r['rejected_fwd'][80, it8]}) and backwards "
          f"({r['rejected_bwd'][80, it8]}); {other.sum()} other labels flagged of {seen.sum()}; the body's back_T8 "
          f"there {e[80, it8]:.1f} mm from the truth (labelled 60 mm off)",
          r["flag"][80, it8] and r["rejected_fwd"][80, it8] and r["rejected_bwd"][80, it8]
          and other.sum() <= 0.01 * seen.sum() and e[80, it8] < 8)
    sw = sorted(int(t) for t in np.flatnonzero(r["swap"].any(1)))
    hips = float(np.median(e[40:46][:, [il, ir]]))
    check(f"the hips' swap found on frames {sw} (swapped: 40–45); the body's hips there {hips:.1f} mm from the "
          f"truth (labelled {np.linalg.norm(xyz[40, il] - xyz[40, ir]):.0f} mm off)",
          sw == list(range(40, 46)) and r["swap"][40:46, [il, ir]].all() and hips < 8)
    gap = e[100:111]
    check(f"the gap (frames 100–110, nothing labelled) filled from the motion: median {np.median(gap):.1f} mm "
          f"from the truth", np.isfinite(gap).all() and np.median(gap) < 15)
    ft = fit_trajectory(M, names, obs)
    f = _Filter(M, names, 30.0)
    col = [names.index(k) for k in f.names]
    pf = np.stack([f.sites(q) * 1000 if np.isfinite(q).all() else np.full((len(col), 3), np.nan) for q in ft["qpos"]])
    e_fit = float(np.nanmedian(np.linalg.norm(pf - xyz[:, col], axis=2)))
    e_lab = float(np.nanmedian(np.linalg.norm(obs - xyz, axis=2)))
    e_sw = float(np.nanmedian(e[seen]))
    check(f"the fused body nearer the truth ({e_sw:.2f} mm, median) than the labels ({e_lab:.2f}) and than the "
          f"body fitted frame by frame ({e_fit:.2f})", e_sw < e_fit and e_sw < 0.75 * e_lab)

    from mufasa.biomech.sweeps import uncross
    X3 = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    mk = np.array([[True, True, False], [True, False, False]])
    U = uncross(X3, ["hip_left", "hip_right", "back_T8"], mk)
    check("a swap crossed back where both of the pair are marked, left where one is",
          np.array_equal(U[0, 0], X3[0, 1]) and np.array_equal(U[0, 1], X3[0, 0]) and np.array_equal(U[1], X3[1])
          and np.array_equal(U[0, 2], X3[0, 2]))

    # the file ---------------------------------------------------------------------------------------- #
    from mufasa.pose3d.camera import Camera
    from mufasa.pose3d.io import read_pose3d, write_pose3d
    cam = Camera.straight_down((330, 190), 243.0, 430.0, (640, 360), center_xy=(-5, 15))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cols = {"frame": np.arange(150)}
        for j, n in enumerate(names):
            for k, ax in enumerate("xyz"):
                cols[f"{n}_{ax}"] = obs[:, j, k]
        write_pose3d(pd.DataFrame(cols), td / "a_3d.parquet", {"fps": 30.0, "camera": cam.to_dict()})
        s = sweep_pose3d(td / "a_3d.parquet", td / "b_3d.parquet", size=1.0, calibrate_frames=0, estimate="sweeps")
        b, meta = read_pose3d(td / "b_3d.parquet")
        s2 = sweep_pose3d(td / "a_3d.parquet", td / "c_3d.parquet", size=1.0, calibrate_frames=0)
        c, meta2 = read_pose3d(td / "c_3d.parquet")
        ec = np.linalg.norm(np.stack([c[[f"{k}_x", f"{k}_y", f"{k}_z"]].to_numpy(float) for k in names], 1) - xyz, axis=2)
        check(f"the sweeps find, the windowed fit places (the default): the wild label and the swapped hips left out "
              f"or crossed back, the body there {ec[80, it8]:.1f} and {np.median(ec[40:46][:, [il, ir]]):.1f} mm from the "
              f"truth; {np.median(ec[np.isfinite(obs).all(2)]):.2f} mm elsewhere",
              s2["estimate"] == "smooth" and c["back_T8_flag"].iloc[80] and ec[80, it8] < 8
              and np.median(ec[40:46][:, [il, ir]]) < 8 and np.median(ec[np.isfinite(obs).all(2)]) < 0.75 * e_lab
              and "windowed" in meta2.get("method", ""))
        want = [f"back_T8_{x}" for x in ("flag", "swap", "rejected_fwd", "rejected_bwd", "model_mm")]
        check(f"the file: the body's labels, with flags, rejections, swaps and distances; the gap filled "
              f"({s['filled']} labels); the summary ({s['swaps']} frames with swaps)",
              all(c in b for c in want) and b["back_T8_flag"].iloc[80] and np.isfinite(b["head_nose_x"].iloc[105])
              and s["filled"] >= 11 * 15 and s["swaps"] >= 5 and "momentum" in meta.get("method", ""))

    # a refine round ---------------------------------------------------------------------------------- #
    from smoke_122mm_gait_calibration_hooks import synthetic_rat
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
        rows = []
        for fr in np.arange(20, 240, 20):
            for k in names2:
                x, y = df[f"{k}_x"][fr], df[f"{k}_y"][fr]
                if k in ("hip_left", "hip_right") and fr in (40, 120, 200):
                    o = "hip_right" if k == "hip_left" else "hip_left"
                    x, y = df[f"{o}_x"][fr], df[f"{o}_y"][fr]
                rows.append((f"img{fr:04d}.png", "single", k, x * 3, y * 3))
        pd.DataFrame(rows, columns=["image", "individual", "bodypart", "x", "y"]).to_parquet(td / "labels.parquet")
        try:
            R.refine_session(td / "s.cam1-triplet.fdlc.parquet", td / "cam.toml", td / "out", stem="s",
                             labels=td / "labels.parquet", label_scale=1 / 3, mass_g=400, round_=1, n_new=5,
                             video_id="vid", video_scale=3.0, project="P", method="sweeps")
            rv = pd.read_csv(td / "out" / "s.r1.review.csv")
            sm = json.loads((td / "out" / "s.r1.summary.json").read_text())
        except Exception as ex:                                # noqa: BLE001
            check(f"a refine round with --method sweeps ({type(ex).__name__}: {ex})", False)
            return report()
        if os.environ.get("SW_DEBUG"):
            print(rv[rv.labelled].to_string())
        hits = rv[rv.labelled & rv.marker.str.startswith("hip")]
        caught = sorted(set(hits.frame))
        swapped = sorted(set(hits.frame[hits.swap.astype(bool)]))
        others = rv[rv.labelled & ~rv.frame.isin([40, 120, 200])]
        check(f"a refine round with --method sweeps: the swapped hips sent to review on frames {caught}, marked as "
              f"swaps on {swapped} (swapped: 40, 120, 200); {len(others)} other labelled markers; the summary says "
              f"how (method {sm.get('method')}, {sm.get('swaps')} frames with swaps)",
              caught == [40, 120, 200] and swapped == [40, 120, 200] and len(others) <= 3
              and sm.get("method") == "sweeps" and "rejected_fwd" in sm)
    try:
        R.main(["--out", "/nonexistent", "--method", "bogus"])
        bad_ok = False
    except SystemExit as ex:
        bad_ok = ex.code == 2
    check("--method: smooth or sweeps", bad_ok)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mr_momentum_sweeps: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
