"""Smoke test for patch 122mn — ``scripts/tactile_gait_calibration.py``: Mufasa's gait model
calibrated on TactileArena's footfalls.

User: "Can you use the labels across the sessions to build the mufasa biomechanical model that was
planned to estimate the positions of the feet?" → "Calibrate the gait model" → "Write up the patch
and scripts and I can run it here. Generate whatever files you need for diagnostics and quality
control".

Its pieces, each on data with a known answer:

* the box: the point below the camera and the camera's height from where the tops spread
  (a known camera, its box projected);
* the laws: ``a · speed^b`` and the stride line recovered through noise and outliers; the
  interlimb phases;
* footfalls against the model's girdles: how far ahead and out, as placed;
* the fit gives :data:`mufasa.pose3d.gait.BOUNDS`' keys, recovers the laws and the offsets, and
  ``load_bounds`` reads it back;
* scoring: a model with the paws where the plates had them scores 100 %, a swapped paw is caught;
* the split holds out each rat's share; the sessions are found from their ``.paws.parquet`` (and
  a selection), and the cameras stage makes each session's camera from its plates.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tactile_gait_calibration as C  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def run(*args) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        try:
            rc = C.main([str(a) for a in args])
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue()


def synthetic_walk(rng, n_strides=60, ahead=(-18.0, 30.0), out=(11.0, 16.0)):
    """Gait-model frames (girdles, headings, speeds) of a rat walking along +x at changing speed, and
    its footfalls: lateral-sequence, stance and swing from known laws, each paw ``ahead``/``out`` of
    its girdle pair's midpoint at mid-stance."""
    fps, laws = 30.0, {"F": (10.0, -0.65), "H": (20.0, -0.75)}
    phase = {"LH": 0.0, "RH": 0.5, "LF": 0.3, "RF": 0.8}
    T = int(n_strides * 0.6 * fps) + 60
    t = np.arange(T) / fps
    v = 150 + 120 * (0.5 + 0.5 * np.sin(t / 4))
    x = np.cumsum(v) / fps
    g = {"frame": np.arange(T), "mid_heading_deg": np.zeros(T), "lower_heading_deg": np.zeros(T),
         "mid_v_fwd_mm_s": v, "lower_v_fwd_mm_s": v}
    gird = {"LF": (60, 12), "RF": (60, -12), "LH": (-40, 15), "RH": (-40, -15)}
    for p, (dx, dy) in gird.items():
        g[f"{p}_girdle_x"], g[f"{p}_girdle_y"] = x + dx, np.full(T, float(dy))
    rows, c = [], 0
    t0 = 1.0
    while t0 < t[-1] - 2:
        k = int(t0 * fps)
        stride = 70.0 + 0.18 * v[k]
        period = stride / v[k]
        for p in ("LH", "RH", "LF", "RF"):
            a, b = laws[p[1]]
            stance = a * v[k] ** b * float(np.exp(rng.normal(0, 0.05)))
            on = t0 + phase[p] * period
            mid_t = on + min(stance, 0.3) / 2
            km = int(round(mid_t * fps))
            if km >= T:
                continue
            mid = np.array([(g[f"{p}_girdle_x"][km] + g[f"{C.PARTNER[p]}_girdle_x"][km]) / 2, 0.0])
            side = 1.0 if p[0] == "L" else -1.0
            fa = ahead[0] if p[1] == "F" else ahead[1]
            fo = out[0] if p[1] == "F" else out[1]
            wx, wy = mid[0] + fa + rng.normal(0, 2), side * fo + rng.normal(0, 1.5)
            rows.append({"contact": c, "paw": p, "t_on": on, "t_off": on + stance, "dur": stance, "moving": True,
                         "speed_mm_s": v[k], "wx": wx, "wy": wy, "frame_mid": km, "frame_on": int(on * fps)})
            c += 1
        t0 += period
    return pd.DataFrame(g), pd.DataFrame(rows).sort_values("t_on").reset_index(drop=True), fps


def main() -> int:
    from mufasa.pose3d.camera import Camera
    from mufasa.pose3d.gait import BOUNDS, load_bounds
    rng = np.random.default_rng(3)

    # the box ----------------------------------------------------------------------------------- #
    cam = Camera.straight_down((300, 170), 700.0, 810.0, (640, 360), center_xy=(10, -5))
    L_, W_, H_ = 580.0, 170.0, 200.0
    fl = np.array([[-L_ / 2, W_ / 2, 0], [L_ / 2, W_ / 2, 0], [L_ / 2, -W_ / 2, 0], [-L_ / 2, -W_ / 2, 0]])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        F, T = cam.project(fl), cam.project(fl + [0, 0, H_])
        lab = pd.DataFrame([{"bodypart": f"floor_{i + 1}", "x": F[i, 0] * 3, "y": F[i, 1] * 3} for i in range(4)]
                           + [{"bodypart": f"top_{i + 1}", "x": T[i, 0] * 3, "y": T[i, 1] * 3} for i in range(4)])
        lab.to_parquet(td / "box.parquet")
        bx = C.box_geometry(td / "box.parquet", 1 / 3)
        Z = C.camera_height_from_box(bx["spread"], H_)
        below = cam.project(np.array([[10.0, -5.0, 0.0]]))[0]
        check(f"the box: the camera's height from its tops' spread ({Z:.1f} mm, true 810), the point below it "
              f"({bx['nadir'].round(1)}, true {below.round(1)}), labels in the full video's pixels scaled",
              abs(Z - 810) < 1 and np.allclose(bx["nadir"], below, atol=0.5) and bx["fit_px"] < 0.1)

    # the laws -------------------------------------------------------------------------------- #
    v = rng.uniform(100, 600, 400)
    y = 12.0 * v ** -0.7 * np.exp(rng.normal(0, 0.08, 400))
    y[:20] *= 4                                                    # outliers
    a, b, n = C.power_law(v, y)
    c0, c1, _ = C.line_fit(v, 70 + 0.18 * v + rng.normal(0, 5, 400))
    check(f"laws through noise and outliers: stance {a:.1f}·v^{b:.3f} (true 12·v^−0.7, {n} of 400 kept); stride "
          f"{c0:.0f} + {c1:.3f}·v (true 70 + 0.18·v)", abs(b + 0.7) < 0.04 and abs(a / 12 - 1) < 0.25
          and abs(c0 - 70) < 4 and abs(c1 - 0.18) < 0.015)

    # footfalls against the girdles, the fit, the scores ------------------------------------------ #
    g, ff, fps = synthetic_walk(rng)
    ff["session"] = "thakorN-wl-rat1-20260101-000000"
    m = C.measure_session(ff, g)
    med = m.groupby(m.paw.str[1])[["ahead_mm", "out_mm"]].median()
    check(f"footfalls against the model's girdles: ahead {med.ahead_mm.round(1).to_dict()} mm (true F −18, H +30), "
          f"out {med.out_mm.round(1).to_dict()} (true 11, 16)",
          abs(med.ahead_mm.F + 18) < 1.5 and abs(med.ahead_mm.H - 30) < 1.5 and abs(med.out_mm.F - 11) < 1
          and abs(med.out_mm.H - 16) < 1)
    ph = C.phases(m.assign(walking=True))
    check(f"interlimb phases {ph} (true RH 0.5, LF 0.3, RF 0.8)",
          abs(ph["RH"] - 0.5) < 0.03 and abs(ph["LF"] - 0.3) < 0.03 and abs(ph["RF"] - 0.8) < 0.03)
    fitted, info = C.fit_bounds(m)
    check(f"the fit: BOUNDS' keys only; stance laws fore {fitted['stance_law_fore']} (true 10, −0.65), hind "
          f"{fitted['stance_law_hind']} (true 20, −0.75); base of support {fitted['base_of_support_fore_mm']} / "
          f"{fitted['base_of_support_hind_mm']} mm (true 22 / 32); ahead {fitted['neutral_ahead_fore_mm']} / "
          f"{fitted['neutral_ahead_hind_mm']}; stride {fitted['stride_at_rest_mm']} + {fitted['stride_per_speed_s']}·v",
          set(fitted) <= set(BOUNDS) and abs(fitted["stance_law_fore"][1] + 0.65) < 0.08
          and abs(fitted["stance_law_hind"][1] + 0.75) < 0.08 and abs(fitted["base_of_support_fore_mm"] - 22) < 2
          and abs(fitted["base_of_support_hind_mm"] - 32) < 2 and abs(fitted["neutral_ahead_fore_mm"] + 18) < 1.5
          and abs(fitted["neutral_ahead_hind_mm"] - 30) < 1.5 and abs(fitted["stride_at_rest_mm"] - 70) < 10
          and abs(fitted["stride_per_speed_s"] - 0.18) < 0.04)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "b.json"
        C._write_bounds(p, fitted, info, ["s1"])
        back = load_bounds(p)
        check("written as gait bounds, read back by load_bounds (tuples kept)",
              back["stance_law_fore"] == tuple(fitted["stance_law_fore"]) and back["phase_offsets"] ==
              fitted["phase_offsets"] and json.loads(p.read_text())["fitted_from"]["sessions"] == ["s1"])
    steps = pd.DataFrame({"paw": ff.paw, "on_frame": (ff.t_on * fps).astype(int), "off_frame": (ff.t_off * fps).astype(int),
                          "x": ff.wx, "y": ff.wy})
    cam_t = np.arange(len(g)) / fps
    sc = C.score_session(ff, steps, cam_t)
    s = C.summarise(sc)
    sw = steps.copy()
    sw["paw"] = sw.paw.map({"LF": "RF", "RF": "LF", "LH": "LH", "RH": "RH"})            # fore paws swapped
    s2 = C.summarise(C.score_session(ff, sw, cam_t))
    check(f"scoring: the model where the plates were scores {s['down']:.0%} down, {s['median_err_mm']} mm, nearest "
          f"right {s['nearest_right']:.0%}; with the fore paws swapped, nearest right falls to "
          f"{s2['nearest_right']:.0%}", s["down"] > 0.97 and s["median_err_mm"] < 1 and s["nearest_right"] > 0.97
          and s2["nearest_right"] < 0.7)

    # the split, the sessions, the cameras stage ---------------------------------------------------- #
    df = pd.DataFrame({"session": [f"thakorN-wl-rat{r}-2026030{d}-120000" for r in (1, 2, 3) for d in range(1, 7)]
                       + ["thakorN-wl-rat4-20260301-120000"]})
    sp = C.split_sessions(df, 1 / 3, 0)
    per = df.assign(split=sp).groupby(df.session.str.split("-").str[-3]).split.apply(lambda s: (s == "test").sum())
    check(f"the split: a third of each rat's sessions held out ({per.to_dict()}), the same each time",
          per.rat1 == per.rat2 == per.rat3 == 2 and per.rat4 == 0 and (C.split_sessions(df, 1 / 3, 0) == sp).all())
    import smoke_122ma_tactile_paws as S
    import tactile_paws as TP
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stem = "thakorN-wl-rat9-20260301-120000"
        tf, tg, H, _Hi, _truth = S.simulate(td, stem, mirror=False, seed=1)
        TP.run_session(tf, tg, out_dir=td / "paws", qc=False)
        pd.DataFrame({"session": [stem, "thakorN-wl-rat9-20260302-120000"], "good": [True, True]}).to_csv(
            td / "sel.csv", index=False)
        ses = C.find_sessions([td / "paws"], td / "sel.csv")
        check("sessions found from their .paws.parquet, with the tracking and plates they name, as selected",
              len(ses) == 1 and Path(ses.tracking[0]) == tf and Path(ses.tactile[0]) == tg)
        rc, out = run(td / "paws", "--out", td / "cal", "--stages", "cameras")
        check("the cameras stage without the camera's height stops, saying what it needs",
              rc != 0 and "--camera-height" in out)
        rc, out = run(td / "paws", "--out", td / "cal", "--stages", "cameras", "--camera-height", "600")
        camf = td / "cal" / "cameras" / f"{stem}.camera.toml"
        cm = Camera.load(camf)
        corners = C.plate_corners_px(next((td / "paws").glob("*.paws.parquet")))
        w = cm.point_at_height(corners, np.zeros(4))
        length = (np.linalg.norm(w[1] - w[0]) + np.linalg.norm(w[2] - w[3])) / 2
        sess = pd.read_csv(td / "cal" / "sessions.csv")
        check(f"the cameras stage: each session's camera from its plates' corners (their length on the floor "
              f"{length:.1f} mm, true 512), {cm.height:.0f} mm up; sessions.csv says so",
              rc == 0 and camf.exists() and abs(length - 512) < 1 and abs(cm.height - 600) < 1e-6
              and sess.camera_file.str.endswith(".camera.toml").all() and "1/1" in out)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mn_tactile_gait_calibration: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
