"""Smoke test for patch 122mm — what calibrating the gait model on TactileArena's footfalls needs
from the 3-D pipeline and the gait model.

User: "From the parquets and homography files can you label all of the good ones? … Can you use the
labels across the sessions to build the mufasa biomechanical model that was planned to estimate the
positions of the feet?", then "Calibrate the gait model", "Write up the patch and scripts and I can
run it here".

* single camera: a pose model less sure of the head (all five head labels between 0.8 and 0.95, as
  the strohA-xw-radstim model on TactileArena's videos) still gets its head shape, from its most
  confident frames; below 0.8 everywhere it stops, saying so;
* the gait model: a weighed animal's size is its mass's cube root against the model (the nose to
  ``back_V2`` distance fails when ``back_V2`` is badly placed), the size given or measured as before,
  and the summary says which;
* the neutral place can sit ahead of (or behind) the girdle pair's midpoint, fore and hind
  (``neutral_ahead_fore_mm``, ``neutral_ahead_hind_mm``; 0, as before, by default): a standing
  animal's paws move that far along its heading;
* gait bounds from a JSON file (``load_bounds``, ``mufasa-pose3d gait --bounds-file``): lists become
  tuples, a ``"bounds"`` object inside is used, keys that are not bounds are refused.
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
sys.path.insert(0, str(REPO / "tests"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def synthetic_rat(cam, T=600, seed=0, head_lk=0.97):
    """A rat walking and rearing in front of ``cam`` (as smoke_122kf's), its 2-D labels with the head's
    likelihood ``head_lk``."""
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(seed)
    t = np.arange(T) / 30

    def sn(sd, cut=40):
        x = np.cumsum(rng.normal(0, 1, T))
        x = np.convolve(x - x.mean(), np.ones(cut) / cut, "same")
        return sd * x / (x.std() + 1e-9)
    cx, cy = 110 * np.sin(t * .31), 35 * np.sin(t * .47 + 1)
    yaw = np.unwrap(np.arctan2(np.gradient(cy), np.gradient(cx)))
    rear = np.clip(np.sin(t * .25) * 2.2 - 1.2, 0, 1)
    head = {"head_back": [0, 0, 8], "head_mid": [22, 0, 12], "head_nose": [42, 0, 0], "head_left": [4, 18, 6],
            "head_right": [4, -18, 6]}
    hips = np.c_[cx, cy, 42 + 15 * rear]
    fwd = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(T)]
    lat = np.c_[-np.sin(yaw), np.cos(yaw), np.zeros(T)]
    elev = np.deg2rad(8 + 60 * rear)
    tr = np.c_[np.cos(yaw) * np.cos(elev), np.sin(yaw) * np.cos(elev), np.sin(elev)]
    X = {"hip_left": hips + 25 * lat, "hip_right": hips - 25 * lat}
    L6 = hips + 12 * fwd + np.c_[0 * t, 0 * t, 18 + 0 * t]
    X["back_L6"], X["back_V2"] = L6, hips - 30 * fwd
    for name, f in (("back_L2", 30), ("back_T8", 70), ("back_T4", 105)):
        X[name] = L6 + f * tr + np.c_[0 * t, 0 * t, 12 * np.sin(np.pi * f / 120) * (1 - rear)]
    neck = X["back_T4"] + 35 * np.c_[np.cos(yaw) * np.cos(elev * .6), np.sin(yaw) * np.cos(elev * .6), np.sin(elev * .6)]
    Rh = Rot.from_euler("ZYX", np.c_[yaw + np.deg2rad(sn(20)), -np.deg2rad(-15 + 30 * rear + sn(10)),
                                     np.deg2rad(sn(8))]).as_matrix()
    for m, o in head.items():
        X[m] = neck + np.einsum("tij,j->ti", Rh, np.array(o, float))
    X["tail_V6"] = X["back_V2"] - 40 * fwd
    X["tail_V6"][:, 2] = 8
    cols = {}
    for m, P in X.items():
        uv = cam.project(P) + rng.normal(0, 1.0, (T, 2))
        lk = np.full(T, head_lk if m.startswith("head") else .97)
        lk[rng.random(T) < .05] = .2
        cols[m + "_x"], cols[m + "_y"], cols[m + "_p"] = uv[:, 0], uv[:, 1], lk
    return X, pd.DataFrame(cols)


def main() -> int:
    from mufasa.pose3d.camera import Camera
    from mufasa.pose3d.mono import MonoConfig, load_pose2d, reconstruct_mono
    cam = Camera.straight_down((330, 190), 243.0, 430.0, (640, 360), center_xy=(-5, 15),
                               box={"x": [-340, 340], "y": [-260, 260], "z": [0, 300]})
    syn_z = {"head_back": 2.0, "head_mid": 6.0, "head_nose": -6.0}
    X, df = synthetic_rat(cam, head_lk=0.9)
    msgs = []
    try:
        out, _ = reconstruct_mono(load_pose2d(df), cam, MonoConfig(chunk=900, head_template_z=syn_z),
                                  progress=msgs.append)
        he = np.concatenate([np.linalg.norm(out[[m + "_x", m + "_y", m + "_z"]].to_numpy() - X[m], axis=1)
                             for m in ("head_back", "head_nose", "head_left", "head_right")])
    except ValueError as e:
        msgs.append(f"stopped: {e}")
        he = np.array([np.inf])
    said = next((m for m in msgs if "most confident" in m), "")
    check(f"single camera, head labels all at 0.9 (none above 0.95): the head's shape from the most confident "
          f"frames ('{said}'), head {np.median(he):.1f} mm median", "0 frames above 0.95" in said
          and np.median(he) < 6)
    _, df_low = synthetic_rat(cam, head_lk=0.7)
    try:
        reconstruct_mono(load_pose2d(df_low), cam, MonoConfig(chunk=900, head_template_z=syn_z))
        stopped = ""
    except ValueError as e:
        stopped = str(e)
    check(f"head labels below 0.8 everywhere: it stops, saying so ('{stopped}')", "above 0.8" in stopped)

    # the gait model
    from smoke_122kw_gait_physics import synth

    from mufasa.bodymodel.rodent_rig import stance_qpos
    from mufasa.pose3d import gait as G
    from mufasa.pose3d.rodent_model import RodentModel
    phys = G.BodyPhysics.virtual_rodent()
    model = RodentModel()
    q0 = stance_qpos(model)
    names, xyz = synth(model, q0, 60.0, 60, size=1.3)
    m13 = phys.mass_kg * 1000 * 1.3 ** 3
    xyz_bad = xyz.copy()
    xyz_bad[:, names.index("back_V2"), :] = xyz_bad[:, names.index("head_nose"), :] - [60, 0, 0]  # badly placed
    r_mass = G.estimate_gait(names, xyz_bad, np.arange(60), 60.0, phys=phys, mass_g=m13)
    r_meas = G.estimate_gait(names, xyz_bad, np.arange(60), 60.0, phys=phys)
    r_given = G.estimate_gait(names, xyz, np.arange(60), 60.0, phys=phys, size=1.1, mass_g=m13)
    check(f"size from a weighed mass ({m13:.0f} g → {r_mass.summary['size_vs_model']}×, true 1.3) where the nose "
          f"to a misplaced back_V2 says {r_meas.summary['size_vs_model']}×; given, it is kept; the summary says which",
          abs(r_mass.summary["size_vs_model"] - 1.3) < 0.01 and r_mass.summary["size_from"] == "mass"
          and abs(r_meas.summary["size_vs_model"] - 1.3) > 0.2 and r_meas.summary["size_from"] == "nose to tail base"
          and r_given.summary["size_vs_model"] == 1.1 and r_given.summary["size_from"] == "given")
    names, xyz = synth(model, q0, 60.0, 120)
    base = G.estimate_gait(names, xyz, np.arange(120), 60.0, phys=phys)
    moved = G.estimate_gait(names, xyz, np.arange(120), 60.0, phys=phys,
                            bounds={**G.BOUNDS, "neutral_ahead_hind_mm": 12.0, "neutral_ahead_fore_mm": -8.0})
    head = G.body_frames(names, xyz)[:, :2, 0].mean(0)
    head = head / np.linalg.norm(head)
    d = {p: float((moved.steps[moved.steps.paw == p][["x", "y"]].to_numpy()[0]
                   - base.steps[base.steps.paw == p][["x", "y"]].to_numpy()[0]) @ head) for p in G.PAWS}
    check(f"neutral place ahead of the girdles: a standing animal's paws move along its heading "
          f"({ {p: round(v, 1) for p, v in d.items()} } mm for hind +12, fore −8); 0 by default",
          all(abs(d[p] - 12) < 1 for p in ("LH", "RH")) and all(abs(d[p] + 8) < 1 for p in ("LF", "RF"))
          and G.BOUNDS["neutral_ahead_hind_mm"] == 0 and G.BOUNDS["neutral_ahead_fore_mm"] == 0)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        f = td / "b.json"
        f.write_text(json.dumps({"source": "x", "bounds": {"stance_law_fore": [2.0, -0.5], "neutral_ahead_hind_mm": 30,
                                                           "phase_offsets": {"LH": 0, "RH": 0.4, "LF": 0.3, "RF": 0.9}}}))
        b = G.load_bounds(f)
        g = td / "bad.json"
        g.write_text(json.dumps({"stance_law_front": [1, 0]}))
        try:
            G.load_bounds(g)
            refused = False
        except ValueError as e:
            refused = "stance_law_front" in str(e)
        check("bounds from a file: over the defaults, lists → tuples, the 'bounds' object used, unknown keys refused",
              b["stance_law_fore"] == (2.0, -0.5) and b["neutral_ahead_hind_mm"] == 30 and b["stride_max_mm"] ==
              G.BOUNDS["stride_max_mm"] and b["phase_offsets"]["RH"] == 0.4 and refused)
        # the command line: --bounds-file and the size's source
        from mufasa.pose3d.io import write_pose3d
        cols = {"frame": np.arange(120)}
        for j, n in enumerate(names):
            for k, ax in enumerate("xyz"):
                cols[f"{n}_{ax}"] = xyz[:, j, k]
        write_pose3d(pd.DataFrame(cols), td / "w_3d.parquet", {"fps": 60.0})
        from mufasa.tools import pose3d_cli
        o = io.StringIO()
        with redirect_stdout(o), redirect_stderr(io.StringIO()):
            rc = pose3d_cli.main(["gait", str(td / "w_3d.parquet"), "--out", str(td / "w_gait.parquet"),
                                  "--bounds-file", str(f), "--mass-g", "400"])
        _, meta = G.read_gait(td / "w_gait.parquet")
        check(f"mufasa-pose3d gait --bounds-file: the file's bounds used, the size from --mass-g ({o.getvalue().strip()[:80]}…)",
              rc == 0 and meta["summary"]["bounds"]["neutral_ahead_hind_mm"] == 30 and "(mass)" in o.getvalue())
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mm_gait_calibration_hooks: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
