"""Smoke test for patch 122mx — the load where the plates have it, and rearing in the gait output.

User: "yes do both" (the load's fix from the plates; a rearing column and a table of the rears), and "I would assume
most of the weight is over the hindlimbs in these cases" (at rest, where the plates miss a lightly set paw).
"""
from __future__ import annotations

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
    import tactile_gait_calibration as C
    from smoke_122kw_gait_physics import synth

    from mufasa.bodymodel.rodent_rig import stance_qpos
    from mufasa.pose3d.gait import BOUNDS, estimate_gait, rearing, write_gait
    from mufasa.pose3d.rodent_model import RodentModel
    fps = 30.0
    z = np.full(400, 40.0)
    z[50:110] = 120                 # a rear of 2 s, with a 4-frame dip to 60 inside it
    z[80:84] = 60
    z[200:204] = 100                # 4 frames: too short
    z[250:300] = 75                 # raised, never above 80
    z[320:325], z[325:350], z[350:356] = 70, 95, 70               # out to where it passes 65
    r = rearing(z, fps)
    on = np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0]))
    check(f"rears from the shoulders' height: {on.tolist()} (true 50–110, 320–356)", on.tolist() == [50, 110, 320, 356])

    model = RodentModel()
    q0 = stance_qpos(model)

    def gait(v=0.0, rear=None, **b):
        names, xyz = synth(model, q0, fps, 150, v=v, rear_deg=rear)
        return estimate_gait(names, xyz, np.arange(150), fps, bounds={**BOUNDS, **b})
    fore = lambda g: float((g.frames.LF_load + g.frames.RF_load)[20:-20].mean())  # noqa: E731
    shift = {"load_ahead_still": 0.05, "load_ahead_walk": 0.27}
    w0, w1, s0, s1 = gait(200.0), gait(200.0, **shift), gait(), gait(**shift)
    check(f"off by default; on, a walking rat's fore paws carry more ({fore(w0):.2f} → {fore(w1):.2f}), a standing one's "
          f"less so ({fore(s0):.2f} → {fore(s1):.2f})", BOUNDS["load_ahead_walk"] == 0 and fore(w1) > fore(w0) + 0.1
          and 0 <= fore(s1) - fore(s0) < fore(w1) - fore(w0))
    check(f"the steps are the same ({len(w1.steps)})", w0.steps.equals(w1.steps))
    up0, up1 = gait(rear=60.0), gait(rear=60.0, **shift)
    d = np.abs(up1.frames.zmp_x - up0.frames.zmp_x)[up1.frames.rearing.to_numpy() & (up1.frames.shoulder_height_mm > 80)]
    check(f"a rat that is up ({up1.frames.rearing.mean():.0%} of frames, {up1.summary['rears']} rear): the load not moved "
          f"(≤ {d.max() if len(d) else np.nan:.2g} mm)", up1.frames.rearing.any() and len(d) > 0 and d.max() < 1e-9
          and not s1.frames.rearing.any())
    with tempfile.TemporaryDirectory() as td:
        write_gait(up1, Path(td) / "a_gait.parquet")
        t = pd.read_csv(Path(td) / "a_rears.csv")
        k = up1.frames.shoulder_height_mm.max()
        check(f"a_rears.csv: {len(t)} rear, {t.duration_s[0] if len(t) else None} s, peak "
              f"{t.peak_height_mm[0] if len(t) else None} mm", len(t) == up1.summary["rears"] == 1
              and abs(t.peak_height_mm[0] - k) < 0.01 and abs(t.duration_s[0] - up1.frames.rearing.sum() / fps) < 0.01)

    # the fit: plates whose pressure is 6 % / 25 % ahead ---------------------------------------------------- #
    parts = []
    for name, g, true in (("a", w0, 0.25), ("b", s0, 0.06)):
        f = g.frames
        d = np.c_[(f.LF_girdle_x + f.RF_girdle_x - f.LH_girdle_x - f.RH_girdle_x) / 2,
                  (f.LF_girdle_y + f.RF_girdle_y - f.LH_girdle_y - f.RH_girdle_y) / 2]
        c = f[["zmp_x", "zmp_y"]].to_numpy() + true * d + np.random.default_rng(0).normal(0, 2, d.shape)
        pl = pd.DataFrame({"cx": c[:, 0], "cy": c[:, 1], "col": 128.0, "row": 32.0, "gap": 0.0})
        pl.loc[:9, "col"] = 3.0                                    # partly off the plates: not used
        o = C.load_offsets(f.drop(columns=["rearing", "shoulder_height_mm"]) if name == "a" else f, pl)
        parts.append(o.assign(session=name))
    o = pd.concat(parts)
    b, info = C.fit_load(o)
    check(f"the calibration finds it: {b} (true 0.06 at rest, 0.25 walking); frames off the plates left out",
          abs(b.get("load_ahead_still", 9) - 0.06) < 0.02 and abs(b.get("load_ahead_walk", 9) - 0.25) < 0.02
          and o.frame.min() >= 10 and set(b) <= set(BOUNDS))
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mx_load_and_rearing: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
