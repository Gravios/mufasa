"""Smoke test for patch 122mu — the gait model's walking timing only where the rat walks.

User: "Can you relax the model timing since it was based on walking only?"

``clock_min_speed_mm_s``: slower than this the stride clock, the clocked swings and the partner's lag are
off, and a paw is moved once the body has left it by ``relax_shift_mm``. Off (0) by default;
``tactile_gait_calibration.py`` sets it to the speed its laws were fitted from. Its scores gain what the
paw-down share would be by chance (the model's steps shifted in time).
"""
from __future__ import annotations

import os
import sys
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
    from smoke_122mn_tactile_gait_calibration import synthetic_walk

    from mufasa.bodymodel.rodent_rig import stance_qpos
    from mufasa.pose3d.gait import BOUNDS, estimate_gait
    from mufasa.pose3d.rodent_model import RodentModel
    model = RodentModel()
    T, fps = 300, 30.0

    def steps(v, clock, shift=25.0):
        names, xyz = synth(model, stance_qpos(model), fps, T, v=v)
        return estimate_gait(names, xyz, np.arange(T), fps, bounds={
            **BOUNDS, "clock_min_speed_mm_s": clock, "relax_shift_mm": shift})
    check(f"off by default (clock_min_speed_mm_s {BOUNDS['clock_min_speed_mm_s']})",
          BOUNDS["clock_min_speed_mm_s"] == 0)
    a, b = steps(20.0, 0.0), steps(20.0, 100.0)
    check(f"creeping at 20 mm/s: {len(a.steps)} clocked steps → {len(b.steps)} relaxed, each paw still following the "
          f"body, stance {a.steps.stance_s.median():.2f} → {b.steps.stance_s.median():.2f} s",
          len(b.steps) < 0.8 * len(a.steps) and b.steps.groupby("paw").size().min() >= 3
          and b.steps.stance_s.median() > a.steps.stance_s.median())
    check(f"relaxed, never under two paws down ({b.frames.n_support.min()}), {b.frames.n_support.mean():.2f} on average "
          f"(clocked {a.frames.n_support.mean():.2f})",
          b.frames.n_support.min() >= 2 and b.frames.n_support.mean() > a.frames.n_support.mean())
    c, d = steps(20.0, 100.0, 15.0), steps(20.0, 100.0, 35.0)
    check(f"relax_shift_mm sets how far the body goes first: {len(c.steps)} steps at 15 mm, {len(b.steps)} at 25, "
          f"{len(d.steps)} at 35", len(c.steps) > len(b.steps) > len(d.steps))
    e, f = steps(200.0, 0.0), steps(200.0, 100.0)
    same = len(e.steps) == len(f.steps) and np.array_equal(e.steps.on_frame.to_numpy(), f.steps.on_frame.to_numpy())
    check(f"walking at 200 mm/s: the same {len(f.steps)} steps on the same frames", same)

    g, ff, _ = synthetic_walk(np.random.default_rng(0))
    ff["session"] = "thakorN-wl-rat1-20260101-000000"
    m = C.measure_session(ff, g)
    fitted, _ = C.fit_bounds(m, walk_mm_s=100.0)
    check(f"the calibration relaxes the timing under the speed it was fitted from ({fitted['clock_min_speed_mm_s']})",
          fitted["clock_min_speed_mm_s"] == 100.0 and fitted["relax_shift_mm"] == C.RELAX_SHIFT_MM)

    # the chance level: a paw down half the time in 1 s cycles, footfalls at its mid-stances
    cam_t = np.arange(3000) / fps
    on = np.arange(60, 2900, 24)                             # 24 frames: ½–1½ s shifts fall all round the cycle
    st = pd.DataFrame({"paw": "LF", "on_frame": on, "off_frame": on + 11, "x": 0.0, "y": 0.0})
    fo = pd.DataFrame({"session": "s", "contact": range(len(on) - 8), "paw": "LF", "t_on": cam_t[on[4:-4]],
                       "t_off": cam_t[on[4:-4] + 11], "moving": True, "wx": 0.0, "wy": 0.0, "frame_mid": on[4:-4] + 5})
    s = C.summarise(C.score_session(fo, st, cam_t))
    check(f"scores: a model in step with the rat has the paw down {s['down']:.0%}, by chance {s['down_chance']:.0%} "
          f"(down half the time)", s["down"] == 1 and 0.25 <= s["down_chance"] <= 0.75)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mu_relaxed_walking_timing: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
