"""Smoke test for patch 122ms — tactile_gait_calibration.py fits the interlimb phases within each session.

User's calibration run (72 sessions) gave phase offsets RH 0.125, LF 0.21, RF 0.963: no rat walks like that.
``phases`` sorted every session's footfalls together by time, and every session's clock starts at 0, so
one session's touch-downs fell inside another's strides. Within each session the same footfalls give
RH 0.455, LF 0.329, RF 0.794 (CatWalk: 0.5, 0.394, 0.894).

Two synthetic walks (the 122mn test's), the second's clock 0.17 s later: the phases pooled over both
sessions are each one's own, and the fit records how tightly they agree.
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
    from smoke_122mn_tactile_gait_calibration import synthetic_walk

    ms = []
    for k, (seed, shift) in enumerate(((0, 0.0), (1, 0.17))):
        g, ff, _ = synthetic_walk(np.random.default_rng(seed))
        ff["session"] = f"thakorN-wl-rat1-2026010{k + 1}-000000"
        m = C.measure_session(ff, g)
        m[["t_on", "t_off"]] += shift
        ms.append(m)
    m = pd.concat(ms, ignore_index=True).assign(walking=True)
    true = {"RH": 0.5, "LF": 0.3, "RF": 0.8}
    ph = C.phases(m)
    err = max(abs((ph[p] - v + 0.5) % 1 - 0.5) for p, v in true.items())
    check(f"two sessions with clocks 0.17 s apart: phases {ph} (true RH 0.5, LF 0.3, RF 0.8), off by ≤ {err:.3f}",
          err < 0.03)
    one = C.phases(m.assign(session="same"))
    err1 = max(abs((one[p] - v + 0.5) % 1 - 0.5) for p, v in true.items())
    check(f"pooled as one session (as before) they are off by {err1:.3f}: the test can tell", err1 > 0.05)
    nos = C.phases(ms[0].assign(walking=True).drop(columns="session"))
    check(f"footfalls without a session column: one session ({nos})",
          max(abs((nos[p] - v + 0.5) % 1 - 0.5) for p, v in true.items()) < 0.03)
    fitted, info = C.fit_bounds(m)
    sp = info.get("phase_offsets", {})
    check(f"the fit's phase offsets {fitted.get('phase_offsets')}, and how tightly they agree {sp}",
          max(abs((fitted["phase_offsets"][p] - v + 0.5) % 1 - 0.5) for p, v in true.items()) < 0.03
          and all(sp[p]["strides"] > 50 and sp[p]["R"] > 0.9 for p in true))
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122ms_gait_phases_per_session: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
