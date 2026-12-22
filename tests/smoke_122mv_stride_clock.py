"""Smoke test for patch 122mv — the stride clock: which foot is down, read from the body's sway.

On TactileArena's plates the gait model's step timing was no better than chance: its clock counts the
distance walked from an arbitrary start. :mod:`mufasa.pose3d.stride_clock` learns the phase of each limb
pair from measured touch-downs and the sway of the body; the gait model steps by it (``clock=``).

Synthetic walks at 110–250 mm/s whose back, hips, head and tail sway once a stride, each starting at a
random phase, fore pair 0.33 behind the hind, 1.5 mm noise: fitted on six, tried on three others.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

checks: list[tuple[str, bool]] = []
FPS, STRIDE, FORE = 30.0, (65.3, 0.156), 0.33


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def walk(model, q0, seed, T=360):
    """A swaying walk: names, markers, the hind phase per frame, touch-downs [(paw, row)]."""
    from smoke_122kw_gait_physics import synth
    rng = np.random.default_rng(seed)
    v = float(rng.uniform(110, 250))
    names, xyz = synth(model, q0, FPS, T, v=v)
    xyz = xyz.copy()
    phase = rng.uniform() + np.arange(T) / FPS * v / (STRIDE[0] + STRIDE[1] * v)
    fwd = xyz[-1].mean(0) - xyz[0].mean(0)
    fwd /= np.linalg.norm(fwd)
    left = np.array([-fwd[1], fwd[0], 0.0])
    for j, n in enumerate(names):
        amp, lag = {"b": (3, 0.1), "h": (3, 0.3), "t": (6, 0.6)}[n[0]]
        xyz[:, j] += np.outer(amp * np.cos(2 * np.pi * (phase - lag)), left)
        if n.startswith("hip"):                               # each hip forward as its paw lands
            side = 0.0 if n.endswith("left") else 0.5
            xyz[:, j] += np.outer(4 * np.cos(2 * np.pi * (phase - side)), fwd)
    xyz += rng.normal(0, 1.5, xyz.shape)
    downs = []
    for p, off in (("LH", 0.0), ("RH", 0.5), ("LF", FORE), ("RF", FORE + 0.5)):
        for c in np.arange(np.ceil(phase[0] - off), phase[-1] - off):
            downs.append((p, float(np.interp(c + off, phase, np.arange(T)))))
    return names, xyz, phase, downs


def phase_error(z, true):
    return np.abs((np.angle(z) / (2 * np.pi) - true + 0.5) % 1 - 0.5)


def main() -> int:
    from mufasa.bodymodel.rodent_rig import stance_qpos
    from mufasa.pose3d.gait import BOUNDS, estimate_gait
    from mufasa.pose3d.io import write_pose3d
    from mufasa.pose3d.rodent_model import RodentModel
    from mufasa.pose3d.stride_clock import StrideClock, fit_stride_clock
    model = RodentModel()
    q0 = stance_qpos(model)
    train = [walk(model, q0, s) for s in range(6)]
    test = [walk(model, q0, s) for s in range(20, 23)]
    clock = fit_stride_clock([(n, x, FPS, d) for n, x, _, d in train], STRIDE)
    eh, ef = [], []
    for n, x, ph, _ in test:
        z = clock.read(n, x, FPS)
        eh.append(phase_error(z["H"], ph)[15:-15])
        ef.append(phase_error(z["F"], ph - FORE)[15:-15])
    eh, ef = np.median(np.concatenate(eh)), np.median(np.concatenate(ef))
    check(f"walks it was not fitted on, starting at any phase: hind pair {eh:.3f} and fore pair {ef:.3f} strides off, "
          f"median (chance 0.25)", eh < 0.06 and ef < 0.06)

    def onsets(clk):
        out = []
        for n, x, _, downs in test:
            st = estimate_gait(n, x, np.arange(len(x)), FPS, bounds=BOUNDS, clock=clk).steps
            for p, r in downs:
                if 30 < r < len(x) - 30:
                    on = st[st.paw == p].on_frame.to_numpy()
                    out.append(np.abs(on - r).min() / FPS)
        return float(np.median(out))
    a, b = onsets(None), onsets(clock)
    check(f"the gait model's touch-downs: {b * 1000:.0f} ms off with the stride clock, {a * 1000:.0f} ms counting the "
          f"distance walked", b < 0.05 and b < 0.6 * a)

    n, x, ph, _ = test[0]
    m = x.copy()
    m[:, :, 1] *= -1
    m = m[:, [n.index(k.replace("left", "#").replace("right", "left").replace("#", "right")) for k in n]]
    em = np.median(phase_error(clock.read(n, m, FPS)["H"], ph - 0.5)[15:-15])
    check(f"the same walk mirrored: half a stride on ({em:.3f} off)", em < 0.06)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        clock.save(td / "clock.json")
        z1, z2 = clock.read(n, x, FPS)["H"], StrideClock.load(td / "clock.json").read(n, x, FPS)["H"]
        check(f"saved and read back, the same (≤ {np.abs(z1 - z2).max():.0e}); a file that is not one is refused",
              np.abs(z1 - z2).max() < 1e-3 and refuses(lambda: StrideClock.load(junk(td)), "not a stride clock"))
        cols = {"frame": np.arange(len(x))}
        for j, k in enumerate(n):
            for c, ax in enumerate("xyz"):
                cols[f"{k}_{ax}"] = x[:, j, c]
        write_pose3d(pd.DataFrame(cols), td / "a_3d.parquet", {"fps": FPS})
        code = "import sys; from mufasa.tools.pose3d_cli import main; sys.exit(main(sys.argv[1:]))"
        r = subprocess.run([sys.executable, "-c", code, "gait", str(td / "a_3d.parquet"), "--out",
                            str(td / "a_gait.parquet"), "--stride-clock", str(td / "clock.json")],
                           capture_output=True, text=True, cwd=REPO, check=False)
        g = pd.read_parquet(td / "a_gait.parquet") if r.returncode == 0 else pd.DataFrame()
        check(f"mufasa-pose3d gait --stride-clock: the phases in the gait file (exit {r.returncode})",
              {"stride_phase_hind", "stride_phase_fore", "stride_phase_hind_sure"} <= set(g.columns))
    keep = [j for j, k in enumerate(n) if k != "tail_V18"]
    check("without a marker it was fitted on, it says which; with too few touch-downs, it does not fit",
          refuses(lambda: clock.read([n[j] for j in keep], x[:, keep], FPS), "tail_V18")
          and refuses(lambda: fit_stride_clock([(n, x, FPS, [("LH", 40.0), ("RF", 50.0)])]), "too few"))
    return report()


def junk(td):
    (td / "junk.json").write_text("{}")
    return td / "junk.json"


def refuses(f, words) -> bool:
    try:
        f()
    except ValueError as e:
        return words in str(e)
    return False


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mv_stride_clock: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
