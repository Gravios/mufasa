"""Smoke test for patch 122my: the back of a rearing rat on one smooth curve, a drawn body whose thorax bends
and whose skin runs through the back's labels.

    PYTHONPATH=. python3 tests/smoke_122my_back_on_the_skin.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BACK = ["back_V2", "back_L6", "back_L2", "back_T8", "back_T4"]
SEG = np.array([38.0, 44.0, 42.0, 32.0, 46.0])
C = np.array([0.0, 0.0, 850.0])


def back(elev_deg, z0, x0=-60.0):
    """(6, 3) the back's labels and head_back from the slopes of its five stretches."""
    e = np.deg2rad(np.asarray(elev_deg, float))
    d = np.c_[np.cos(e), 0 * e, np.sin(e)] * SEG[:, None]
    return np.vstack([[x0, 0, z0], [x0, 0, z0] + np.cumsum(d, 0)])


LOW = [40, 22, 0, -25, -50]
REAR = [66, 60, 55, 50, 62]


def session(n=240):
    """A rat low, up, low: (truth, what the kinked reconstruction gave: pelvis too low, loin too flat)."""
    up = np.clip(np.minimum(np.arange(n) - 70, 170 - np.arange(n)) / 20.0, 0, 1)
    T = np.stack([back((1 - u) * np.array(LOW) + u * np.array(REAR), 45 + 10 * u) for u in up])
    K = T.copy()
    for i, dz in enumerate((-18, -2, -28, -12, 0)):                       # on their camera rays
        z = K[:, i, 2] + up * dz
        K[:, i] = C + ((z - C[2]) / (K[:, i, 2] - C[2]))[:, None] * (K[:, i] - C)
    return T, K, up


def slopes(P):
    s = np.diff(P[:, :5], axis=1)
    return np.degrees(np.unwrap(np.arctan2(s[..., 2], s[..., 0]), axis=1))


def main() -> int:
    ok = 0
    from mufasa.pose3d.rear_back import refit_raised_back
    T, K, up = session()
    X = {n: K[:, i].copy() for i, n in enumerate(BACK + ["head_back"])}
    X["hip_left"] = np.c_[np.full(len(K), -40.0), np.full(len(K), 15.0), np.full(len(K), 45.0)]
    rep = refit_raised_back(X, C, BACK, "head_back", ("hip_left",))
    P = np.stack([X[n] for n in BACK + ["head_back"]], 1)
    u = up == 1
    e0, e1 = np.abs(K - T)[u][:, :5, 2].mean(), np.abs(P - T)[u][:, :5, 2].mean()
    assert e1 < 0.6 * e0, (e0, e1)
    kink = lambda Q: np.diff(slopes(Q), axis=1)[u].max()  # noqa: E731
    assert kink(K) > 15 and kink(P) < 8, (kink(K), kink(P))
    ok += 1
    print(f"a back too low while the rat is up: height error {e0:.0f} → {e1:.0f} mm, largest hollow "
          f"{kink(K):.0f}° → {kink(P):.0f}°")

    assert np.abs(P - K)[up == 0].max() < 1.5, np.abs(P - K)[up == 0].max()
    r0, r1 = (K - C), (P - C)
    off = np.linalg.norm(np.cross(r0, r1), axis=2) / np.linalg.norm(r0, axis=2)
    assert off.max() < 1e-6 and np.abs(np.diff(P[..., 2], axis=0)).max() < 12
    assert X["hip_left"][120, 2] > 45 and rep["frames"] > 80
    ok += 1
    print("low frames stay as they were, every label stays on its camera ray, no jumps, the hips go with the pelvis")

    Q = {n: K[:60, i].copy() for i, n in enumerate(BACK + ["head_back"])}
    r = refit_raised_back(Q, C, BACK, "head_back")
    N = {n: K[:, i].copy() for i, n in enumerate(BACK + ["head_back"])}
    N["back_L2"][100:110] = np.nan
    refit_raised_back(N, C, BACK, "head_back")
    assert r["frames"] == 0 and np.isnan(N["back_L2"][105]).all() and np.isfinite(N["back_T8"]).all()
    ok += 1
    print("a session without rears and missing labels are left alone")

    from mufasa.pose3d.scene_models import BACK_LABELS, PosedRig, builtin_rig_path

    class Pose:
        likelihood = None

        def __init__(self, xyz, names):
            self.xyz, self.names = xyz, names

        def row(self, f):
            return f if 0 <= f < len(self.xyz) else None
    g = PosedRig(builtin_rig_path(), Pose(T, BACK + ["head_back"]))
    want = SEG.sum() / 188.5
    assert abs(g.size / want - 1) < 0.05, (g.size, want)
    ok += 1
    print(f"the rat's size from its back's length with the shoulders low: {g.size:.2f} (expected {want:.2f})")

    assert all(g.mk.spec[n][0] == "vert" for n in BACK_LABELS)
    mid = [abs(g.rig.V[g.mk.spec[n][1], 0].mean()) for n in BACK_LABELS]
    span = np.linalg.norm(np.diff([g._rest[g.names.index(n)] for n in BACK_LABELS], axis=0), axis=1) * g.size
    assert max(mid) < 6 and np.abs(span / SEG - 1).max() < 0.2, (mid, span)
    ok += 1
    print("the back's labels sit on the skin's midline, spaced as this rat's:", span.round().astype(int).tolist())

    gaps = {}
    for k, f in (("low", 10), ("up", 120)):
        x, _ = g.fit_frame(f)
        Y = T[f][[(BACK + ["head_back"]).index(n) for n in g.names]]
        gaps[k] = float(np.linalg.norm(g._markers_world(x)[0] - Y, axis=1).mean())
        z = g.world(f)[:, 2].min()
        assert z > -1e-6, z
    assert gaps["low"] < 9 and gaps["up"] < 9, gaps
    ok += 1
    print(f"the drawn back runs through its labels: {gaps['low']:.1f} mm off lying low, {gaps['up']:.1f} mm up")

    G0 = g.rig.skinning_matrices({**{p[0]: 0.0 for p in g.posture}, "stretch": 0.0})
    G1 = g.rig.skinning_matrices({**{p[0]: 0.0 for p in g.posture}, "stretch": 0.0, "tho_pitch": 20.0})
    b = [np.degrees(np.arccos(np.clip((np.trace(G0[g.rig.ix[n]][:3, :3].T @ G1[g.rig.ix[n]][:3, :3]) - 1) / 2, -1, 1)))
         for n in ("Spine6", "Spine7", "Spine8", "Spine9")]
    assert np.allclose(b, [0, 20, 40, 60], atol=0.5), b
    assert np.allclose(g.rig.W.sum(1), 1, atol=1e-5)
    ok += 1
    print("the thorax bends in three joints:", np.round(b).tolist())

    from mufasa.pose3d import rig_batch
    if rig_batch.available():
        import torch
        prob = rig_batch.RigProblem(g, "cpu")
        for f in (10, 120):
            x = g.fit_frame(f)[0]
            P, G, p = g._markers_world(x)
            assert np.abs(prob.markers(torch.as_tensor(x)).numpy() - P).max() < 1e-6
            assert np.abs(prob.probe_z(torch.as_tensor(x)).numpy() - g._probe_z(G, p, x[3])).max() < 1e-3
        print("the batched fit's labels and floor are the frame-by-frame one's")
    else:
        print("the batched fit: PyTorch not installed, skipped")
    ok += 1

    print(f"smoke_122my_back_on_the_skin: {ok}/8 checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
