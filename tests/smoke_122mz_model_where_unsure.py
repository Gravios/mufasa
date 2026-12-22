"""Smoke test for patch 122mz: labels the tracking is unsure of go where the body model has them.

    PYTHONPATH=. python3 tests/smoke_122mz_model_where_unsure.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def walk(n=60):
    """(names, xyz) the virtual rodent's labels walking a bend, its back flexing (made by the rig)."""
    import mufasa.bodymodel.fit as BF
    from mufasa.pose3d import scene_models as SM
    rig = BF.Rig(SM.builtin_rig_path())
    mk = BF.Markers.build(rig, None)
    X = []
    for k in range(n):
        p = BF.neutral(lum_pitch=4 + 3 * math.sin(k / 6), lum_yaw=5 * math.sin(k / 8), head_yaw=8 * math.sin(k / 9))
        P = np.array(list(mk.positions(rig, rig.skinning_matrices(p)).values()))
        X.append(SM._yaw(1.1 * P, 0.05 * k) + np.array([5.0 * k, 40 * math.sin(k / 12), 0.0]))
    return list(mk.positions(rig, rig.skinning_matrices(BF.neutral()))), np.array(X)


def table(names, X, p):
    d = {"frame": np.arange(len(X))}
    for j, m in enumerate(names):
        d[m + "_x"], d[m + "_y"], d[m + "_z"], d[m + "_likelihood"] = *X[:, j].T, p[:, j]
    return pd.DataFrame(d)


def main() -> int:
    ok = 0
    from mufasa.pose3d.model_fill import fill_from_model, label_trust
    t = label_trust([0.1, 0.3, 0.55, 0.8, 1.0, np.nan])
    assert t.tolist()[:2] == [0, 0] and abs(t[2] - 0.5) < 1e-9 and t.tolist()[3:] == [1, 1, 0]
    ok += 1
    print("a label's trust: none at 0.3 and below, half at 0.55, full from 0.8")

    names, X = walk()
    p = np.full(X.shape[:2], 0.99)
    Y = X.copy()
    lost = {"back_L2": slice(20, 36), "hip_left": slice(40, 46)}
    for m, q in lost.items():
        j = names.index(m)
        p[q, j] = 0.1
        Y[q, j] += np.array([45.0, -30.0, 10.0])                 # the tracking is somewhere else
    half = names.index("back_T8")
    p[50, half] = 0.55
    Y[50, half] += np.array([20.0, 0, 0])
    F, rep = fill_from_model(table(names, Y, p), names, device="cpu")
    pos = lambda d, m: d[[m + "_x", m + "_y", m + "_z"]].to_numpy()  # noqa: E731
    err = {m: np.linalg.norm(pos(F, m)[q] - X[q, names.index(m)], axis=1).max() for m, q in lost.items()}
    assert max(err.values()) < 8, err
    ok += 1
    print("labels lost for", ", ".join(f"{q.stop - q.start} frames ({m})" for m, q in lost.items()),
          "and tracked 55 mm away: back within", ", ".join(f"{v:.1f}" for v in err.values()), "mm")

    step = np.linalg.norm(np.diff(pos(F, "back_L2") - X[:, names.index("back_L2")], axis=0), axis=1).max()
    assert step < 6, step
    ok += 1
    print(f"no jump where the tracking takes over again (largest step {step:.1f} mm)")

    sure = p >= 0.8
    d = np.stack([np.linalg.norm(pos(F, m) - Y[:, j], axis=1) for j, m in enumerate(names)], 1)
    assert d[sure].max() < 1e-9 and (F["back_L2_likelihood"] == p[:, names.index("back_L2")]).all()
    assert F["back_L2_from_model"][20:36].min() == 1 and F["back_L2_from_model"][:20].max() == 0
    e = pos(F, "back_T8")[50] - X[50, half]
    assert 6 < e[0] < 14 and abs(F["back_T8_from_model"][50] - 0.5) < 1e-9, e
    ok += 1
    print(f"sure labels do not move; one of half trust goes half-way ({e[0]:.0f} of 20 mm left); the file says "
          "how much is the model's")

    q = p.copy()
    q[10:50] = 0.05                                               # nothing seen for 40 frames
    G, r = fill_from_model(table(names, Y, q), names, device="cpu")
    assert r["frames_left"] == 40 and np.allclose(pos(G, "back_L2")[10:50], Y[10:50, names.index("back_L2")])
    q = p.copy()
    q[22:30] = 0.05                                               # and for 8
    G, r = fill_from_model(table(names, Y, q), names, device="cpu")
    e = np.linalg.norm(pos(G, "head_back")[22:30] - X[22:30, names.index("head_back")], axis=1).max()
    assert r["frames_carried"] == 8 and e < 12, (r, e)
    ok += 1
    print(f"the whole rat lost for 8 frames: carried over ({e:.1f} mm); for 40: left alone")

    rng = np.random.default_rng(0)
    q, Z = np.full(p.shape, 0.99), X.copy()
    q[25:33, names.index("hip_left")] = 0.1
    Z[25:33] += rng.normal(0, 60, Z[25:33].shape)                 # labels no body has
    Z[..., 2] = np.maximum(Z[..., 2], 0)
    H, r = fill_from_model(table(names, Z, q), names, device="cpu")
    assert H["hip_left_from_model"].max() < 0.1 and np.abs(pos(H, "hip_left") - Z[:, names.index("hip_left")]).max() < 10
    ok += 1
    print("a body that does not fit the labels it has is not believed")

    from mufasa.pose3d.io import marker_names, write_pose3d
    from mufasa.pose3d.scene_models import load_model
    from mufasa.ui_qt.pose3d_viewer import load_pose3d
    with tempfile.TemporaryDirectory() as td:
        a = write_pose3d(table(names, Y, p), Path(td) / "a_3d.parquet", {"units": "mm"})
        b = write_pose3d(F, Path(td) / "b_3d.parquet", {"units": "mm"})
        assert sorted(marker_names(pd.read_parquet(b))) == sorted(names)
        A, B = load_pose3d(a), load_pose3d(b)
    j = names.index("back_L2")
    ma, mb = load_model("virtual_rodent", A, own_labels=False), load_model("virtual_rodent", B, own_labels=False)
    k = ma._col.index(A.names.index("back_L2"))
    ja, jb = A.names.index("back_L2"), B.names.index("back_L2")
    assert ma.trust(25)[k] == 0 and mb.trust(25)[k] == 1 and ma.trust(5)[k] == 1 and ja == jb
    P = ma._markers_world(ma.fit_frame(25)[0])[0][k]
    assert np.linalg.norm(P - X[25, j]) < 10, P - X[25, j]
    ok += 1
    print("the drawn rat is not pulled to an unsure label, and keeps to one the model placed")

    from mufasa.pose3d.pipeline import RunSettings
    from mufasa.tools.pose3d_cli import build_parser
    assert RunSettings().model_fill and build_parser().parse_args(["infer", "--no-model-fill"]).no_model_fill
    ok += 1
    print("on by default; mufasa-pose3d infer --no-model-fill turns it off")

    print(f"smoke_122mz_model_where_unsure: {ok}/8 checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
