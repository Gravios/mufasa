"""Smoke test for patch 122mq — ``scripts/estimate_testes.py``: the testes in every frame from the hips and
the tail's base; ``tactile_paws.py`` uses the estimate when the tracking has no testes.

User: "Estimate them, I can reposition them as necessary" (the testes, for a pose model of the 15-marker rig).

* the offset (``f`` along hips → tail base, ``g`` across) recovered from labels and the estimate placed
  through it, the animal's left found from the hips;
* with a FreeDLC project: fitted from a session's own labels, pooled for one with too few, the default
  with none; proposals only on labelled frames without the testes, in the video's pixels; the commands;
* ``tactile_paws.py``: the estimate beside the tracking stands in for a testes marker (a sitting rat's
  press under it is ``testes``), recorded in the metadata; a folder's run does not take it for tracking.
"""
from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import estimate_testes as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def tracking(T=300, seed=0) -> pd.DataFrame:
    """A long-layout tracking of hips and tail base, turning, with the hips 30 px apart."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    a = 0.02 * t
    c = np.c_[300 + 80 * np.cos(a / 3), 180 + 40 * np.sin(a / 2)]
    h = np.c_[np.cos(a), np.sin(a)]                                  # heading
    left = np.c_[-h[:, 1], h[:, 0]]
    pts = {"hip_left": c + 15 * left, "hip_right": c - 15 * left, "tail_V6": c - 40 * h, "back_T4": c + 60 * h}
    rows = []
    for k, p in pts.items():
        p = p + rng.normal(0, 0.3, p.shape)
        rows.append(pd.DataFrame({"frame": t, "individual": "single", "bodypart": k, "x": p[:, 0], "y": p[:, 1],
                                  "likelihood": 0.95}))
    return pd.concat(rows, ignore_index=True)


def run(args) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        rc = E.main([str(x) for x in args])
    return rc, out.getvalue()


def main() -> int:
    tr = tracking()
    w = tr.pivot_table(index="frame", columns="bodypart", values=["x", "y", "likelihood"])
    wide = pd.DataFrame({"frame": w.index})
    for m in ("hip_left", "hip_right", "tail_V6"):
        wide[f"{m}_x"], wide[f"{m}_y"], wide[f"{m}_p"] = w["x"][m].to_numpy(), w["y"][m].to_numpy(), \
            w["likelihood"][m].to_numpy()
    H, U, ln, n, lk = E.frame_axes(wide)
    true = E.estimate(H, U, ln, n, 0.4, 0.1)
    fo, go = E.fit_offsets(H, U, ln, n, true)
    hl = wide[["hip_left_x", "hip_left_y"]].to_numpy() - H
    check(f"the offset recovered from labels (f {np.median(fo):.3f}, g {np.median(go):.3f}; true 0.4, 0.1), the "
          f"left toward hip_left", abs(np.median(fo) - 0.4) < 1e-6 and abs(np.median(go) - 0.1) < 1e-6
          and (np.einsum("ij,ij->i", hl, n) > 0).all())

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        vids = td / "video"
        vids.mkdir()
        stems = ["thakorN-wl-rat1-20260301-120000", "thakorN-wl-rat2-20260301-120000", "thakorN-wl-rat3-20260301-120000"]
        proj = td / "proj"
        (proj / "sources" / "videos" / "original").mkdir(parents=True)
        for k, s in enumerate(stems):
            t_ = tracking(seed=k)
            t_.to_parquet(vids / f"{s}.cam1-triplet.fdlc.parquet")
            vid = s.lower() + "-cam1-triplet"
            (proj / "sources" / "videos" / "original" / f"{vid}.toml").write_text(
                f'video_id = "{vid}"\nsource_path = "/x/{s}.cam1-triplet.mp4"\nwidth = 1920\n')
            ann = proj / "sources" / "annotations" / vid
            ann.mkdir(parents=True)
            ww = t_.pivot_table(index="frame", columns="bodypart", values=["x", "y"])
            wd = pd.DataFrame({"frame": ww.index, "hip_left_x": ww["x"]["hip_left"].to_numpy(),
                               "hip_left_y": ww["y"]["hip_left"].to_numpy(), "hip_right_x": ww["x"]["hip_right"].to_numpy(),
                               "hip_right_y": ww["y"]["hip_right"].to_numpy(), "tail_V6_x": ww["x"]["tail_V6"].to_numpy(),
                               "tail_V6_y": ww["y"]["tail_V6"].to_numpy(), "hip_left_p": 1.0, "hip_right_p": 1.0,
                               "tail_V6_p": 1.0})
            Hk, Uk, lk_, nk, _ = E.frame_axes(wd)
            te = E.estimate(Hk, Uk, lk_, nk, 0.35, -0.05)
            labelled = list(range(10, 300, 20))                         # 15 frames labelled
            n_te = {0: 8, 1: 2, 2: 0}[k]                                # testes on 8, 2, none
            rows = []
            for i, f in enumerate(labelled):
                rows.append((f"img{f:04d}.png", "single", "hip_left", wd.hip_left_x[f] * 3, wd.hip_left_y[f] * 3))
                if i < n_te:
                    rows.append((f"img{f:04d}.png", "single", "testes", te[f, 0] * 3, te[f, 1] * 3))
            pd.DataFrame(rows, columns=["image", "individual", "bodypart", "x", "y"]).to_parquet(ann / "labels.parquet")
        rc, out = run([vids, "--project", proj, "--out", td / "o", "--min-labels", "5"])
        fit = pd.read_csv(td / "o" / "testes_fit.csv").set_index("session")
        check(f"fitted from a session's own labels (rat1: f {fit.f[stems[0]]}, {fit['from'][stems[0]]}), pooled for one "
              f"with too few (rat2: {fit['from'][stems[1]]}), the same pool for one with none (rat3: f {fit.f[stems[2]]})",
              rc == 0 and abs(fit.f[stems[0]] - 0.35) < 0.01 and fit["from"][stems[0]].startswith("its 8")
              and fit["from"][stems[1]].startswith("pooled, 10") and abs(fit.f[stems[2]] - 0.35) < 0.01)
        p1 = pd.read_parquet(td / "o" / f"{stems[0]}.testes.propose.fdlc.parquet")
        est1 = pd.read_parquet(td / "o" / f"{stems[0]}.cam1-triplet.testes.fdlc.parquet").set_index("frame")
        f0 = int(p1.frame.iloc[0])
        sh = (td / "o" / "testes_import.sh").read_text()
        check(f"proposals only on labelled frames without the testes ({sorted(p1.frame)[:3]}…, {len(p1)} of 15), in "
              f"the video's pixels (×3); every frame estimated ({len(est1)}); the import commands",
              len(p1) == 7 and not set(p1.frame) & set(range(10, 170, 20)) and abs(p1.x.iloc[0] - 3 * est1.x[f0]) < 1e-6
              and len(est1) == 300 and sh.count("fdlc import labels") == 3 and "--propose" in sh)
        rc2, out2 = run([vids, "--out", td / "o2"])
        fit2 = pd.read_csv(td / "o2" / "testes_fit.csv")
        check("without a project: the default offset (0.5 along, 0 across)",
              rc2 == 0 and (fit2.f == 0.5).all() and (fit2.g == 0).all() and (fit2["from"] == "default").all())

    # tactile_paws with the estimate beside the tracking
    import smoke_122ma_tactile_paws as S
    import smoke_122mo_tactile_paws_testes as T
    import tactile_paws as TP
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stem = "thakorN-wl-rat9-20260301-120000"
        tf, tg, H_, Hi, _ = S.simulate(td, stem, mirror=False, seed=1)
        _, meta = TP.load_tactile(tg)
        cam_t = np.asarray(meta["cameras"]["1"]["frame_timestamps"])
        te = T.add_testes(tf, td / "tmp" / tf.name)                    # where the testes are (the truth here)
        f_mid = int(np.searchsorted(cam_t, 3.5))
        c, r = TP.apply_h(Hi, np.array([[te.x[f_mid], te.y[f_mid]]]))[0]
        tg2 = td / "plates" / tg.name
        T.press(tg, tg2, int(round(c)), int(round(r)), 3.0, 4.0)
        sib = tf.with_name(tf.name[: -len(".fdlc.parquet")] + ".testes.fdlc.parquet")
        te.reset_index().to_parquet(sib)
        o = io.StringIO()
        with redirect_stdout(o), redirect_stderr(o):
            rc3 = TP.main([str(tf.parent), "--tactile-root", str(td / "plates"), "--out", str(td / "o3"), "--no-qc"])
        d, info = TP.read_paws(td / "o3" / f"{stem}.cam1.paws.parquet")
        q = d[(d.t_on > 2.9) & (d.t_on < 3.1)]
        p = q.iloc[int(np.argmin(np.hypot(q.col - c, q.row - r)))]
        check(f"tactile_paws: the estimate beside the tracking stands in for the marker (the press: {p.paw}; "
              f"'{Path(str(info.get('testes_from'))).name}'); a folder's run takes one tracking file "
              f"({o.getvalue().strip().splitlines()[-1]})",
              rc3 == 0 and p.paw == "testes" and str(info.get("testes_from", "")).endswith(".testes.fdlc.parquet")
              and "1 done, 0 skipped, 0 failed" in o.getvalue())
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mq_estimate_testes: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
