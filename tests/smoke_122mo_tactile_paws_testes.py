"""Smoke test for patch 122mo — ``tactile_paws.py``: the testes, where the tracking has them.

User: "I will create a new fdlc project and revise the annotations. Can you add Testes as a label?"
(after "RH - probably tail/testicles" on a sitting rat's QC frame).

122ma's synthetic session (a rat walks, stands, walks back), with a ``testes`` marker on the midline
between the hips and the tail's base, and the testes pressing on the plates while it stands:

* with the marker, that contact is ``testes``; the paws' labels are as without it;
* without the marker (the tracking as before), it is not ``testes``: nothing changes for a rig
  without one;
* ``--testes`` names the marker; the report counts them.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import smoke_122ma_tactile_paws as S  # noqa: E402
import tactile_paws as TP  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


def add_testes(tf: Path, out: Path, name: str = "testes") -> pd.DataFrame:
    """The tracking with a testes marker halfway from the hips' midpoint to the tail's base."""
    t = pd.read_parquet(tf)
    w = t.pivot_table(index="frame", columns="bodypart", values=["x", "y"])
    hx = (w["x"]["hip_left"] + w["x"]["hip_right"]) / 2
    hy = (w["y"]["hip_left"] + w["y"]["hip_right"]) / 2
    te = pd.DataFrame({"frame": w.index, "individual": "single", "bodypart": name,
                       "x": hx + 0.5 * (w["x"]["tail_V6"] - hx), "y": hy + 0.5 * (w["y"]["tail_V6"] - hy),
                       "likelihood": 0.95})
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([t, te], ignore_index=True).to_parquet(out)
    return te.set_index("frame")


def press(tg: Path, out: Path, col: int, row: int, t0: float, t1: float) -> None:
    """The plates with a 2 × 2 taxel press at (col, row) from t0 to t1."""
    tab = pq.read_table(tg)
    df = tab.to_pandas()
    k = col // 64
    hid = TP.LAYOUT[k]
    cc, rr = np.meshgrid([col, col + 1], [row, row + 1])
    idx = S.board_index(rr.ravel(), cc.ravel() - 64 * k).astype(np.uint16)
    sel = ((df.board_id == hid) & (df.t > t0) & (df.t < t1)).to_numpy()
    df["pixel"] = [np.r_[np.asarray(p, np.uint16), idx] if s else p for p, s in zip(df.pixel, sel, strict=True)]
    df["value"] = [np.r_[np.asarray(v, np.uint16), np.full(4, 2200, np.uint16)] if s else v
                   for v, s in zip(df.value, sel, strict=True)]
    t2 = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(tab.schema.metadata)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t2, out)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stem = "thakorN-wl-rat9-20260301-120000"
        tf, tg, H, Hi, truth = S.simulate(td, stem, mirror=False, seed=1)
        _, meta = TP.load_tactile(tg)
        cam_t = np.asarray(meta["cameras"]["1"]["frame_timestamps"])
        f_mid = int(np.searchsorted(cam_t, 3.5))
        tf2 = td / "with" / tf.name
        te = add_testes(tf, tf2)
        c, r = TP.apply_h(Hi, np.array([[te.x[f_mid], te.y[f_mid]]]))[0]
        col, row = int(round(c)), int(round(r))
        tg2 = td / "plates" / tg.name
        press(tg, tg2, col, row, 3.0, 4.0)
        with_ = TP.run_session(tf2, tg2, out_dir=td / "o1", qc=True)
        without = TP.run_session(tf, tg2, out_dir=td / "o2", qc=False)
        d1, _ = TP.read_paws(td / "o1" / f"{stem}.cam1.paws.parquet")
        d2, _ = TP.read_paws(td / "o2" / f"{stem}.cam1.paws.parquet")

        def the_press(d):
            q = d[(d.t_on > 2.9) & (d.t_on < 3.1)]
            if q.empty:
                return None
            return q.iloc[int(np.argmin(np.hypot(q.col - col, q.row - row)))]
        p1, p2 = the_press(d1), the_press(d2)
        check(f"with a testes marker, the press under it is 'testes' ({p1.paw if p1 is not None else None}); the "
              f"report counts it ({with_.get('testes')})", p1 is not None and p1.paw == "testes"
              and with_.get("testes", 0) >= 1)
        check(f"without the marker it is not ({p2.paw if p2 is not None else None}): a rig without one is unchanged",
              p2 is not None and p2.paw != "testes" and without.get("testes", 0) == 0)
        k1 = d1[d1.contact != p1.contact].set_index(["t_on", "col", "row"]).paw
        k2 = d2[d2.contact != p2.contact].set_index(["t_on", "col", "row"]).paw
        common = k1.index.intersection(k2.index)
        same = (k1.loc[common] == k2.loc[common]).mean()
        check(f"the other contacts keep their labels ({same:.0%} of {len(common)})", len(common) > 20 and same == 1.0)
        out = io.StringIO()
        tf3 = td / "named" / tf.name
        add_testes(tf, tf3, name="scrotum")
        with redirect_stdout(out), redirect_stderr(out):
            rc = TP.main([str(tf3), "--tactile", str(tg2), "--out", str(td / "o3"), "--testes", "scrotum", "--no-qc"])
        d3, _ = TP.read_paws(td / "o3" / f"{stem}.cam1.paws.parquet")
        p3 = the_press(d3)
        check(f"--testes names the marker; the line counts them ({out.getvalue().strip().splitlines()[0][:90]}…)",
              rc == 0 and p3 is not None and p3.paw == "testes" and "testes 1" in out.getvalue())
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mo_tactile_paws_testes: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
