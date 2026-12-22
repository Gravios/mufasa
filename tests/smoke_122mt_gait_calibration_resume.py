"""Smoke test for patch 122mt — tactile_gait_calibration.py keeps an earlier run's state under ``--overwrite``.

User's rerun ``--stages fit,refit,score,report --overwrite`` stopped in the score stage with "No objects
to concatenate". With ``--overwrite``, the earlier ``sessions.csv`` was not read: every session's camera
file and its 3-D and default-gait statuses were empty, so the score stage found no session to score, and
the refit stage had already saved them empty.

Now ``--overwrite`` redoes only the stages asked; the rest of the state carries over, and statuses an
earlier run saved empty are recovered from the files it left.
"""
from __future__ import annotations

import io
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


def main() -> int:
    import smoke_122ma_tactile_paws as S
    import tactile_paws as TP
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stem = "thakorN-wl-rat9-20260301-120000"
        tf, tg, _H, _Hi, _t = S.simulate(td, stem, mirror=False, seed=1)
        TP.run_session(tf, tg, out_dir=td / "paws", qc=False)
        cal = td / "cal"
        rc, _ = run(td / "paws", "--out", cal, "--stages", "cameras", "--camera-height", "600")
        for d, name in (("pose3d", f"{stem}_3d.parquet"), ("gait", f"{stem}.default_gait.parquet")):
            (cal / d).mkdir(exist_ok=True)
            (cal / d / name).write_bytes(b"")                       # what the 3-D and gait stages leave
        ses = pd.read_csv(cal / "sessions.csv")
        ses["pose3d_status"], ses["default_status"], ses["split"] = "ok", "ok", "test"
        ses.to_csv(cal / "sessions.csv", index=False)

        rc2, _ = run(td / "paws", "--out", cal, "--stages", "cameras", "--camera-height", "600", "--overwrite")
        s2 = pd.read_csv(cal / "sessions.csv").fillna("")
        check(f"a stage rerun with --overwrite keeps the rest of the earlier state: split {s2.split[0]!r}, 3-D "
              f"{s2.pose3d_status[0]!r}, default gait {s2.default_status[0]!r}, camera set",
              rc == 0 and rc2 == 0 and s2.split[0] == "test" and s2.pose3d_status[0] == "ok"
              and s2.default_status[0] == "ok" and s2.camera_file[0].endswith(".camera.toml"))

        bad = s2.copy()                                              # as the user's rerun saved it
        bad["camera_file"], bad["pose3d_status"], bad["default_status"] = "", "", ""
        bad.to_csv(cal / "sessions.csv", index=False)
        S3 = pd.read_csv(cal / "sessions.csv")
        for c in ("camera_file", "pose3d_status", "default_status", "fitted_status"):
            S3[c] = S3[c].fillna("").astype(str)
        n = C.recover_status(S3, cal)
        check(f"statuses saved empty recovered from the files left: {n} filled (camera, 3-D, default gait), the "
              f"fitted gait, which has no file, left empty",
              n == 3 and S3.camera_file[0].endswith(".camera.toml") and S3.pose3d_status[0] == "ok"
              and S3.default_status[0] == "ok" and S3.fitted_status[0] == "")
        rc3, out3 = run(td / "paws", "--out", cal, "--stages", "cameras", "--camera-height", "600", "--overwrite")
        s3 = pd.read_csv(cal / "sessions.csv").fillna("")
        check("a run over such a sessions.csv repairs it", rc3 == 0 and s3.default_status[0] == "ok"
              and s3.pose3d_status[0] == "ok")
        (cal / "gait" / f"{stem}.default_gait.parquet").unlink()
        s4 = s3.copy()
        s4["default_status"] = ""
        s4.to_csv(cal / "sessions.csv", index=False)
        rc4, out4 = run(td / "paws", "--out", cal, "--stages", "score")
        check(f"the score stage with no session to score says so, not a traceback (exit {rc4})",
              rc4 not in (0, None) and "no session" in out4 and "Traceback" not in out4)
    return report()


def report() -> int:
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    n_ok = sum(ok for _, ok in checks)
    print(f"smoke_122mt_gait_calibration_resume: {n_ok}/{len(checks)} checks passed")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
