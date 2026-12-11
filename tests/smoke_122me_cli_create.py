"""Smoke test for patch 122me — ``mufasa create``.

User: "take care of the loose ends" (a ``mufasa create`` command was one of them).

Each case runs as ``mufasa create …`` would, in a private home folder:

* ``--rig``: a FreeDLC-style rig file (``body_parts``, ``[skeleton]``, ``[[pose.segments]]``,
  ``[pose.kinematics]``) gives the project those body parts, skeleton, segments and root, and the
  Kalman smoother's ``layout_from_config`` takes the rig's segments;
* a rig whose segments name a marker that is not a body part is refused, and nothing is written;
* ``--body-parts`` (spaces and commas), ``--preset`` by row and by name (with its animal count),
  ``--preset list``, ``--dry-run``, ``--from-pose`` (a FreeDLC parquet);
* an existing project is never overwritten; ``mufasa help`` lists ``create``; no Qt is imported.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


tmp = Path(tempfile.mkdtemp())
home = tmp / "home"
home.mkdir()
ENV = {**os.environ, "HOME": str(home), "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
       "XDG_DATA_HOME": str(home / ".local" / "share"), "XDG_CONFIG_HOME": str(home / ".config")}


def mufasa(*args: str) -> tuple[int, str, str]:
    r = subprocess.run([sys.executable, "-m", "mufasa.cli.workbench_launcher", *args], cwd=str(tmp),
                       env=ENV, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout, r.stderr


def toml(p: Path) -> dict:
    with open(p, "rb") as f:
        return tomllib.load(f)


BPS = ["nose", "head", "neck", "back", "hip_l", "hip_r", "tail"]
RIG = """name = "Mini"
body_parts = ["nose", "head", "neck", "back", "hip_l", "hip_r", "tail"]

[pose.kinematics]
root = "trunk"

[[pose.segments]]
name = "trunk"
markers = ["back", "hip_l", "hip_r"]

[[pose.segments]]
name = "neck"
parent = "trunk"
markers = ["neck"]

[[pose.segments]]
name = "head"
parent = "neck"
markers = ["head", "nose"]

[[pose.segments]]
name = "tail"
parent = "trunk"
markers = ["tail"]

[skeleton]
nodes = ["nose", "head", "neck", "back", "hip_l", "hip_r", "tail"]
edges = [["nose", "head"], ["head", "neck"], ["neck", "back"], ["back", "hip_l"], ["back", "hip_r"],
         ["hip_l", "hip_r"], ["back", "tail"]]
"""
rig = tmp / "Mini.toml"
rig.write_text(RIG)

# ---- --rig -----------------------------------------------------------------------------------
rc, out, err = mufasa("create", "rigged", "--in", str(tmp), "--rig", str(rig), "--behaviours", "rear", "groom")
cfg = tmp / "rigged" / "project.toml"
check("--rig: created", rc == 0 and cfg.is_file() and "created" in out)
d = toml(cfg) if cfg.is_file() else {}
check("--rig: summary", "segments       4, root trunk" in out and "skeleton       7 edges" in out)
check("--rig: segments copied", [s["name"] for s in d.get("pose", {}).get("segments", [])] == ["trunk", "neck", "head", "tail"])
check("--rig: kinematic root copied", d.get("pose", {}).get("kinematics", {}).get("root") == "trunk")
check("--rig: skeleton copied", d.get("skeleton", {}).get("nodes") == BPS and len(d["skeleton"]["edges"]) == 7)
check("--rig: behaviours", d.get("classifiers", {}).get("targets") == ["rear", "groom"])
check("--rig: folders", all((tmp / "rigged" / f).is_dir() for f in ("sources", "derived", "models", "logs")))
rc, out, err = mufasa("project", str(tmp / "rigged"))
check("project summary: 7 body parts", rc == 0 and "body parts      7: nose, head" in out)
from mufasa.data_processors.kalman_pose_smoother_v2 import layout_from_config  # noqa: E402

lay = layout_from_config(str(cfg))
check("smoother takes the rig's segments", [s.name for s in lay.segments] == ["trunk", "neck", "head", "tail"])

rc, out, err = mufasa("create", "rigged", "--in", str(tmp), "--rig", str(rig))
check("existing project refused", rc == 2 and "already holds a project" in err)

bad = tmp / "Bad.toml"
bad.write_text(RIG.replace('markers = ["tail"]', 'markers = ["tail_tip"]'))
rc, out, err = mufasa("create", "bad", "--in", str(tmp), "--rig", str(bad))
check("rig with an unknown marker refused", rc == 2 and "tail_tip" in err and not (tmp / "bad").exists())

# ---- --body-parts, --preset, --dry-run --------------------------------------------------------
rc, out, err = mufasa("create", "named", "--in", str(tmp), "--body-parts", "nose,tail", "ear_l", "ear_r",
                      "--file-type", "csv")
d = toml(tmp / "named" / "project.toml") if rc == 0 else {}
check("--body-parts: created", rc == 0 and "4 from --body-parts: nose, tail, ear_l, ear_r" in out)
check("--body-parts: no skeleton or segments", "skeleton" not in d and "segments" not in d.get("pose", {}))
rc, out, err = mufasa("project", str(tmp / "named"))
check("--body-parts: csv, 4 body parts", "import format   csv" in out and "body parts      4: nose, tail, ear_l, ear_r" in out)

rc, out, err = mufasa("create", "x", "--preset", "list")
check("--preset list", rc == 0 and "1 animal; 7 body-parts" in out and not (tmp / "x").exists())
rc, out, err = mufasa("create", "p7", "--in", str(tmp), "--preset", "1", "--dry-run")
check("--dry-run writes nothing", rc == 0 and "dry run" in out and "Ear_left, Ear_right, Nose" in out
      and not (tmp / "p7").exists())
rc, out, err = mufasa("create", "p8", "--in", str(tmp), "--preset", "2 animals; 8 body-parts")
rc2, out2, _ = mufasa("project", str(tmp / "p8"))
check("--preset by name: its animal count", rc == 0 and "animals         2" in out2 and "Nose_2" in out2)
rc, out, err = mufasa("create", "p9", "--in", str(tmp), "--preset", "no such preset")
check("unknown preset refused", rc == 2 and "no preset" in err)
rc, out, err = mufasa("create", "p10", "--in", str(tmp))
check("a body-part source is required", rc == 2 and not (tmp / "p10").exists())

# ---- --from-pose ------------------------------------------------------------------------------
rows = [{"frame": f, "individual": "animal0", "bodypart": bp, "x": 1.0 + i, "y": 2.0, "likelihood": 0.9}
        for f in range(5) for i, bp in enumerate(BPS)]
pose = tmp / "clip.fdlc.parquet"
pd.DataFrame(rows).to_parquet(pose)
rc, out, err = mufasa("create", "posed", "--in", str(tmp), "--from-pose", str(pose))
rc2, out2, _ = mufasa("project", str(tmp / "posed"))
check("--from-pose: its body parts", rc == 0 and "body parts      7: nose, head, neck" in out2)

# ---- help, no Qt -------------------------------------------------------------------------------
rc, out, err = mufasa("help")
check("help lists create", rc == 0 and "create" in out)
rc, out, err = mufasa("help", "create")
check("help create: its options", rc == 0 and "--rig" in out and "--from-pose" in out)
r = subprocess.run([sys.executable, "-c", "import sys; from mufasa.cli.commands import main; "
                    f"main(['create', 'q', '--in', {str(tmp)!r}, '--rig', {str(rig)!r}]); "
                    "print(any(m.startswith(('PySide', 'PyQt', 'qtpy')) for m in sys.modules))"],
                   env=ENV, capture_output=True, text=True, timeout=300)
check("no Qt imported", r.stdout.strip().endswith("False"))

passed = sum(ok for _, ok in checks)
for name, ok in checks:
    if not ok:
        print(f"FAIL {name}")
print(f"smoke_122me_cli_create: {passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
