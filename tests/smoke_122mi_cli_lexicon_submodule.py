"""Smoke test for patch 122mi — cli-lexicon is a submodule (external/cli-lexicon), pinned to the same commit.

User: "update the documentation in each including how to download and update the submodule".

* `cli-lexicon pin --check`: pyproject.toml pins cli-lexicon to the commit mufasa records for the
  submodule;
* control: a repository with the same submodule commit and a stale pin fails the check;
* .gitmodules names the submodule's path and GitHub URL.

It runs the submodule's cli-lexicon when it is checked out, else an installed one (0.7.0 or newer);
with neither, or outside a git checkout, it says SKIP and passes.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUB = REPO / "external" / "cli-lexicon"
checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")


def pin_check(repo: Path):
    if not (repo / ".git").exists() or not shutil.which("git"):
        return None
    env = dict(os.environ)
    if (SUB / "src" / "cli_lexicon").is_dir():
        env["PYTHONPATH"] = f"{SUB / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}"
    r = subprocess.run([sys.executable, "-m", "cli_lexicon", "pin", "--check", "--repo", str(repo)],
                       capture_output=True, text=True, env=env, check=False)
    if r.returncode == 2 or "No module named" in r.stderr:
        return None
    return r.returncode, r.stdout + r.stderr


modules = (REPO / ".gitmodules").read_text() if (REPO / ".gitmodules").is_file() else ""
check(".gitmodules: external/cli-lexicon from GitHub",
      "path = external/cli-lexicon" in modules and "url = https://github.com/Gravios/cli-lexicon.git" in modules)

got = pin_check(REPO)
if got is None:
    print("SKIP the pin check: not a git checkout, or no cli-lexicon >= 0.7.0 "
          "(git submodule update --init external/cli-lexicon)")
else:
    check(f"pyproject.toml pins the submodule's commit ({got[1].strip()})", got[0] == 0)
    sha = subprocess.run(["git", "-C", str(REPO), "ls-files", "--stage", "--", "external/cli-lexicon"],
                         capture_output=True, text=True, check=True).stdout.split()[1]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "init", "-q", tmp], check=True)
        subprocess.run(["git", "-C", tmp, "update-index", "--add", "--cacheinfo",
                        f"160000,{sha},external/cli-lexicon"], check=True)
        Path(tmp, "pyproject.toml").write_text(
            'dependencies = ["cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git@0000000"]\n')
        stale = pin_check(Path(tmp))
    check("control: a stale pin fails", stale is not None and stale[0] == 1 and "pinned to 0000000" in stale[1])

passed = sum(ok for _, ok in checks)
print(f"smoke_122mi_cli_lexicon_submodule: {passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
