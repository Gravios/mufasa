"""Smoke test for patch 122mf — mufasa keeps the shared command-line lexicon (cli-lexicon 1).

User: "standardize the commands across the projects" (fk, fdlc, ndm and mufasa); the lexicon is its own
repository, github.com/Gravios/cli-lexicon.

* `cli-lexicon check --table mufasa.cli.commands:COMMANDS --declare cli-lexicon.toml`: no error; the
  same check with `completion` taken out of the table finds the missing verb (the control);
* `mufasa completion bash|zsh`: scripts the shells parse, stamped with mufasa's version; in bash
  `mufasa run all --f<TAB>` offers --from/--force/--fps/--frames and `mufasa run <TAB>` the steps;
* macOS: the bash script has nothing bash 3.2 lacks; `mufasa completion powershell`, and its lookup
  (cli-lexicon's, in Python) completes as bash does;
* `mufasa install completion --dry-run` writes nothing (and the old form, `mufasa completion install`, still
  does, with a note); `install completion --shell bash` writes the script in the
  private home and `doctor` reports it;
* `mufasa version --json`; `mufasa help install`; no Qt imported.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


tmp = Path(tempfile.mkdtemp(prefix="mufasa-122mf-"))
home = tmp / "home"
home.mkdir()
ENV = {**os.environ, "HOME": str(home), "SHELL": "/bin/bash",
       "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
       "XDG_DATA_HOME": str(home / ".local" / "share"), "XDG_CONFIG_HOME": str(home / ".config")}


def mufasa(*args: str) -> tuple[int, str, str]:
    r = subprocess.run([sys.executable, "-m", "mufasa.cli.workbench_launcher", *args], cwd=str(tmp),
                       env=ENV, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout, r.stderr


def lexicon_check(table: str, declare: Path) -> tuple[int, str]:
    code = ("import sys; from cli_lexicon.cli import main; "
            f"sys.exit(main(['check', '--table', {table!r}, '--declare', {str(declare)!r}]))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp), env=ENV, capture_output=True, text=True,
                       timeout=300)
    return r.returncode, r.stdout + r.stderr


try:
    from cli_lexicon import completion as engine
except ImportError:
    print("smoke_122mf_cli_lexicon: cli-lexicon is not installed (pip install "
          "git+https://github.com/Gravios/cli-lexicon.git)")
    sys.exit(1)

# the lexicon
rc, out = lexicon_check("mufasa.cli.commands:COMMANDS", REPO / "cli-lexicon.toml")
check("lexicon: no error", rc == 0 and "0 error(s)" in out)
(tmp / "nocompletion.py").write_text(
    "from mufasa.cli.commands import COMMANDS as ALL\n"
    "COMMANDS = {k: v for k, v in ALL.items() if k != 'completion'}\n", encoding="utf-8")
ENV["PYTHONPATH"] = str(tmp) + os.pathsep + ENV["PYTHONPATH"]
rc, out = lexicon_check("nocompletion:COMMANDS", REPO / "cli-lexicon.toml")
check("lexicon control: without completion an error", rc != 0 and "completion" in out)

# the scripts
rc, bash_text, _ = mufasa("completion", "bash")
check("completion bash: a script", rc == 0 and "_mufasa_complete" in bash_text)
script = tmp / "mufasa.bash"
script.write_text(bash_text, encoding="utf-8")
r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
check("completion bash: bash parses it", r.returncode == 0)
probe = (f". {script}\n"
         "t(){ COMP_WORDS=(\"$@\"); COMP_CWORD=$((${#COMP_WORDS[@]}-1)); COMPREPLY=(); "
         "_mufasa_complete mufasa \"${COMP_WORDS[-1]}\" \"${COMP_WORDS[-2]}\"; echo \"${COMPREPLY[*]}\"; }\n"
         "t mufasa run all --f\nt mufasa run ''\nt mufasa ''\n")
r = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, timeout=60)
lines = r.stdout.splitlines() + ["", "", ""]
check("bash: run all --f", set(lines[0].split()) == {"--from", "--force", "--fps", "--frames"})
check("bash: run's steps", {"all", "calibrate", "heights", "dynamics"} <= set(lines[1].split()))
check("bash: the commands", {"completion", "install", "version", "doctor", "run"} <= set(lines[2].split()))
rc, zsh_text, _ = mufasa("completion", "zsh")
check("completion zsh: a script", rc == 0 and zsh_text.startswith("#compdef"))
if shutil.which("zsh"):
    zs = tmp / "_mufasa"
    zs.write_text(zsh_text, encoding="utf-8")
    check("completion zsh: zsh parses it", subprocess.run(["zsh", "-n", str(zs)]).returncode == 0)
check("macOS: nothing bash 3.2 lacks", engine.bash32_problems(bash_text) == [])
rc, ps_text, _ = mufasa("completion", "powershell")
check("completion powershell: a script", rc == 0 and ps_text.startswith("# powershell completion for mufasa")
      and "-CommandName @('mufasa', 'mufasa.exe')" in ps_text)
data = json.loads(ps_text.split("@'\n", 1)[1].split("\n'@", 1)[0])
check("powershell lookup: run all --f",
      {x[0] for x in engine.complete(data, ["mufasa", "run", "all", "--f"], 3)} == {"--from", "--force", "--fps", "--frames"})
check("powershell lookup: list's subjects", "models" in [x[0] for x in engine.complete(data, ["mufasa", "list", ""], 2)])
rc, out, _ = mufasa("completion", "fish")
check("completion fish: refused (exit 2)", rc == 2)

# installing
rc, out, err = mufasa("install", "completion", "--dry-run")
target = home / ".local" / "share" / "bash-completion" / "completions" / "mufasa"
check("install completion --dry-run: says, writes nothing",
      rc == 0 and "would write" in out and not target.exists() and not err)
rc, out, err = mufasa("completion", "install", "-n")
check("completion install (the old form): works, with a note",
      rc == 0 and "would write" in out and "is now `mufasa install completion`" in err and not target.exists())
rc, out, _ = mufasa("install", "completion", "--shell", "bash")
check("install completion: the script in the home", rc == 0 and target.is_file())
rc, out, _ = mufasa("install", "plugins")
check("install: anything else refused (exit 2)", rc == 2)
rc, out, _ = mufasa("doctor", "--json")
rows = {r["check"]: r["result"] for r in json.loads(out or "[]")} if out.strip().startswith("[") else {}
check("doctor: the completion", str(target) in rows.get("completion", ""))

# version, help, no Qt
rc, out, _ = mufasa("version", "--json")
try:
    v = json.loads(out)
except ValueError:
    v = {}
check("version --json", rc == 0 and v.get("tool") == "mufasa" and v.get("version"))
rc, out, _ = mufasa("help", "install")
check("help install: its options", rc == 0 and "completion" in out and "--dry-run" in out and "--shell" in out)
r = subprocess.run([sys.executable, "-c", "import sys; from mufasa.cli.commands import main; "
                    "main(['completion', 'bash']); "
                    "print(any(m.startswith(('PySide', 'PyQt', 'qtpy')) for m in sys.modules))"],
                   env=ENV, capture_output=True, text=True, timeout=300)
check("no Qt imported", r.stdout.strip().endswith("False"))

shutil.rmtree(tmp, ignore_errors=True)
passed = sum(ok for _, ok in checks)
for name, ok in checks:
    if not ok:
        print(f"FAIL {name}")
print(f"smoke_122mf_cli_lexicon: {passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
