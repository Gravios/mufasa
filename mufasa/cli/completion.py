"""Tab completion for `mufasa` (bash, zsh; PowerShell's pwsh too), on the shared engine of cli-lexicon.

The commands come from their own parsers: each command in `commands.COMMANDS` is run with no arguments
and argparse's parse_args intercepted (so it builds its parser and stops), `mufasa run all` from
`run._all_parser()`, and the other steps of `mufasa run` from the parser of mufasa-pose3d.  Values
complete as files or folders by what the option names; nothing else needs mufasa's own shell code (and
PowerShell's script needs no `values` function).  The bash script runs on macOS's bash 3.2 too.
"""
from __future__ import annotations

import argparse
import contextlib
import io

from cli_lexicon import completion as engine

FILE_HINTS = ("pose", "camera", "muscles", "animal", "video", "model", "file", "path", "rig", "calib",
              "config", "osim", "c3d", "json", "toml", "csv", "out")
DIR_HINTS = ("dir", "folder", "root")
SHELLS = engine.SHELLS


def kind_of(prog, dest, help_text, metavar, positional):
    """What a value completes to: a folder, a file, or nothing."""
    d = (dest or "").lower()
    if d in ("project", "project_dir"):
        return engine.FILES                       # project.toml, or a folder in the project
    if any(h in d for h in DIR_HINTS):
        return engine.DIRS
    if any(h in d for h in FILE_HINTS):
        return engine.FILES
    return engine.NOTHING


class _Captured(Exception):
    def __init__(self, parser):
        super().__init__("captured")
        self.parser = parser


def parser_of(fn):
    """The parser `fn([])` builds, or None (a command without options)."""
    real = (argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args)

    def grab(self, *a, **k):
        raise _Captured(self)
    argparse.ArgumentParser.parse_args = grab
    argparse.ArgumentParser.parse_known_args = grab
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fn([])
    except _Captured as c:
        return c.parser
    except BaseException:                         # noqa: BLE001 - it needed more than no arguments
        return None
    finally:
        argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = real
    return None


def _run_command():
    from mufasa.cli import run
    cmd = engine.Command(path=["mufasa", "run"], help="the 3-D pipeline")
    cmd.options.append(engine.Option(["-h", "--help"], "the steps", False, False, engine.NOTHING))
    cmd.subcommands.append((["all"], engine.describe(run._all_parser(), ["mufasa", "run", "all"], kind_of,
                                                     "the chain for one video")))
    try:
        from mufasa.tools import pose3d_cli
        sub = next(a for a in pose3d_cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
        tools = sub.choices
    except Exception:                             # noqa: BLE001 - mufasa-pose3d not importable: names only
        tools = {}
    for step, (tool, what) in run.STEPS.items():
        if step == "calibrate":
            cal = engine.Command(path=["mufasa", "run", "calibrate"], help=what)
            for name, t in run.CALIBRATE.items():
                cal.subcommands.append(([name], engine.describe(tools[t], ["mufasa", "run", "calibrate", name],
                                                                kind_of, name) if t in tools
                                        else engine.Command(path=["mufasa", "run", "calibrate", name])))
            cmd.subcommands.append((["calibrate"], cal))
        elif tool in tools:
            cmd.subcommands.append(([step], engine.describe(tools[tool], ["mufasa", "run", step], kind_of, what)))
        else:
            cmd.subcommands.append(([step], engine.Command(path=["mufasa", "run", step], help=what)))
    return cmd


def tree():
    """mufasa as a Command tree."""
    from mufasa.cli import commands
    root = engine.Command(path=["mufasa"], help="rodent pose and behaviour analysis")
    root.options += [engine.Option(["-h", "--help"], "the commands", False, False, engine.NOTHING),
                     engine.Option(["-V", "--version"], "mufasa's version", False, False, engine.NOTHING),
                     engine.Option(["-p", "--project"], "open the workbench on this project", True, False,
                                   engine.FILES),
                     engine.Option(["--no-auto-discover"], "no project.toml from the folders above", False, False,
                                   engine.NOTHING),
                     engine.Option(["--no-recent"], "no project from the recent list", False, False, engine.NOTHING)]
    for name, (fn, what) in commands.COMMANDS.items():
        if name == "run":
            cmd = _run_command()
        else:
            p = parser_of(fn)
            cmd = (engine.describe(p, ["mufasa", name], kind_of, what) if p is not None
                   else engine.Command(path=["mufasa", name], help=what))
        if name == "help":
            cmd.positionals = [engine.Positional("command", "a command", "?", engine.words(commands.COMMANDS))]
        cmd.help = what
        root.subcommands.append(([name], cmd))
    return root


def spec():
    from mufasa.cli.commands import version
    return engine.Spec(tool="mufasa", display="mufasa", version=version(), commands=[tree()])


def completion_script(shell):
    return engine.script(spec(), shell)


def install(shell=None, *, home=None, environ=None, platform=None, dry_run=False):
    return engine.install("mufasa", completion_script(shell or engine.detect_shell(environ, platform) or "bash"),
                          ("mufasa",), shell, home=home, environ=environ, platform=platform, dry_run=dry_run)


def installed(shell=None, *, home=None, environ=None):
    """(path, version) of the installed script, or None."""
    for sh in ([shell] if shell else SHELLS):
        path = engine.targets("mufasa", sh, home, environ)
        st = engine.stamp(path)
        if st:
            return path, st[1]
    return None
