"""
mufasa.ui_qt.workbench_app
==========================

Entry point that launches the consolidated, sidebar-navigated
:class:`MufasaWorkbench`.

Historical context: this module was originally added as an
*alternative* entry point alongside the legacy tabs-and-popups main
window (``mufasa.ui_qt.app``). The legacy ``mufasa`` command pointed
at that older chooser; ``mufasa-workbench`` pointed here. Both
coexisted while pages were ported off the chooser. Once the
workbench's Projects page covered create / load / recent-project
flows, the chooser became redundant — patch 122dx deleted
``mufasa.ui_qt.app`` and removed the ``mufasa-chooser`` entry point.
Today ``mufasa`` (via ``mufasa.cli.workbench_launcher``) and
``mufasa-workbench`` (this module) both reach the same workbench.

CLI:

    python -m mufasa.ui_qt.workbench_app
    python -m mufasa.ui_qt.workbench_app --project /path/to/project.toml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from mufasa.ui_qt import linux_env
from mufasa.ui_qt.pages.video_processing_page import build_video_processing_page
from mufasa.ui_qt.recent_project import (
    load_recent_project as _load_recent_project,
)
from mufasa.ui_qt.recent_project import (
    save_recent_project as _save_recent_project,
)
from mufasa.ui_qt.workbench import MufasaWorkbench


def _repair_links(project_config_path: str) -> None:
    """Patch 122kk: make the project's absolute file links (imported videos)
    relative, finding their targets through the mount offset when the
    project is opened on a mount (sshfs) where they are broken."""
    try:
        from mufasa.utils.project_links import repair_project_links
        rep = repair_project_links(Path(project_config_path).parent)
        if rep.changed or rep.broken or rep.failed:
            print(f"[project links] {rep.text()}", file=sys.stderr)
    except Exception as e:                       # never block opening a project
        print(f"[project links] check skipped: {e}", file=sys.stderr)


def build_workbench(project_config_path: str | None = None
                    ) -> MufasaWorkbench:
    """Assemble a workbench with all currently-ported pages.

    Pages are added via ``build_<stage>_page(workbench, config_path)``
    helpers from :mod:`mufasa.ui_qt.pages`. Order below follows the
    canonical pipeline top-to-bottom: setup → data in → clean → extract
    → label → classify → analyze → visualize. Video Processing is a
    utility used opportunistically (re-encoding, trimming), so it sits
    in the utility-adjacent zone at the bottom alongside Add-ons and
    Tools rather than in the pipeline's step-2 slot. As more pages are
    ported, add them in the position the pipeline demands.
    """
    if project_config_path:
        _repair_links(project_config_path)
    wb = MufasaWorkbench(project_config_path=project_config_path)

    # --- Pages, in sidebar order (pipeline progression) --------------- #
    from mufasa.ui_qt.pages.project_setup_page import build_project_setup_page
    build_project_setup_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.data_import_page import build_data_import_page
    build_data_import_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.data_inspector_page import build_data_inspector_page
    build_data_inspector_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.model_modifications_page import (
        build_model_modifications_page,
    )
    build_model_modifications_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.pose_cleanup_page import build_pose_cleanup_page
    build_pose_cleanup_page(wb, config_path=project_config_path)

    # Patch 122kf — 3-D tab after Preprocessing (Kalman v2 runs feed it).
    from mufasa.ui_qt.pages.pose3d_page import build_pose3d_page
    build_pose3d_page(wb, config_path=project_config_path)

    # Patch 122kq: fit a rigged body model to video, after the 3-D tab.
    from mufasa.ui_qt.pages.bodymodel_page import build_bodymodel_page
    build_bodymodel_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.roi_page import build_roi_page
    build_roi_page(wb, config_path=project_config_path)

    # Patch 122jh — Manage classifiers moved above Features (user
    # request): the classifier set is project setup, decided before
    # computing and inspecting features.
    from mufasa.ui_qt.pages.classifier_page import build_manage_classifiers_page
    build_manage_classifiers_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.features_page import build_features_page
    build_features_page(wb, config_path=project_config_path)

    # Patch 122ey — Classifier page split into six standalone
    # pages, one per former section. User request (May 25, 2026):
    # "the Classifier tab should just have each section split into
    # its own tab." Order follows the workflow dependency: Manage
    # classifiers BEFORE Annotation (identity is a prerequisite for
    # labelling); training / validation / inference AFTER Annotation
    # (need labels first); YOLO at the tail (independent workflow).
    from mufasa.ui_qt.pages.annotation_page import build_annotation_page
    from mufasa.ui_qt.pages.classifier_page import (
        build_run_inference_page,
        build_train_classifier_page,
        build_validate_classifier_page,
        build_yolo_pose_page,
    )
    build_annotation_page(wb, config_path=project_config_path)

    build_train_classifier_page(wb, config_path=project_config_path)
    build_validate_classifier_page(wb, config_path=project_config_path)
    build_run_inference_page(wb, config_path=project_config_path)
    # Patch 122fa — YOLO pose train + inference merged into one
    # tab per user request (was two separate pages in 122ey).
    build_yolo_pose_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.analysis_page import build_analysis_page
    build_analysis_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.visualizations_page import build_visualizations_page
    build_visualizations_page(wb, config_path=project_config_path)

    # --- Utility-adjacent tail --------------------------------------- #
    # Video Processing: re-encode / trim / crop / rotate. Not part of
    # the pipeline, used ad-hoc when a video needs munging before or
    # after import.
    build_video_processing_page(wb, config_path=project_config_path)

    from mufasa.ui_qt.pages.addons_page import build_addons_page
    build_addons_page(wb, config_path=project_config_path)

    # Tools: project-independent utilities (converters, etc.). Bottom
    # of the sidebar because nothing above depends on it, and it's
    # reached occasionally rather than every session.
    from mufasa.ui_qt.pages.tools_page import build_tools_page
    build_tools_page(wb, config_path=project_config_path)

    return wb


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="mufasa-workbench")
    p.add_argument("-p", "--project", type=str, default=None,
                   help="auto-load a project.toml on launch")
    p.add_argument("--no-auto-discover", action="store_true",
                   help="disable auto-discovery of project.toml "
                        "in the current directory or its ancestors")
    p.add_argument("--no-recent", action="store_true",
                   help="disable fallback to ~/.config/mufasa/recent "
                        "when neither --project nor auto-discovery "
                        "produces a project to load")
    return p.parse_args(argv)


# Number of parent directories to walk when auto-discovering a
# project config. 3 levels covers the common cases: user cd'd into
# project_folder/, project_folder/csv/, or project_folder/csv/<stage>/.
# Going higher risks picking up unrelated projects from sibling trees.
_AUTO_DISCOVER_MAX_DEPTH = 3
_PROJECT_CONFIG_FILENAME = "project.toml"
# Mufasa creates projects with a hardcoded "project_folder" subdirectory
# (DirNames.PROJECT.value). The config file lives inside there, NOT at
# the project root. So when walking up from CWD, we also probe each
# level's "project_folder/" subdirectory — that catches the common case
# where the user is one level above project_folder/ (e.g. cd'd into the
# named project directory itself, not its project_folder subdir).
_PROJECT_FOLDER_NAME = "project_folder"


def _auto_discover_project(start: Path) -> Path | None:
    """Walk up from ``start`` looking for a ``project.toml``.

    At each level checks two locations:
      1. ``<level>/project.toml`` — user is inside project_folder/
         or one of its descendants.
      2. ``<level>/project.toml`` — user is in
         the parent directory (the named project root) and hasn't
         entered project_folder/ yet.

    Returns the closest match (deepest path) or None if nothing found
    within the depth cap. The depth cap exists because walking all the
    way to ``/`` could pick up unrelated projects in sibling trees —
    typical Mufasa users cd into the project_folder, the project root,
    or one of project_folder's immediate subdirectories, so 3 levels
    covers everything.
    """
    current = start.resolve()
    for _ in range(_AUTO_DISCOVER_MAX_DEPTH + 1):
        # Direct hit: config in the current level
        candidate = current / _PROJECT_CONFIG_FILENAME
        if candidate.is_file():
            return candidate
        # Sideways hit: user is one above project_folder/
        sibling = current / _PROJECT_FOLDER_NAME / _PROJECT_CONFIG_FILENAME
        if sibling.is_file():
            return sibling
        if current.parent == current:
            # Reached filesystem root.
            break
        current = current.parent
    return None


def main(argv: list[str] | None = None) -> int:
    """Workbench entry — invoked by the ``mufasa-workbench`` console script."""
    args = _parse_args(argv)
    linux_env.setup_multiprocessing()
    os.environ.setdefault("QT_QPA_PLATFORM", linux_env.recommended_qpa_platform())

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Mufasa")
    app.setOrganizationName("Mufasa")
    app.setDesktopFileName("mufasa")

    # Patch 122it: lion icon for every window, and the startup splash while
    # the workbench is built (MUFASA_NO_SPLASH=1 skips it).
    from mufasa.ui_qt.branding import app_icon, show_splash
    app.setWindowIcon(app_icon())
    splash = show_splash(app)

    # Patch 122cj: install the Qt-native confirm override so any
    # subsequent backend call to mufasa.utils.confirm.confirm_two_option
    # routes through QMessageBox.question instead of the lazy Tk
    # fallback. Must happen after QApplication exists and before
    # any backend code can fire a confirm — workbench startup is
    # the natural single hook.
    from mufasa.ui_qt.qt_confirm import install_qt_confirm_override
    install_qt_confirm_override()

    project_config_path: str | None = None
    if args.project:
        # User specified an explicit path — respect it. Don't auto-search.
        if not Path(args.project).is_file():
            print(f"project not found: {args.project}", file=sys.stderr)
            return 1
        project_config_path = args.project
    elif not args.no_auto_discover:
        # Walk up from CWD looking for a project.toml.
        # Tell the user what we found so the auto-load is never
        # silent (avoids surprise "wait, why did it open *that*
        # project?" confusion when working across multiple
        # projects on one machine).
        discovered = _auto_discover_project(Path.cwd())
        if discovered is not None:
            print(
                f"Auto-loading project config: {discovered}",
                file=sys.stderr,
            )
            project_config_path = str(discovered)

    # Patch 121i: recent-project fallback. Layered AFTER auto-
    # discovery so CWD-local projects always win over the
    # persisted recent entry (the auto-discover behavior is
    # what most users expect when launched from inside a
    # project tree). When CWD is unrelated to any project and
    # no --project flag was given, fall back to the last
    # project the user actually opened.
    if project_config_path is None and not args.no_recent:
        recent = _load_recent_project()
        if recent is not None:
            print(
                f"Loading recent project: {recent}",
                file=sys.stderr,
            )
            project_config_path = str(recent)

    # Patch 121i: whenever we resolved a project (by any path),
    # remember it. Persists across launches so File→Open and
    # auto-discovery both update the "recent" pointer.
    if project_config_path is not None:
        _save_recent_project(project_config_path)

    if splash is not None:
        splash.message(
            f"Opening {Path(project_config_path).parent.name}…"
            if project_config_path else "Building workbench…")
    wb = build_workbench(project_config_path=project_config_path)
    # Track the workbench on the QApplication so File → New/Open project
    # (which builds a fresh window and closes the old one) doesn't leak
    # or GC the replacement before it's shown.
    refs = app.property("_mufasa_workbenches") or []
    refs.append(wb)
    app.setProperty("_mufasa_workbenches", refs)
    wb.show()
    if splash is not None:
        splash.finish(wb)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
