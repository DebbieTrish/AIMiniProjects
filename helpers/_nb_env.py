"""Helper utilities for running and grading sections inside CS221_AI_Mini_Projects.ipynb."""

import os
import runpy
import signal
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
HELPERS_DIR = REPO_ROOT / "helpers"
_ACTIVE_HELPER: Optional[str] = None

_CONFLICTING_MODULES = (
    "util", "map_util", "grader_util", "graderUtil", "submission",
    "custom_mountain_car", "mountaincar", "game", "pacman", "layout",
    "logic", "nlparser", "examples", "graphics_display", "graphics_utils", "textDisplay",
)


def activate_helper(hw_folder: str, force_reload: bool = False) -> Path:
    """
    Activate the helper directory for a specific CS221 assignment.

    Only clears potentially colliding module names (e.g., `util`, `logic`) when
    switching from a different assignment so `isinstance(...)` checks between
    notebook-created objects and `grader.py` always use the same class objects.
    """
    global _ACTIVE_HELPER
    target_dir = (HELPERS_DIR / hw_folder).resolve()
    if not target_dir.exists():
        raise FileNotFoundError(f"Helper folder not found: {target_dir}")

    if force_reload or _ACTIVE_HELPER != hw_folder:
        for mod_name in _CONFLICTING_MODULES:
            sys.modules.pop(mod_name, None)
        helper_prefix = str(HELPERS_DIR.resolve())
        sys.path[:] = [p for p in sys.path if not str(Path(p).resolve()).startswith(helper_prefix)]
        sys.path.insert(0, str(target_dir))
        _ACTIVE_HELPER = hw_folder

    os.chdir(target_dir)
    return target_dir


def run_section_grader(hw_folder: str, namespace: Dict[str, Any], part: Optional[str] = None) -> None:
    """
    Run Stanford CS221's `grader.py` against functions/classes defined in the notebook.
    """
    target_dir = activate_helper(hw_folder)
    sub_mod = types.ModuleType("submission")
    for k, v in namespace.items():
        if not k.startswith("_"):
            setattr(sub_mod, k, v)
    sys.modules["submission"] = sub_mod

    old_argv = sys.argv[:]
    sys.argv = ["grader.py"] + ([part] if part else [])
    added_alarm = False
    if os.name == "nt" and not hasattr(signal, "alarm"):
        signal.alarm = lambda *args, **kwargs: 0  # type: ignore[attr-defined]
        added_alarm = True
    try:
        runpy.run_path(str(target_dir / "grader.py"), run_name="__main__")
    except SystemExit:
        pass
    finally:
        if added_alarm and hasattr(signal, "alarm"):
            delattr(signal, "alarm")
        sys.argv = old_argv
        os.chdir(REPO_ROOT)
