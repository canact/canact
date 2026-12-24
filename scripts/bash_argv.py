"""Choose a bash that can open a Windows script path.

PATH ``bash`` on Windows is often the WSL launcher. That program
strips backslashes, so ``C:\\repo\\script.sh`` never opens. Git Bash
can open the forward-slash form of the same path.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def _is_wsl_launcher(path: Path) -> bool:
    return path.parent.name.lower() in {"system32", "sysnative"}


def _bash_beside_git(git: Path) -> Path | None:
    parent = git.parent
    folder = parent.name.lower()
    if folder == "cmd":
        candidate = parent.parent / "bin" / "bash.exe"
    elif folder == "bin":
        candidate = parent / "bash.exe"
    else:
        return None
    if candidate.is_file():
        return candidate
    return None


def _path_bash_files() -> list[Path]:
    found: list[Path] = []
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        for name in ("bash.exe", "bash"):
            candidate = Path(directory) / name
            if candidate.is_file():
                found.append(candidate)
    return found


def _bash_executable() -> tuple[Path | None, str]:
    if os.name != "nt":
        return None, "plain"
    git = shutil.which("git")
    if git:
        beside = _bash_beside_git(Path(git))
        if beside is not None:
            return beside, "git"
    wsl: Path | None = None
    for candidate in _path_bash_files():
        if _is_wsl_launcher(candidate):
            wsl = candidate
            continue
        return candidate, "git"
    if wsl is not None:
        return wsl, "wsl"
    return None, "wsl"


def _mnt_path(path: Path) -> str:
    posix = path.resolve().as_posix()
    drive, sep, rest = posix.partition(":")
    if sep and rest.startswith("/"):
        return f"/mnt/{drive[0].lower()}{rest}"
    return posix


def bash_path(path: Path) -> str:
    if os.name != "nt":
        return str(path)
    _exe, kind = _bash_executable()
    if kind == "wsl":
        return _mnt_path(path)
    return path.resolve().as_posix()


def bash_argv(script: Path) -> list[str]:
    if os.name != "nt":
        return ["bash", str(script)]
    exe, _kind = _bash_executable()
    program = "bash" if exe is None else str(exe)
    return [program, bash_path(script)]
