"""Write scenes/<name>/scene.toml atomically: validate a temp copy with ``load_scene``, then replace.

An invalid edit never lands. The scenes folder is $S2R_SCENES_ROOT when set, else the repo's scenes/.
"""

from __future__ import annotations

import contextlib
import copy
import os
import re
import shutil
import tempfile
import threading
import tomllib
from pathlib import Path
from typing import Any

from core.generate.errors import ConfigError
from core.paths import repo_dir
from core.scenes.loader import load_scene
from core.utils.toml_writer import dump_toml

SCENE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ENV_LOCK = threading.RLock()
_PLACEHOLDER_ARM = {"id": "placeholder", "type": "so101", "position": [0.0, 0.0, 0.0]}


def scenes_root() -> Path:
    """$S2R_SCENES_ROOT, else the repo's scenes/ folder."""
    configured = os.environ.get("S2R_SCENES_ROOT")
    return Path(configured) if configured else repo_dir("scenes")


def scene_folder(name: str) -> Path:
    """Folder of scene ``name`` under the scenes root (the name is validated so it cannot escape it)."""
    if not isinstance(name, str) or not SCENE_NAME_RE.match(name):
        raise ConfigError(f"Scene name must match [a-z][a-z0-9_]*, got {name!r}")
    return scenes_root() / name


def list_scene_names() -> list[str]:
    """Scene folders (with a scene.toml) under the scenes root; '_' and '.' prefixed folders are skipped."""
    root = scenes_root()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name[0] not in "_."
                  and (p / "scene.toml").is_file())


@contextlib.contextmanager
def _scene_dir_env(folder: Path):
    """Point core.scenes at ``folder`` (S2R_SCENE_DIR wins over the name) for the duration of the block."""
    with _ENV_LOCK:
        old = os.environ.get("S2R_SCENE_DIR")
        os.environ["S2R_SCENE_DIR"] = str(folder)
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("S2R_SCENE_DIR", None)
            else:
                os.environ["S2R_SCENE_DIR"] = old


def load_scene_at(folder: Path):
    """``load_scene`` for the scene in ``folder`` (any parent directory)."""
    with _scene_dir_env(folder):
        return load_scene(folder.name)


def read_scene_table(name: str) -> dict[str, Any]:
    """The full parsed scene.toml (``{"scene": {...}}``) of scene ``name``."""
    path = scene_folder(name) / "scene.toml"
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"Unknown scene: {name!r} (no {path})") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc


def is_protected(name: str) -> bool:
    """True when scenes/<name>/scene.toml has ``protected = true`` in its [scene] table (an unreadable file is not)."""
    try:
        return read_scene_table(name).get("scene", {}).get("protected") is True
    except ConfigError:
        return False


def _refuse_protected(name: str, action: str) -> None:
    if is_protected(name):
        raise ConfigError(f"Scene {name!r} is protected (protected = true in its scene.toml): refusing to {action}")


def write_scene(name: str, table: dict[str, Any], *, allow_no_arms: bool = False) -> Path:
    """Write ``table`` (``{"scene": {...}}``) as scenes/<name>/scene.toml; return the file path.

    The text goes to a temp folder first and is validated with ``load_scene``; only then does it replace the
    real file. ``allow_no_arms`` accepts a scene whose arm list is still empty (validated with a placeholder
    arm); such a scene cannot be loaded for simulation until an arm is placed.
    """
    folder = scene_folder(name)
    _refuse_protected(name, "write it")
    data = copy.deepcopy(table)
    scene = data.get("scene")
    if not isinstance(scene, dict):
        raise ConfigError("scene table must have a [scene] section")
    scene["name"] = name
    probe = copy.deepcopy(data)
    if allow_no_arms and not scene.get("arms"):
        scene.pop("arms", None)
        probe["scene"]["arms"] = [dict(_PLACEHOLDER_ARM)]
    root = folder.parent
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}.tmp-", dir=root))
    try:
        (tmp / "scene.toml").write_text(dump_toml(probe), encoding="utf-8")
        try:
            load_scene_at(tmp)
        except ConfigError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"scene does not load: {exc}") from exc
        folder.mkdir(parents=True, exist_ok=True)
        staged = folder / "scene.toml.tmp"
        staged.write_text(dump_toml(data), encoding="utf-8")
        os.replace(staged, folder / "scene.toml")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return folder / "scene.toml"


def delete_scene_folder(name: str) -> None:
    """Remove scenes/<name>/ (callers decide which names are protected)."""
    folder = scene_folder(name)
    if not folder.is_dir():
        raise ConfigError(f"Unknown scene: {name!r}")
    _refuse_protected(name, "delete it")
    shutil.rmtree(folder)
