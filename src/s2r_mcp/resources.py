"""Read-only MCP resources (M-9): scenes, objects, tasks and datasets as ``s2r://`` URIs.

Nothing here writes, starts a job or runs a settle/audit: every function only reads files (the dataset audit is
read from its stored report, never run). Reads are logged by ``S2RServer.read_resource`` in the call log.

URIs: ``s2r://scenes``, ``s2r://scenes/{name}``, ``s2r://objects``, ``s2r://objects/{id}``, ``s2r://tasks``,
``s2r://tasks/{name}``, ``s2r://datasets``, ``s2r://datasets/{name}``. A dataset name is its path relative to the
datasets folder with ``/`` written as ``%2F`` (``quote(name, safe="")``), as ``list`` shows in ``uri``.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote, unquote

from mcp.server.fastmcp import FastMCP

JSON = "application/json"
TOML = "application/toml"


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, default=str)


def _not_found(kind: str, name: str, known: list[str]) -> ValueError:
    return ValueError(f"Unknown {kind} {name!r}; known: {known}")


def scenes_list() -> str:
    from core.scenes import writer
    from s2r_mcp.tools.scenes import NoInput, list_scenes

    rows = list_scenes(NoInput()).model_dump(mode="json")["scenes"]
    for row, name in zip(rows, writer.list_scene_names()):
        row["uri"] = f"s2r://scenes/{name}"
    return _dump({"scenes": rows})


def scene_read(name: str) -> str:
    from core.scenes import writer
    from s2r_mcp.tools.scenes import GetSceneIn, get_scene

    names = writer.list_scene_names()
    if name not in names:
        raise _not_found("scene", name, names)
    text = (writer.scene_folder(name) / "scene.toml").read_text(encoding="utf-8")
    summary = get_scene(GetSceneIn(name=name)).model_dump(mode="json")
    return _dump({"name": name, "scene_toml": text, "summary": summary})


def objects_list() -> str:
    from s2r_mcp.tools.objects import NoInput, list_objects

    rows = list_objects(NoInput()).model_dump(mode="json")["objects"]
    for row in rows:
        row["uri"] = f"s2r://objects/{row['id']}"
    return _dump({"objects": rows})


def object_read(id: str) -> str:  # noqa: A002 - the template variable is named id
    from core.objects import library
    from s2r_mcp.tools.objects import ObjectIdIn, object_info

    ids = library.list_objects()
    if id not in ids:
        raise _not_found("object", id, ids)
    text = (library.object_path(id) / "object.toml").read_text(encoding="utf-8")
    info = object_info(ObjectIdIn(object_id=id)).model_dump(mode="json")
    return _dump({"id": id, "object_toml": text, "info": info})


def tasks_list() -> str:
    from s2r_mcp.tools.tasks import ListTasksIn, list_tasks

    out = list_tasks(ListTasksIn()).model_dump(mode="json")
    for row in out["tasks"]:
        row["uri"] = f"s2r://tasks/{row['name']}"
    return _dump(out)


def task_read(name: str) -> str:
    from core.tasks.base import available_tasks, tasks_dir

    names = available_tasks()
    if name not in names:
        raise _not_found("task", name, names)
    return (tasks_dir() / name / "task.toml").read_text(encoding="utf-8")


def datasets_list() -> str:
    from s2r_mcp.tools.datasets import ListDatasetsIn, list_datasets

    out = list_datasets(ListDatasetsIn()).model_dump(mode="json")
    for row in out["datasets"]:
        row["uri"] = f"s2r://datasets/{quote(row['name'], safe='')}"
    return _dump(out)


def dataset_read(name: str) -> str:
    from s2r_mcp.errors import ToolError
    from s2r_mcp.tools._jobs import datasets_root
    from s2r_mcp.tools.datasets import DatasetSummaryIn, dataset_summary

    relative = unquote(name)
    root = datasets_root() if relative == "." else datasets_root() / relative
    try:
        out = dataset_summary(DatasetSummaryIn(root=str(root), run_audit=False))
    except ToolError as exc:
        raise ValueError(exc.message) from None
    return _dump({"name": relative, "summary": out.model_dump(mode="json")})


def register(app: FastMCP) -> None:
    """Register the resources and templates on ``app``."""
    fixed = (("s2r://scenes", "scenes", "All scenes with kind, arms, object count and validity.", scenes_list),
             ("s2r://objects", "objects", "The object library: id, kind, description, mass.", objects_list),
             ("s2r://tasks", "tasks", "All tasks with arm roles and stage order.", tasks_list),
             ("s2r://datasets", "datasets", "Datasets under the datasets folder with episode counts and audit.",
              datasets_list))
    for uri, name, description, fn in fixed:
        app.resource(uri, name=name, description=description, mime_type=JSON)(fn)
    app.resource("s2r://scenes/{name}", name="scene", mime_type=JSON,
                 description="One scene: scene.toml text and the parsed summary.")(scene_read)
    app.resource("s2r://objects/{id}", name="object", mime_type=JSON,
                 description="One object: object.toml text and measured info.")(object_read)
    app.resource("s2r://tasks/{name}", name="task", mime_type=TOML,
                 description="One task: the task.toml text.")(task_read)
    app.resource("s2r://datasets/{name}", name="dataset", mime_type=JSON,
                 description="One dataset summary (stored audit only; percent-encode '/' in the name).")(dataset_read)
