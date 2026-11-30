"""Preview tools (M-5): render a scene's cameras or an object from several sides, through the sim worker.

Each call returns a JSON summary (text + structured content) and one PNG image content per camera / view.
Without a connected sim worker they return a structured ``sim_unavailable`` error.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, PrivateAttr

from s2r_mcp.errors import NotFound, SimUnavailable, ValidationFailed
from s2r_mcp.registry import tool
from s2r_mcp.sim_client import ENDPOINT_ENV, get_sim_client
from s2r_mcp.tools._common import Name, StrictModel, scene_table_or_404

BLANK_STD = 1.0  # an image whose pixel standard deviation is below this is flat (nothing rendered)
UNAVAILABLE = (f"No sim worker is connected: start `s2r sim-worker` in the s2r-sim container and set "
               f"{ENDPOINT_ENV}=tcp://<host>:5590")


class ImageInfo(StrictModel):
    name: str
    key: str = ""
    owner: str | None = None
    width: int
    height: int
    mean_pixel: float
    std_pixel: float
    blank: bool


class _WithImages(StrictModel):
    """Output model that carries the PNG bytes next to its JSON fields (the server turns them into image content)."""

    _png: list[bytes] = PrivateAttr(default_factory=list)

    @property
    def png_images(self) -> list[bytes]:
        return self._png


class PreviewSceneIn(StrictModel):
    scene: Name
    task: Name | None = Field(None, description="Optional task whose objects are spawned in the scene.")
    cameras: str | list[Name] = Field("all", description='"all" or camera names (room camera, wrist cameras).')
    width: int = Field(640, ge=16, le=2048)
    height: int = Field(480, ge=16, le=2048)


class PreviewSceneOut(_WithImages):
    scene: str
    task: str | None = None
    images: list[ImageInfo]
    objects_placed: int
    blank_cameras: list[str]
    wall_time_s: float


class PreviewObjectIn(StrictModel):
    object_id: Name
    views: int = Field(4, ge=1, le=12)
    width: int = Field(512, ge=16, le=2048)
    height: int = Field(512, ge=16, le=2048)


class PreviewObjectOut(_WithImages):
    object_id: str
    images: list[ImageInfo]
    blank_views: list[str]
    wall_time_s: float


def _client():
    client = get_sim_client()
    if client is None:
        raise SimUnavailable(UNAVAILABLE, {"env": ENDPOINT_ENV})
    return client


def _infos(raw_images: list[dict[str, Any]]) -> tuple[list[ImageInfo], list[bytes]]:
    infos, pngs = [], []
    for item in raw_images:
        std = float(item.get("std_pixel", 0.0))
        infos.append(ImageInfo(name=str(item["name"]), key=str(item.get("key", "")), owner=item.get("owner"),
                               width=int(item["width"]), height=int(item["height"]),
                               mean_pixel=float(item.get("mean_pixel", 0.0)), std_pixel=std, blank=std < BLANK_STD))
        pngs.append(bytes(item["png"]))
    return infos, pngs


@tool("preview_scene", "Render a scene in the sim worker and return its room camera and every wrist camera as PNG "
      "images (one image per camera) plus a JSON summary. Needs a connected sim worker.",
      PreviewSceneIn, PreviewSceneOut)
def preview_scene(inputs: PreviewSceneIn) -> PreviewSceneOut:
    raw = scene_table_or_404(inputs.scene)["scene"]
    client = _client()
    if not raw.get("arms"):
        raise ValidationFailed("The scene has no arms yet; place one with place_arm before previewing",
                               {"scene": inputs.scene})
    reply = client.preview(inputs.scene, task=inputs.task, cameras=inputs.cameras, width=inputs.width,
                           height=inputs.height)
    infos, pngs = _infos(reply["images"])
    out = PreviewSceneOut(scene=inputs.scene, task=inputs.task, images=infos,
                          objects_placed=len(reply.get("objects", [])),
                          blank_cameras=[i.name for i in infos if i.blank], wall_time_s=float(reply["wall_time_s"]))
    out._png = pngs
    return out


@tool("preview_object", "Render a library object alone from several cameras around it (PNG per view plus a JSON "
      "summary). Needs a connected sim worker.", PreviewObjectIn, PreviewObjectOut)
def preview_object(inputs: PreviewObjectIn) -> PreviewObjectOut:
    from core.objects import library

    if inputs.object_id not in library.list_objects():
        raise NotFound(f"Unknown object: {inputs.object_id!r}",
                       {"object_id": inputs.object_id, "objects": library.list_objects()})
    reply = _client().object_views(inputs.object_id, n=inputs.views, width=inputs.width, height=inputs.height)
    infos, pngs = _infos(reply["images"])
    out = PreviewObjectOut(object_id=inputs.object_id, images=infos, blank_views=[i.name for i in infos if i.blank],
                           wall_time_s=float(reply["wall_time_s"]))
    out._png = pngs
    return out
