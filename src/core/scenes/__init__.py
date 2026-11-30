"""Scene configuration: scenes/<name>/scene.toml -> ``SceneConfig`` (arms, cameras, lighting, mapping)."""

from core.scenes.config import ArmInstance, SceneConfig, build_scene_config  # noqa: F401
from core.scenes.joint_names import arm_joint_names, scene_joint_names  # noqa: F401
from core.scenes.loader import (  # noqa: F401
    SCENE_NAME,
    _generation_table_height,
    available_scenes,
    legacy_setup,
    load_scene,
    load_scene_spec,
    load_setup,
    scene_dir,
    setup_path,
)
