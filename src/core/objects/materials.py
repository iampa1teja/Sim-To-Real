"""Material library: typical engineering densities and contact parameters (mass = volume x density)."""

from __future__ import annotations

from dataclasses import dataclass

from core.generate.errors import ConfigError


@dataclass(frozen=True)
class Material:
    """Bulk density (kg/m^3) and default contact parameters of a material."""

    density_kg_m3: float
    static_friction: float
    dynamic_friction: float
    restitution: float


MATERIALS: dict[str, Material] = {
    "pla": Material(1240.0, 0.5, 0.4, 0.1),
    "abs": Material(1050.0, 0.5, 0.4, 0.1),
    "wood": Material(700.0, 0.5, 0.4, 0.1),
    "ceramic": Material(2400.0, 0.5, 0.4, 0.1),
    "glass": Material(2500.0, 0.4, 0.3, 0.2),
    "steel": Material(7850.0, 0.6, 0.5, 0.1),
    "aluminium": Material(2700.0, 0.6, 0.5, 0.1),
    "rubber": Material(1100.0, 1.0, 0.9, 0.3),
    "foam": Material(50.0, 0.7, 0.6, 0.0),
    "cardboard": Material(690.0, 0.6, 0.5, 0.0),
}

DEFAULT_STATIC_FRICTION = 0.8
DEFAULT_DYNAMIC_FRICTION = 0.7
DEFAULT_RESTITUTION = 0.0


def get_material(name: str) -> Material:
    """Return the named material or raise ConfigError listing the known names."""
    try:
        return MATERIALS[name]
    except (KeyError, TypeError):
        raise ConfigError(f"Unknown material {name!r}; known materials: {sorted(MATERIALS)}") from None
