"""Re-export of the shared TOML writer (kept so ``core.objects._toml`` imports keep working)."""

from core.utils.toml_writer import dump_toml  # noqa: F401
