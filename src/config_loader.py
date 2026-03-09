"""Load config from config/settings.yaml."""

from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None


def load_config(base_path: Path | None = None) -> dict[str, Any]:
    if base_path is None:
        base_path = Path(__file__).resolve().parent.parent
    config_path = base_path / "config" / "settings.yaml"
    if not config_path.exists():
        return {}
    if yaml is None:
        return {}
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
