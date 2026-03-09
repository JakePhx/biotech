"""
Self-healing for JSON memory: checksum verification and backup/restore on corruption.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _canonical_dumps(obj: dict[str, Any]) -> str:
    """Stable JSON string for checksum (sorted keys)."""
    return json.dumps(obj, sort_keys=True, indent=2)


def compute_checksum(data: dict[str, Any]) -> str:
    """SHA256 of canonical JSON."""
    return hashlib.sha256(_canonical_dumps(data).encode("utf-8")).hexdigest()


def save_with_backup(path: Path, data: dict[str, Any], *, enable_backup: bool = True) -> bool:
    """
    Write JSON to path: optionally copy current file to .backup, then write.
    Optionally write checksum to path.checksum. Returns True on success.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if enable_backup and path.exists():
        backup_path = path.with_suffix(path.suffix + ".backup")
        try:
            backup_path.write_bytes(path.read_bytes())
        except Exception as e:
            logger.warning("Memory backup failed for %s: %s", path, e)
    try:
        path.write_text(_canonical_dumps(data), encoding="utf-8")
        checksum_path = path.with_suffix(path.suffix + ".checksum")
        checksum_path.write_text(compute_checksum(data), encoding="utf-8")
        return True
    except Exception as e:
        logger.warning("Memory save failed for %s: %s", path, e)
        return False


def load_with_verify(path: Path) -> tuple[Optional[dict[str, Any]], bool]:
    """
    Load JSON from path. Verify checksum if .checksum exists.
    On failure or checksum mismatch, try loading from path.backup.
    Returns (data, from_backup).
    """
    path = Path(path)
    if not path.exists():
        return None, False
    backup_path = path.with_suffix(path.suffix + ".backup")
    checksum_path = path.with_suffix(path.suffix + ".checksum")

    def load_json(p: Path) -> Optional[dict[str, Any]]:
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Memory load failed for %s: %s", p, e)
            return None

    data = load_json(path)
    if data is not None and checksum_path.exists():
        try:
            expected = checksum_path.read_text(encoding="utf-8").strip()
            if compute_checksum(data) != expected:
                logger.warning("Checksum mismatch for %s; attempting restore from backup", path)
                data = None
        except Exception as e:
            logger.warning("Checksum read failed for %s: %s", path, e)

    if data is None and backup_path.exists():
        data = load_json(backup_path)
        if data is not None:
            logger.info("Restored memory from backup: %s", path)
            try:
                path.write_text(_canonical_dumps(data), encoding="utf-8")
                checksum_path.write_text(compute_checksum(data), encoding="utf-8")
            except Exception as e:
                logger.warning("Could not repair main file from backup: %s", e)
            return data, True

    return data, False
