"""
Disk-backed cache for LLM responses to reduce cost and latency.
Keyed by: task_name, simulation_id, disease, prompt_hash.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class LLMCache:
    """Disk-backed cache for LLM completions."""

    def __init__(self, cache_dir: Path | str = "data/llm_cache", max_age_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_age_seconds = max_age_hours * 3600

    def _cache_key(self, task_name: str, simulation_id: str, disease: str, prompt: str) -> str:
        """Generate cache key from task, sim, disease, and prompt hash."""
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        return f"{task_name}_{simulation_id}_{disease}_{prompt_hash}.json"

    def get(self, task_name: str, simulation_id: str, disease: str, prompt: str) -> Optional[str]:
        """Get cached response if exists and not expired."""
        key = self._cache_key(task_name, simulation_id, disease, prompt)
        cache_file = self.cache_dir / key
        if not cache_file.exists():
            return None
        try:
            import time
            age = time.time() - cache_file.stat().st_mtime
            if age > self.max_age_seconds:
                cache_file.unlink()
                return None
            with open(cache_file, encoding="utf-8") as f:
                data = json.load(f)
            return data.get("response")
        except Exception as e:
            logger.warning("Cache read failed for %s: %s", key, e)
            return None

    def set(self, task_name: str, simulation_id: str, disease: str, prompt: str, response: str) -> None:
        """Store response in cache."""
        key = self._cache_key(task_name, simulation_id, disease, prompt)
        cache_file = self.cache_dir / key
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"response": response, "task": task_name}, f)
        except Exception as e:
            logger.warning("Cache write failed for %s: %s", key, e)
