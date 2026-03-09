"""Logging setup: optional JSON format and correlation ID for observability."""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

# Thread-local or context var for correlation_id can be added later
_correlation_id: Optional[str] = None


def set_correlation_id(cid: Optional[str]) -> None:
    global _correlation_id
    _correlation_id = cid


def get_correlation_id() -> Optional[str]:
    return _correlation_id


class JsonFormatter(logging.Formatter):
    """Structured JSON log formatter for machine-readable logs."""

    def format(self, record: logging.LogRecord) -> str:
        log_dict: dict[str, Any] = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if _correlation_id:
            log_dict["correlation_id"] = _correlation_id
        if record.exc_info:
            log_dict["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_dict)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = False,
    json_log_file: Optional[str] = None,
) -> None:
    """Configure logging. If json_log_file is set, write structured JSON there for Loki/Elasticsearch."""
    if json_format:
        fmt = None
        formatter: logging.Formatter = JsonFormatter()
    else:
        fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        formatter = logging.Formatter(fmt)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    if json_log_file:
        Path(json_log_file).parent.mkdir(parents=True, exist_ok=True)
        json_handler = logging.FileHandler(json_log_file, encoding="utf-8")
        json_handler.setFormatter(JsonFormatter())
        handlers.append(json_handler)

    for h in handlers:
        if h.formatter is None:
            h.setFormatter(formatter)

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt or "%(message)s",
        handlers=handlers,
    )
