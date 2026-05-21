"""Structured trace logging helpers."""

from __future__ import annotations

import json
import logging
from typing import Any


def trace_log(logger: logging.Logger, trace_id: str, stage: str, **fields: Any) -> None:
    """Emit a single structured trace line."""
    payload: dict[str, Any] = {"trace_id": trace_id, "stage": stage}
    payload.update(fields)
    logger.info(json.dumps(payload, sort_keys=True, default=str))
