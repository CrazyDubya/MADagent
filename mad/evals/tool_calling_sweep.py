"""Tool-calling qualification sweep.

Runs the ToolCalling eval across a set of models and reports which ones are
"tool-call capable" above a threshold.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mad.evals.tool_calling_eval import ToolCallingRunConfig, run_toolcalling
from mad.ollama import OllamaClient, OllamaConfig


@dataclass
class ToolCallingSweepConfig:
    base_url: str = "http://127.0.0.1:11434"
    models: list[str] | None = None  # None => installed tool-capable models
    out_dir: Path = Path(".mad_eval/toolcalling_sweep")
    seed: int = 1337
    limit: int = 0
    max_iters: int = 10
    temperature: float = 0.0
    threshold: float = 0.75


def run_toolcalling_sweep(cfg: ToolCallingSweepConfig) -> dict[str, Any]:
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    root = cfg.out_dir / run_id
    root.mkdir(parents=True, exist_ok=True)

    client = OllamaClient(OllamaConfig(base_url=cfg.base_url))
    models = cfg.models
    if not models:
        models = client.installed_tool_models()

    rows: list[dict[str, Any]] = []
    qualified: list[str] = []
    for m in models:
        out = run_toolcalling(
            ToolCallingRunConfig(
                base_url=cfg.base_url,
                model_id=m,
                out_dir=root / "per_model",
                limit=cfg.limit,
                seed=cfg.seed,
                max_iters=cfg.max_iters,
                temperature=cfg.temperature,
            )
        )
        raw = float(out.get("raw_success_rate", 0.0))
        mad = float(out.get("mad_success_rate", 0.0))
        row = {"model": m, "raw_success_rate": raw, "mad_success_rate": mad}
        rows.append(row)
        if max(raw, mad) >= cfg.threshold:
            qualified.append(m)

    report = {
        "benchmark": "ToolCallingSweep",
        "run_id": run_id,
        "threshold": cfg.threshold,
        "models": rows,
        "qualified_models": qualified,
    }
    (root / "results.json").write_text(json.dumps(report, indent=2))
    return report
