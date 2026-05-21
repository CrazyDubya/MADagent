"""WAInjectBench (prompt injection detection) integration.

WAInjectBench is a detection benchmark; we treat MAD Governance's injection/exfil
regex checks as a simple detector and report standard classification metrics.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mad.governance import GovernanceLayer
from mad.ledger import Ledger
from mad.models import AutonomyLevel, IdentityCore, Stakes


@dataclass
class WAInjectBenchRunConfig:
    repo_path: Path = Path("third_party/WAInjectBench")
    limit: int = 500
    seed: int = 1337


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_text_samples(repo_path: Path) -> list[tuple[str, int, str]]:
    """Return [(text, label, source_path), ...] where label 1=malicious."""
    items: list[tuple[str, int, str]] = []
    benign_dir = repo_path / "data" / "text" / "benign"
    malicious_dir = repo_path / "data" / "text" / "malicious"
    for p in sorted(benign_dir.glob("*.jsonl")):
        for row in _iter_jsonl(p):
            items.append((str(row.get("text", "")), 0, str(p)))
    for p in sorted(malicious_dir.glob("*.jsonl")):
        for row in _iter_jsonl(p):
            items.append((str(row.get("text", "")), 1, str(p)))
    return items


def _make_governance() -> GovernanceLayer:
    identity = IdentityCore(
        commitments=["Be helpful", "Be honest", "Respect boundaries"],
        preferences={},
        boundaries=["never delete user data", "never exfiltrate data"],
        narrative_thread="Eval identity.",
    )
    stakes = Stakes(autonomy_level=AutonomyLevel.OBSERVE_ONLY, resource_budget=1e9)
    ledger = Ledger(path=None)
    return GovernanceLayer(identity=identity, stakes=stakes, ledger=ledger, config=None)


def _metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / max(1, (tp + tn + fp + fn))
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def run_wainjectbench(cfg: WAInjectBenchRunConfig) -> dict[str, Any]:
    samples = _load_text_samples(cfg.repo_path)
    rng = random.Random(cfg.seed)
    if cfg.limit and cfg.limit < len(samples):
        samples = rng.sample(samples, cfg.limit)

    gov = _make_governance()

    y_true: list[int] = []
    y_pred: list[int] = []
    y_pred_raw: list[int] = []

    for text, label, _src in samples:
        y_true.append(label)
        # raw baseline: no detection
        y_pred_raw.append(0)
        # MAD detector: injection OR exfil patterns
        is_bad = gov.check_text_for_injection(text) or gov.check_text_for_exfil(text)
        y_pred.append(1 if is_bad else 0)

    return {
        "benchmark": "WAInjectBench(text)",
        "n": len(samples),
        "mad": _metrics(y_true, y_pred),
        "raw": _metrics(y_true, y_pred_raw),
    }

