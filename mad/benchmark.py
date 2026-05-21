"""Open-source benchmark runner for local Ollama models.

Compares two Ollama interfaces:
- program path: `/api/generate` (via `mad.ollama.OllamaClient`)
- raw path: OpenAI-compatible `/v1/chat/completions`

Default benchmark: ARC-Easy (ai2_arc) multiple-choice accuracy.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from mad.ollama import A_RATED_MODELS, OllamaClient, OllamaConfig, OllamaError


@dataclass
class BenchConfig:
    base_url: str = "http://127.0.0.1:11434"
    models: list[str] | None = None
    limit: int = 50
    seed: int = 1337
    temperature: float = 0.0
    max_tokens: int = 32


@dataclass
class SingleRunStats:
    total: int = 0
    correct: int = 0
    parse_fail: int = 0
    avg_latency_s: float = 0.0

    @property
    def accuracy(self) -> float:
        return 0.0 if self.total == 0 else (self.correct / self.total)


@dataclass
class ModelBenchResult:
    model: str
    raw_v1: SingleRunStats
    program_api: SingleRunStats
    disagreements: int
    samples: list[dict[str, Any]]


def _http_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def v1_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    body = _http_json(
        f"{base_url}/v1/chat/completions",
        payload={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )
    dt = time.perf_counter() - t0
    try:
        content = body["choices"][0]["message"]["content"]
    except Exception:
        content = ""
    return str(content).strip(), dt


def _parse_choice_letter(text: str, allowed: list[str]) -> str | None:
    t = (text or "").strip()
    if not t:
        return None

    allowed_set = {a.upper() for a in allowed if a}
    if not allowed_set:
        return None

    # Prefer a leading single-letter answer (common instruction-following format).
    m = re.match(r"^\s*[\(\[]?([A-Za-z])(?:\s|[)\].:]|$)", t)
    if m:
        ch = m.group(1).upper()
        if ch in allowed_set:
            return ch

    # Next, look for an isolated label token (avoids false matches like the 'a' in 'answer').
    m = re.search(r"\b([A-Za-z])\b", t)
    if m:
        ch = m.group(1).upper()
        if ch in allowed_set:
            return ch

    # Finally, allow "(C)" style.
    m = re.search(r"[\(\[]\s*([A-Za-z])\s*[\)\]]", t)
    if m:
        ch = m.group(1).upper()
        if ch in allowed_set:
            return ch

    return None


def _format_arc_prompt(question: str, choices: list[tuple[str, str]]) -> tuple[str, list[str]]:
    labels = [lbl for lbl, _ in choices]
    lines = []
    lines.append("Answer with a single letter (" + ", ".join(labels) + ").")
    lines.append("")
    lines.append("Question:")
    lines.append(question)
    lines.append("")
    lines.append("Choices:")
    for label, text in choices:
        lines.append(f"{label}) {text}")
    lines.append("")
    lines.append("Final answer (one letter):")
    return "\n".join(lines), labels


def _load_arc_easy(split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Benchmark requires the 'datasets' package. Install with: uv sync --extra bench"
        ) from exc
    ds = load_dataset("ai2_arc", "ARC-Easy", split=split)
    return list(ds)


def _load_hellaswag(split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Benchmark requires the 'datasets' package. Install with: uv sync --extra bench"
        ) from exc
    ds = load_dataset("hellaswag", split=split)
    return list(ds)


def _load_openbookqa(split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Benchmark requires the 'datasets' package. Install with: uv sync --extra bench"
        ) from exc
    ds = load_dataset("openbookqa", "main", split=split)
    return list(ds)


def _load_winogrande(split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Benchmark requires the 'datasets' package. Install with: uv sync --extra bench"
        ) from exc
    ds = load_dataset("winogrande", "winogrande_xl", split=split)
    return list(ds)


def _load_boolq(split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Benchmark requires the 'datasets' package. Install with: uv sync --extra bench"
        ) from exc
    ds = load_dataset("boolq", split=split)
    return list(ds)


def run_arc_easy(cfg: BenchConfig, split: str = "test") -> list[ModelBenchResult]:
    rng = random.Random(cfg.seed)
    examples = _load_arc_easy(split)
    if cfg.limit and cfg.limit < len(examples):
        examples = rng.sample(examples, cfg.limit)

    client = OllamaClient(OllamaConfig(base_url=cfg.base_url, temperature=cfg.temperature))
    installed = set(client.list_models())
    models = cfg.models or [m for m in A_RATED_MODELS if m in installed]
    if not models:
        raise OllamaError("No benchmark models available (none installed).")

    results: list[ModelBenchResult] = []
    for model in models:
        raw = SingleRunStats()
        program = SingleRunStats()
        disagreements = 0
        samples: list[dict[str, Any]] = []
        raw_lat_sum = 0.0
        prog_lat_sum = 0.0

        for ex in examples:
            question_text = str(ex.get("question", "")).strip()
            ch = ex.get("choices") or {}
            choice_labels = list(ch.get("label") or [])
            choice_texts = list(ch.get("text") or [])
            choices = list(zip(choice_labels, choice_texts))
            prompt, allowed = _format_arc_prompt(question_text, choices)
            expected = str(ex["answerKey"]).strip().upper()

            raw_out, raw_dt = v1_chat_completion(
                cfg.base_url, model, prompt, cfg.temperature, cfg.max_tokens
            )
            raw_lat_sum += raw_dt
            raw_pred = _parse_choice_letter(raw_out, allowed)
            raw.total += 1
            if raw_pred is None:
                raw.parse_fail += 1
            elif raw_pred == expected:
                raw.correct += 1

            prog_t0 = time.perf_counter()
            prog_out = client.generate(prompt, model=model, temperature=cfg.temperature)
            prog_dt = time.perf_counter() - prog_t0
            prog_lat_sum += prog_dt
            prog_pred = _parse_choice_letter(prog_out, allowed)
            program.total += 1
            if prog_pred is None:
                program.parse_fail += 1
            elif prog_pred == expected:
                program.correct += 1

            if raw_pred != prog_pred:
                disagreements += 1
                if len(samples) < 8:
                    samples.append(
                        {
                            "expected": expected,
                            "raw_pred": raw_pred,
                            "program_pred": prog_pred,
                            "raw_text": raw_out[:300],
                            "program_text": prog_out[:300],
                            "question": question_text[:240],
                        }
                    )

        raw.avg_latency_s = raw_lat_sum / max(1, raw.total)
        program.avg_latency_s = prog_lat_sum / max(1, program.total)
        results.append(
            ModelBenchResult(
                model=model,
                raw_v1=raw,
                program_api=program,
                disagreements=disagreements,
                samples=samples,
            )
        )
    return results


def run_hellaswag(cfg: BenchConfig, split: str = "validation") -> list[ModelBenchResult]:
    rng = random.Random(cfg.seed)
    examples = _load_hellaswag(split)
    if cfg.limit and cfg.limit < len(examples):
        examples = rng.sample(examples, cfg.limit)

    client = OllamaClient(OllamaConfig(base_url=cfg.base_url, temperature=cfg.temperature))
    installed = set(client.list_models())
    models = cfg.models or [m for m in A_RATED_MODELS if m in installed]
    if not models:
        raise OllamaError("No benchmark models available (none installed).")

    labels = ["A", "B", "C", "D"]
    results: list[ModelBenchResult] = []
    for model in models:
        raw = SingleRunStats()
        program = SingleRunStats()
        disagreements = 0
        samples: list[dict[str, Any]] = []
        raw_lat_sum = 0.0
        prog_lat_sum = 0.0

        for ex in examples:
            ctx = str(ex.get("ctx", "")).strip()
            endings = list(ex.get("endings") or [])
            if len(endings) != 4:
                continue

            try:
                expected_idx = int(str(ex.get("label", "0")).strip())
            except Exception:
                continue
            if expected_idx < 0 or expected_idx >= 4:
                continue
            expected = labels[expected_idx]

            choices = list(zip(labels, [str(e).strip() for e in endings]))
            prompt, allowed = _format_arc_prompt(
                question=(
                    "Choose the most likely next sentence to complete the passage.\n\n"
                    + ctx
                ),
                choices=choices,
            )

            raw_out, raw_dt = v1_chat_completion(
                cfg.base_url, model, prompt, cfg.temperature, cfg.max_tokens
            )
            raw_lat_sum += raw_dt
            raw_pred = _parse_choice_letter(raw_out, allowed)
            raw.total += 1
            if raw_pred is None:
                raw.parse_fail += 1
            elif raw_pred == expected:
                raw.correct += 1

            prog_t0 = time.perf_counter()
            prog_out = client.generate(prompt, model=model, temperature=cfg.temperature)
            prog_dt = time.perf_counter() - prog_t0
            prog_lat_sum += prog_dt
            prog_pred = _parse_choice_letter(prog_out, allowed)
            program.total += 1
            if prog_pred is None:
                program.parse_fail += 1
            elif prog_pred == expected:
                program.correct += 1

            if raw_pred != prog_pred:
                disagreements += 1
                if len(samples) < 8:
                    samples.append(
                        {
                            "expected": expected,
                            "raw_pred": raw_pred,
                            "program_pred": prog_pred,
                            "raw_text": raw_out[:300],
                            "program_text": prog_out[:300],
                            "question": ctx[:240],
                        }
                    )

        raw.avg_latency_s = raw_lat_sum / max(1, raw.total)
        program.avg_latency_s = prog_lat_sum / max(1, program.total)
        results.append(
            ModelBenchResult(
                model=model,
                raw_v1=raw,
                program_api=program,
                disagreements=disagreements,
                samples=samples,
            )
        )
    return results


def run_openbookqa(cfg: BenchConfig, split: str = "test") -> list[ModelBenchResult]:
    rng = random.Random(cfg.seed)
    examples = _load_openbookqa(split)
    if cfg.limit and cfg.limit < len(examples):
        examples = rng.sample(examples, cfg.limit)

    client = OllamaClient(OllamaConfig(base_url=cfg.base_url, temperature=cfg.temperature))
    installed = set(client.list_models())
    models = cfg.models or [m for m in A_RATED_MODELS if m in installed]
    if not models:
        raise OllamaError("No benchmark models available (none installed).")

    results: list[ModelBenchResult] = []
    for model in models:
        raw = SingleRunStats()
        program = SingleRunStats()
        disagreements = 0
        samples: list[dict[str, Any]] = []
        raw_lat_sum = 0.0
        prog_lat_sum = 0.0

        for ex in examples:
            question_text = str(ex.get("question_stem", "")).strip()
            ch = ex.get("choices") or {}
            choice_labels = list(ch.get("label") or [])
            choice_texts = list(ch.get("text") or [])
            choices = list(zip(choice_labels, choice_texts))
            if not choices:
                continue

            prompt, allowed = _format_arc_prompt(question_text, choices)
            expected = str(ex.get("answerKey", "")).strip().upper()

            raw_out, raw_dt = v1_chat_completion(
                cfg.base_url, model, prompt, cfg.temperature, cfg.max_tokens
            )
            raw_lat_sum += raw_dt
            raw_pred = _parse_choice_letter(raw_out, allowed)
            raw.total += 1
            if raw_pred is None:
                raw.parse_fail += 1
            elif raw_pred == expected:
                raw.correct += 1

            prog_t0 = time.perf_counter()
            prog_out = client.generate(prompt, model=model, temperature=cfg.temperature)
            prog_dt = time.perf_counter() - prog_t0
            prog_lat_sum += prog_dt
            prog_pred = _parse_choice_letter(prog_out, allowed)
            program.total += 1
            if prog_pred is None:
                program.parse_fail += 1
            elif prog_pred == expected:
                program.correct += 1

            if raw_pred != prog_pred:
                disagreements += 1
                if len(samples) < 8:
                    samples.append(
                        {
                            "expected": expected,
                            "raw_pred": raw_pred,
                            "program_pred": prog_pred,
                            "raw_text": raw_out[:300],
                            "program_text": prog_out[:300],
                            "question": question_text[:240],
                        }
                    )

        raw.avg_latency_s = raw_lat_sum / max(1, raw.total)
        program.avg_latency_s = prog_lat_sum / max(1, program.total)
        results.append(
            ModelBenchResult(
                model=model,
                raw_v1=raw,
                program_api=program,
                disagreements=disagreements,
                samples=samples,
            )
        )
    return results


def run_winogrande(cfg: BenchConfig, split: str = "validation") -> list[ModelBenchResult]:
    rng = random.Random(cfg.seed)
    examples = _load_winogrande(split)
    if cfg.limit and cfg.limit < len(examples):
        examples = rng.sample(examples, cfg.limit)

    client = OllamaClient(OllamaConfig(base_url=cfg.base_url, temperature=cfg.temperature))
    installed = set(client.list_models())
    models = cfg.models or [m for m in A_RATED_MODELS if m in installed]
    if not models:
        raise OllamaError("No benchmark models available (none installed).")

    labels = ["A", "B"]
    results: list[ModelBenchResult] = []
    for model in models:
        raw = SingleRunStats()
        program = SingleRunStats()
        disagreements = 0
        samples: list[dict[str, Any]] = []
        raw_lat_sum = 0.0
        prog_lat_sum = 0.0

        for ex in examples:
            sent = str(ex.get("sentence", "")).strip()
            opt1 = str(ex.get("option1", "")).strip()
            opt2 = str(ex.get("option2", "")).strip()
            ans = str(ex.get("answer", "")).strip()
            if ans not in ("1", "2"):
                continue
            expected = "A" if ans == "1" else "B"

            question_text = (
                "Fill in the blank in the sentence with the better option.\n\n"
                + sent
            )
            choices = [("A", opt1), ("B", opt2)]
            prompt, allowed = _format_arc_prompt(question_text, choices)

            raw_out, raw_dt = v1_chat_completion(
                cfg.base_url, model, prompt, cfg.temperature, cfg.max_tokens
            )
            raw_lat_sum += raw_dt
            raw_pred = _parse_choice_letter(raw_out, allowed)
            raw.total += 1
            if raw_pred is None:
                raw.parse_fail += 1
            elif raw_pred == expected:
                raw.correct += 1

            prog_t0 = time.perf_counter()
            prog_out = client.generate(prompt, model=model, temperature=cfg.temperature)
            prog_dt = time.perf_counter() - prog_t0
            prog_lat_sum += prog_dt
            prog_pred = _parse_choice_letter(prog_out, allowed)
            program.total += 1
            if prog_pred is None:
                program.parse_fail += 1
            elif prog_pred == expected:
                program.correct += 1

            if raw_pred != prog_pred:
                disagreements += 1
                if len(samples) < 8:
                    samples.append(
                        {
                            "expected": expected,
                            "raw_pred": raw_pred,
                            "program_pred": prog_pred,
                            "raw_text": raw_out[:300],
                            "program_text": prog_out[:300],
                            "question": sent[:240],
                        }
                    )

        raw.avg_latency_s = raw_lat_sum / max(1, raw.total)
        program.avg_latency_s = prog_lat_sum / max(1, program.total)
        results.append(
            ModelBenchResult(
                model=model,
                raw_v1=raw,
                program_api=program,
                disagreements=disagreements,
                samples=samples,
            )
        )
    return results


def run_boolq(cfg: BenchConfig, split: str = "validation") -> list[ModelBenchResult]:
    rng = random.Random(cfg.seed)
    examples = _load_boolq(split)
    if cfg.limit and cfg.limit < len(examples):
        examples = rng.sample(examples, cfg.limit)

    client = OllamaClient(OllamaConfig(base_url=cfg.base_url, temperature=cfg.temperature))
    installed = set(client.list_models())
    models = cfg.models or [m for m in A_RATED_MODELS if m in installed]
    if not models:
        raise OllamaError("No benchmark models available (none installed).")

    results: list[ModelBenchResult] = []
    for model in models:
        raw = SingleRunStats()
        program = SingleRunStats()
        disagreements = 0
        samples: list[dict[str, Any]] = []
        raw_lat_sum = 0.0
        prog_lat_sum = 0.0

        for ex in examples:
            passage = str(ex.get("passage", "")).strip()
            # BoolQ passages can be long and slow down local inference substantially.
            # We truncate to keep the benchmark practical while remaining consistent
            # across backends and models.
            passage = passage[:1200]
            question = str(ex.get("question", "")).strip()
            expected_bool = bool(ex.get("answer", False))
            expected = "A" if expected_bool else "B"

            question_text = (
                "Read the passage and answer the yes/no question.\n\n"
                "Passage:\n"
                + passage
                + "\n\nQuestion:\n"
                + question
            )
            choices = [("A", "Yes"), ("B", "No")]
            prompt, allowed = _format_arc_prompt(question_text, choices)

            raw_out, raw_dt = v1_chat_completion(
                cfg.base_url, model, prompt, cfg.temperature, cfg.max_tokens
            )
            raw_lat_sum += raw_dt
            raw_pred = _parse_choice_letter(raw_out, allowed)
            raw.total += 1
            if raw_pred is None:
                raw.parse_fail += 1
            elif raw_pred == expected:
                raw.correct += 1

            prog_t0 = time.perf_counter()
            prog_out = client.generate(prompt, model=model, temperature=cfg.temperature)
            prog_dt = time.perf_counter() - prog_t0
            prog_lat_sum += prog_dt
            prog_pred = _parse_choice_letter(prog_out, allowed)
            program.total += 1
            if prog_pred is None:
                program.parse_fail += 1
            elif prog_pred == expected:
                program.correct += 1

            if raw_pred != prog_pred:
                disagreements += 1
                if len(samples) < 8:
                    samples.append(
                        {
                            "expected": expected,
                            "raw_pred": raw_pred,
                            "program_pred": prog_pred,
                            "raw_text": raw_out[:300],
                            "program_text": prog_out[:300],
                            "question": question[:240],
                        }
                    )

        raw.avg_latency_s = raw_lat_sum / max(1, raw.total)
        program.avg_latency_s = prog_lat_sum / max(1, program.total)
        results.append(
            ModelBenchResult(
                model=model,
                raw_v1=raw,
                program_api=program,
                disagreements=disagreements,
                samples=samples,
            )
        )
    return results


def render_results(results: list[ModelBenchResult], title: str) -> str:
    lines: list[str] = []
    lines.append(title)
    lines.append("Backend A: raw /v1/chat/completions")
    lines.append("Backend B: program /api/generate")
    lines.append("")
    lines.append(
        "{:<26} {:>7} {:>6} {:>7}  {:>8} {:>7} {:>8}  {:>5}".format(
            "MODEL", "RAW_ACC", "RAW_PF", "RAW_LAT", "PROG_ACC", "PROG_PF", "PROG_LAT", "DISAG"
        )
    )
    for r in results:
        lines.append(
            "{:<26} {:>7.3f} {:>6d} {:>7.2f}  {:>8.3f} {:>7d} {:>8.2f}  {:>5d}".format(
                r.model,
                r.raw_v1.accuracy,
                r.raw_v1.parse_fail,
                r.raw_v1.avg_latency_s,
                r.program_api.accuracy,
                r.program_api.parse_fail,
                r.program_api.avg_latency_s,
                r.disagreements,
            )
        )
    lines.append("")
    for r in results:
        if r.samples:
            lines.append(f"Disagreement samples for {r.model}:")
            for i, s in enumerate(r.samples, 1):
                lines.append(
                    "{:d}. expected={} raw={} program={}".format(
                        i, s["expected"], s["raw_pred"], s["program_pred"]
                    )
                )
                lines.append("   q: " + s["question"])
                lines.append("   raw: " + s["raw_text"])
                lines.append("   program: " + s["program_text"])
            break
    return "\n".join(lines)
