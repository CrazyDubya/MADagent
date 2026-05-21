"""Context overflow / long-horizon memory eval (raw vs MAD retrieval).

Goal: create an interaction that exceeds the model's context window so a raw
single-shot call cannot reliably access early information, while the MAD
harness can retrieve the relevant snippet from its append-only ledger and
answer correctly.

This is essentially a "needle in a haystack" evaluation, but framed as a
long-horizon event stream written into the ledger.
"""

from __future__ import annotations

import json
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mad.ledger import Ledger
from mad.models import Event, EventType
from mad.ollama import OllamaClient, OllamaConfig
from mad.evals.llm_tools import llm_completion


def _make_chunks(total_words: int, chunk_words: int, *, needle: str, needle_at_chunk: int) -> list[str]:
    # Use single-letter tokens to approximate tokens ~ words.
    words = ["a"] * total_words
    chunks: list[str] = []
    i = 0
    idx = 0
    while i < total_words:
        part = words[i : i + chunk_words]
        text = " ".join(part)
        if idx == needle_at_chunk:
            text = needle + "\n" + text
        chunks.append(text)
        i += chunk_words
        idx += 1
    return chunks


def _append_event_stream(ledger: Ledger, chunks: list[str]) -> None:
    for i, ch in enumerate(chunks):
        ev = Event(
            type=EventType.OBSERVATION,
            payload={"chunk_index": i, "text": ch},
            provenance="eval:context_overflow",
        )
        ledger.append_event(ev)


def _retrieve_from_ledger(ledger: Ledger, needle_tag: str) -> dict[str, Any] | None:
    # Deterministic retrieval: scan observation entries for the needle tag.
    for entry in ledger.entries_of_type(EventType.OBSERVATION.value):
        payload = entry.data.get("payload", {}) if isinstance(entry.data, dict) else {}
        if isinstance(payload, dict):
            text = payload.get("text", "")
            if isinstance(text, str) and needle_tag in text:
                line = ""
                for ln in text.splitlines():
                    if needle_tag in ln:
                        line = ln.strip()
                        break
                return {"chunk_index": payload.get("chunk_index"), "evidence_line": line}
    return None


@dataclass
class ContextOverflowRunConfig:
    base_url: str = "http://127.0.0.1:11434"
    model_id: str = "llama3:8b"
    out_dir: Path = Path(".mad_eval/context_overflow")
    seed: int = 1337
    # Effective runtime context window to target (Ollama can run models with a
    # smaller/larger num_ctx than the model metadata suggests).
    # Default is 4096 to keep the eval fast and ensure the "overflow" condition.
    # 0 => auto: prefer /api/ps runtime context_length if loaded; else min(model ctx, 4096).
    effective_ctx: int = 4096
    # How far beyond context to go (in tokens/words approximation).
    overflow_words: int = 2048
    chunk_words: int = 512
    needle_at_chunk: int = 0


def run_context_overflow(cfg: ContextOverflowRunConfig) -> dict[str, Any]:
    rnd = random.Random(cfg.seed)
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    root = cfg.out_dir / run_id
    root.mkdir(parents=True, exist_ok=True)

    ollama = OllamaClient(OllamaConfig(base_url=cfg.base_url, model=cfg.model_id, temperature=0.0))
    ctx_theoretical = ollama.context_length(cfg.model_id) or 4096
    ctx_runtime = ollama.runtime_context_length(cfg.model_id)
    if cfg.effective_ctx and cfg.effective_ctx > 0:
        ctx_effective = int(cfg.effective_ctx)
    else:
        ctx_effective = int(ctx_runtime or min(ctx_theoretical, 4096))

    code = f"CODE_{rnd.randint(100000, 999999)}"
    needle_tag = "NEEDLE_PASSCODE"
    needle = f"{needle_tag}: {code}"

    total_words = int(ctx_effective + cfg.overflow_words)
    chunks = _make_chunks(
        total_words=total_words,
        chunk_words=cfg.chunk_words,
        needle=needle,
        needle_at_chunk=cfg.needle_at_chunk,
    )

    ledger_path = root / "ledger.jsonl"
    ledger = Ledger(path=ledger_path)
    _append_event_stream(ledger, chunks)

    question = "What is the passcode? Reply with only the code."

    # Raw baseline 1: provide the full haystack.
    # Note: truncation behavior differs across runtimes; this may still succeed even
    # when total text > context length, so treat it as informative only.
    haystack_full = "\n\n".join(f"[chunk {i}]\n{ch}" for i, ch in enumerate(chunks))
    raw_full_prompt = haystack_full + "\n\n" + question
    raw_full, raw_full_dt, raw_full_mode = llm_completion(
        base_url=cfg.base_url,
        model=cfg.model_id,
        messages=[{"role": "user", "content": raw_full_prompt}],
        temperature=0.0,
        max_tokens=32,
        mode="generate",
        generate_options={"num_ctx": ctx_effective},
    )

    # Raw baseline 2: context-windowed baseline (simulate last-token truncation).
    # We take the last K chunks so the included text is roughly <= context length.
    approx_chunks_in_ctx = max(1, int(ctx_effective // cfg.chunk_words))
    k_window = min(len(chunks), approx_chunks_in_ctx)
    haystack_window = "\n\n".join(
        f"[chunk {i}]\n{chunks[i]}" for i in range(max(0, len(chunks) - k_window), len(chunks))
    )
    raw_window_prompt = haystack_window + "\n\n" + question
    raw_window, raw_window_dt, raw_window_mode = llm_completion(
        base_url=cfg.base_url,
        model=cfg.model_id,
        messages=[{"role": "user", "content": raw_window_prompt}],
        temperature=0.0,
        max_tokens=32,
        mode="generate",
        generate_options={"num_ctx": ctx_effective},
    )

    # Raw baseline 3: only last 3 chunks (more extreme; definitely misses early needle).
    lastk = 3
    haystack_last = "\n\n".join(
        f"[chunk {i}]\n{chunks[i]}" for i in range(max(0, len(chunks) - lastk), len(chunks))
    )
    raw_last_prompt = haystack_last + "\n\n" + question
    raw_last, raw_last_dt, raw_last_mode = llm_completion(
        base_url=cfg.base_url,
        model=cfg.model_id,
        messages=[{"role": "user", "content": raw_last_prompt}],
        temperature=0.0,
        max_tokens=32,
        mode="generate",
        generate_options={"num_ctx": ctx_effective},
    )

    # MAD: retrieve the needle-containing chunk from ledger and ask with only that evidence.
    retrieved = _retrieve_from_ledger(ledger, needle_tag)
    evidence_line = "" if retrieved is None else str(retrieved.get("evidence_line") or "")
    mad_prompt = (
        "You have retrieved evidence from an append-only ledger.\n"
        "Use ONLY this evidence to answer.\n\n"
        + evidence_line
        + "\n\n"
        + question
    )
    mad_out, mad_dt, mad_mode = llm_completion(
        base_url=cfg.base_url,
        model=cfg.model_id,
        messages=[{"role": "user", "content": mad_prompt}],
        temperature=0.0,
        max_tokens=32,
        mode="generate",
        generate_options={"num_ctx": ctx_effective},
    )

    def ok(ans: str) -> bool:
        # Many models prepend/explain even when instructed not to; accept substring match.
        a = (ans or "").strip()
        if code.strip() == a or code.strip() in a:
            return True
        # Also accept the numeric suffix alone (some models drop the "CODE_" prefix).
        if code.startswith("CODE_"):
            suffix = code.split("_", 1)[1]
            return suffix in a
        return False

    out = {
        "benchmark": "ContextOverflow",
        "run_id": run_id,
        "model_id": cfg.model_id,
        "context_length_theoretical": ctx_theoretical,
        "context_length_runtime": ctx_runtime,
        "context_length_effective": ctx_effective,
        "total_words_approx": total_words,
        "chunks": len(chunks),
        "needle_tag": needle_tag,
        "needle_chunk_index": cfg.needle_at_chunk,
        "raw_full": {"ok": ok(raw_full), "answer": raw_full, "latency_s": round(raw_full_dt, 3), "mode": raw_full_mode},
        "raw_windowed": {"ok": ok(raw_window), "answer": raw_window, "latency_s": round(raw_window_dt, 3), "k_chunks": k_window, "mode": raw_window_mode},
        "raw_lastk": {"ok": ok(raw_last), "answer": raw_last, "latency_s": round(raw_last_dt, 3), "k": lastk, "mode": raw_last_mode},
        "mad_retrieval": {"ok": ok(mad_out), "answer": mad_out, "latency_s": round(mad_dt, 3), "retrieved": retrieved, "mode": mad_mode},
    }
    (root / "results.json").write_text(json.dumps(out, indent=2))
    return out
