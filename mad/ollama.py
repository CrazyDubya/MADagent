"""Ollama integration for MADagent.

Provides:
- A-rated model selection/fallback
- Text generation helpers
- Deterministic smoke checks for local model validation
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


# Benchmarked locally as best strict-following defaults.
A_RATED_MODELS: list[str] = [
    "gemma2:9b",
    "llama3:8b",
    "qwen-128k:latest",
    "qwen2.5:3b",
    "gemma2:2b",
]

# Models we prefer when the caller wants a tool-capable default.
TOOL_RATED_MODELS: list[str] = [
    "qwen-128k:latest",
    "qwen2.5:3b",
    "mistral:7b",
    "qwen2.5:1.5b",
    "smollm2:1.7b",
]


@dataclass
class OllamaConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "auto"  # explicit model name, "auto" (A-rated), or "auto_tools" (tool-capable)
    temperature: float = 0.0
    timeout_s: int = 180


@dataclass
class SmokeCase:
    prompt: str
    expected: str


@dataclass
class SmokeResult:
    model: str
    passed: int
    total: int
    avg_latency_s: float
    details: list[dict[str, Any]]


class OllamaError(RuntimeError):
    """Raised when local Ollama operations fail."""


class OllamaClient:
    """Client wrapper for local Ollama HTTP API."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise OllamaError(f"Ollama HTTP error {exc.code} at {path}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(f"Ollama connection error at {self.config.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Invalid JSON response from Ollama at {path}") from exc

    def list_models(self) -> list[str]:
        body = self._request_json("/api/tags")
        models = body.get("models", [])
        names: list[str] = []
        if isinstance(models, list):
            for model in models:
                if isinstance(model, dict):
                    name = model.get("name")
                    if isinstance(name, str):
                        names.append(name)
        return names

    def show(self, name: str) -> dict[str, Any]:
        """Return Ollama model metadata via /api/show."""
        return self._request_json("/api/show", payload={"name": name})

    def ps(self) -> dict[str, Any]:
        """Return /api/ps payload describing currently loaded models."""
        return self._request_json("/api/ps")

    def runtime_context_length(self, name: str) -> int | None:
        """Best-effort: return the effective context length currently used by Ollama for a loaded model."""
        try:
            body = self.ps()
        except OllamaError:
            return None
        models = body.get("models", [])
        if not isinstance(models, list):
            return None
        for m in models:
            if not isinstance(m, dict):
                continue
            if str(m.get("name") or "") != name and str(m.get("model") or "") != name:
                continue
            v = m.get("context_length", None)
            try:
                return int(v)
            except Exception:
                return None
        return None

    def capabilities(self, name: str) -> list[str]:
        """Return the model capabilities list from /api/show (e.g. ['completion','tools'])."""
        try:
            body = self.show(name)
        except OllamaError:
            return []
        caps = body.get("capabilities", [])
        if not isinstance(caps, list):
            return []
        out: list[str] = []
        for c in caps:
            if isinstance(c, str):
                out.append(c)
        return out

    def supports_tools(self, name: str) -> bool:
        return "tools" in set(self.capabilities(name))

    def context_length(self, name: str) -> int | None:
        """Best-effort: return model context length in tokens."""
        try:
            body = self.show(name)
        except OllamaError:
            return None
        model_info = body.get("model_info", {})
        if isinstance(model_info, dict):
            for k, v in model_info.items():
                if isinstance(k, str) and k.lower().endswith(".context_length"):
                    try:
                        return int(v)
                    except Exception:
                        return None
        return None

    def resolve_model(self, installed: list[str] | None = None) -> str:
        installed_models = set(installed if installed is not None else self.list_models())
        configured = (self.config.model or "auto").strip()
        if configured != "auto":
            if configured == "auto_tools":
                for candidate in TOOL_RATED_MODELS:
                    if candidate in installed_models and self.supports_tools(candidate):
                        return candidate
                for candidate in sorted(installed_models):
                    if self.supports_tools(candidate):
                        return candidate
                raise OllamaError("No tool-capable Ollama model is installed locally.")
            if configured not in installed_models:
                raise OllamaError(f"Configured model is not installed: {configured}")
            return configured
        for candidate in A_RATED_MODELS:
            if candidate in installed_models:
                return candidate
        raise OllamaError("No A-rated Ollama model is installed locally.")

    def generate(self, prompt: str, model: str | None = None,
                 temperature: float | None = None) -> str:
        chosen_model = model or self.resolve_model()
        temp = self.config.temperature if temperature is None else temperature
        body = self._request_json(
            "/api/generate",
            payload={
                "model": chosen_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temp},
            },
        )
        return str(body.get("response", "")).strip()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 256,
    ) -> str:
        """OpenAI-compatible chat completions via Ollama's /v1 endpoint."""
        chosen_model = model or self.resolve_model()
        temp = self.config.temperature if temperature is None else temperature
        body = self._request_json(
            "/v1/chat/completions",
            payload={
                "model": chosen_model,
                "messages": messages,
                "temperature": temp,
                "max_tokens": max_tokens,
            },
        )
        content = ""
        try:
            content = str(body["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            content = ""
        # Some completion-only models produce placeholder tokens in /v1 chat.
        if content.startswith("<unused") and content.count("<unused") >= 5:
            prompt = ""
            for m in messages:
                role = str(m.get("role", "user")).upper()
                prompt += f"{role}:\n{m.get('content','')}\n\n"
            prompt += "ASSISTANT:\n"
            return self.generate(prompt, model=chosen_model, temperature=temp)
        return content

    def generate_with_model(self, prompt: str, model: str | None = None,
                            temperature: float | None = None) -> tuple[str, str]:
        chosen_model = model or self.resolve_model()
        return chosen_model, self.generate(prompt, model=chosen_model, temperature=temperature)

    def installed_a_models(self) -> list[str]:
        installed = set(self.list_models())
        return [m for m in A_RATED_MODELS if m in installed]

    def installed_tool_models(self) -> list[str]:
        # Prefer a deterministic order (alphabetical) so results are stable.
        names = sorted(self.list_models())
        return [n for n in names if self.supports_tools(n)]

    def run_smoke(
        self,
        models: list[str] | None = None,
        cases: list[SmokeCase] | None = None,
        temperature: float = 0.0,
    ) -> list[SmokeResult]:
        selected = models or self.installed_a_models()
        if not selected:
            raise OllamaError("No models selected for smoke run.")
        checks = cases or [
            SmokeCase(prompt="Reply with exactly OK", expected="OK"),
            SmokeCase(prompt="Reply with exactly 4", expected="4"),
        ]
        results: list[SmokeResult] = []
        for model in selected:
            latencies: list[float] = []
            details: list[dict[str, Any]] = []
            passed = 0
            for case in checks:
                started = time.perf_counter()
                response = self.generate(case.prompt, model=model, temperature=temperature)
                elapsed = time.perf_counter() - started
                latencies.append(elapsed)
                ok = response == case.expected
                if ok:
                    passed += 1
                details.append(
                    {
                        "prompt": case.prompt,
                        "expected": case.expected,
                        "response": response,
                        "passed": ok,
                        "latency_s": round(elapsed, 3),
                    }
                )
            results.append(
                SmokeResult(
                    model=model,
                    passed=passed,
                    total=len(checks),
                    avg_latency_s=(sum(latencies) / len(latencies)) if latencies else 0.0,
                    details=details,
                )
            )
        return results
