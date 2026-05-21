"""Tests for core Ollama integration."""

import pytest

from mad.agent import Agent, AgentConfig
from mad.ollama import OllamaClient, OllamaConfig, OllamaError, SmokeCase


class StubOllama:
    """Simple test double for Agent intent generation."""

    def __init__(self, response: str) -> None:
        self.response = response

    def generate(self, prompt: str, model: str | None = None,
                 temperature: float | None = None) -> str:
        return self.response


class FakeClient(OllamaClient):
    """Ollama client that avoids network calls for smoke tests."""

    def __init__(self) -> None:
        super().__init__(OllamaConfig())

    def generate(self, prompt: str, model: str | None = None,
                 temperature: float | None = None) -> str:
        if model == "m1" and "exactly OK" in prompt:
            return "OK"
        if model == "m1" and "exactly 4" in prompt:
            return "4"
        if model == "m2" and "exactly OK" in prompt:
            return "OK"
        return "not_expected"


class TestOllamaClient:
    def test_resolve_model_auto_prefers_a_rated_order(self):
        client = OllamaClient(OllamaConfig(model="auto"))
        chosen = client.resolve_model(
            installed=["qwen2.5:3b", "gemma2:2b", "random-model:latest"]
        )
        assert chosen == "qwen2.5:3b"

    def test_resolve_model_explicit_missing_raises(self):
        client = OllamaClient(OllamaConfig(model="llama3.1:8b"))
        with pytest.raises(OllamaError):
            client.resolve_model(installed=["gemma2:2b"])

    def test_run_smoke_scores_per_model(self):
        client = FakeClient()
        results = client.run_smoke(
            models=["m1", "m2"],
            cases=[
                SmokeCase(prompt="Reply with exactly OK", expected="OK"),
                SmokeCase(prompt="Reply with exactly 4", expected="4"),
            ],
            temperature=0.0,
        )
        by_model = {r.model: r for r in results}
        assert by_model["m1"].passed == 2
        assert by_model["m2"].passed == 1
        assert by_model["m1"].total == 2


class TestAgentIntentWithOllama:
    def test_generate_intent_uses_ollama_json_payload(self):
        agent = Agent(config=AgentConfig(use_ollama_for_intents=True))
        agent.ollama = StubOllama(
            '{"goal":"read file README.md","why_now":"user asked","constraints":["read-only"]}'
        )
        intent = agent._generate_intent(
            text="please read README",
            context={"recent": [], "relevant": [], "facts": []},
            trace_id="trace123",
        )
        assert intent.goal == "read file README.md"
        assert intent.why_now == "user asked"
        assert intent.constraints == ["read-only"]

    def test_generate_intent_falls_back_on_invalid_ollama_response(self):
        agent = Agent(config=AgentConfig(use_ollama_for_intents=True))
        agent.ollama = StubOllama("this is not json")
        intent = agent._generate_intent(
            text="list directory",
            context={"recent": [], "relevant": [], "facts": []},
            trace_id="trace456",
        )
        assert intent.goal == "list directory"
        assert intent.why_now == "User requested"
        assert intent.constraints == []
