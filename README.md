# MADagent
A bad idea

## Ollama integration (cohesive CLI)

Run prompts through the A-rated local models:

```bash
uv run python -m mad.cli ask "Reply with exactly OK" --all
```

Auto-pick the first installed A-rated model:

```bash
uv run python -m mad.cli ask "Summarize this repo in one line."
```

Strict smoke checks (default: installed A-rated models):

```bash
uv run python -m mad.cli smoke
```

## Agent runtime usage

Enable Ollama-backed intent generation from core runtime:

```python
from mad.agent import Agent, AgentConfig

agent = Agent(
    config=AgentConfig(
        use_ollama_for_intents=True,
        ollama_model="auto",  # or an explicit local model
    )
)
response = agent.process_input("list files in current directory")
```

## GUI

Launch a simple local GUI:

```bash
uv run python -m mad.cli gui
```

Launch GUI with Ollama-backed intent generation:

```bash
uv run python -m mad.cli gui --use-ollama-intents --ollama-model auto
```

## Spec Audit

Implementation audit against the original brief:

- `IMPLEMENTATION_STATUS.md`
