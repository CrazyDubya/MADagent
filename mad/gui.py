"""Simple local GUI for interacting with MADagent."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext
from typing import Any

from mad.agent import Agent, AgentConfig


class AgentGuiApp:
    """Small Tkinter interface for sending messages to Agent.process_input."""

    def __init__(self, root: tk.Tk, config: AgentConfig) -> None:
        self.root = root
        self.root.title("MADagent")
        self.root.geometry("900x620")

        self.agent = Agent(config=config)
        self._queue: queue.Queue[tuple[str, dict[str, Any] | None, str | None]] = queue.Queue()
        self._busy = False

        self._build_ui()
        self._append_system("GUI ready. Enter a request and press Send.")
        self.root.after(100, self._poll_results)

    def _build_ui(self) -> None:
        top_bar = tk.Frame(self.root)
        top_bar.pack(fill=tk.X, padx=8, pady=6)

        self.status_var = tk.StringVar(value="Idle")
        tk.Label(top_bar, textvariable=self.status_var, anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(top_bar, text="Reset Agent", command=self._reset_agent).pack(side=tk.RIGHT, padx=4)
        tk.Button(top_bar, text="Clear Chat", command=self._clear_chat).pack(side=tk.RIGHT, padx=4)

        self.chat = scrolledtext.ScrolledText(
            self.root,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Menlo", 12),
        )
        self.chat.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        bottom = tk.Frame(self.root)
        bottom.pack(fill=tk.X, padx=8, pady=(0, 8))

        self.input_text = tk.Text(bottom, height=4, wrap=tk.WORD, font=("Menlo", 12))
        self.input_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.input_text.bind("<Command-Return>", self._on_send_event)
        self.input_text.bind("<Control-Return>", self._on_send_event)

        send_col = tk.Frame(bottom)
        send_col.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))
        self.send_btn = tk.Button(send_col, text="Send", width=12, command=self._on_send)
        self.send_btn.pack(pady=(0, 6))
        tk.Label(send_col, text="Cmd/Ctrl+Enter").pack()

    def _append_line(self, prefix: str, message: str) -> None:
        self.chat.configure(state=tk.NORMAL)
        self.chat.insert(tk.END, f"{prefix}\n{message}\n\n")
        self.chat.see(tk.END)
        self.chat.configure(state=tk.DISABLED)

    def _append_user(self, message: str) -> None:
        self._append_line("You", message)

    def _append_system(self, message: str) -> None:
        self._append_line("System", message)

    def _append_agent(self, payload: dict[str, Any]) -> None:
        self._append_line("MADagent", json.dumps(payload, indent=2, default=str))

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.send_btn.configure(state=state)
        self.status_var.set("Processing..." if busy else "Idle")

    def _on_send_event(self, _event: tk.Event[Any]) -> str:
        self._on_send()
        return "break"

    def _on_send(self) -> None:
        if self._busy:
            return
        text = self.input_text.get("1.0", tk.END).strip()
        if not text:
            return
        self.input_text.delete("1.0", tk.END)
        self._append_user(text)
        self._set_busy(True)

        worker = threading.Thread(target=self._run_agent, args=(text,), daemon=True)
        worker.start()

    def _run_agent(self, text: str) -> None:
        try:
            result = self.agent.process_input(text)
            self._queue.put((text, result, None))
        except Exception as exc:  # pragma: no cover - UI error surface
            self._queue.put((text, None, str(exc)))

    def _poll_results(self) -> None:
        try:
            while True:
                _text, result, err = self._queue.get_nowait()
                if err is not None:
                    self._append_system(f"Error: {err}")
                elif result is not None:
                    self._append_agent(result)
                self._set_busy(False)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_results)

    def _clear_chat(self) -> None:
        self.chat.configure(state=tk.NORMAL)
        self.chat.delete("1.0", tk.END)
        self.chat.configure(state=tk.DISABLED)

    def _reset_agent(self) -> None:
        self.agent.reset("gui_manual_reset")
        self._append_system("Agent reset recorded as continuity event.")


def launch_gui(
    data_dir: str | None = None,
    use_ollama_for_intents: bool = False,
    ollama_model: str = "auto",
    ollama_base_url: str = "http://127.0.0.1:11434",
    ollama_temperature: float = 0.0,
) -> int:
    root = tk.Tk()
    config = AgentConfig(
        data_dir=Path(data_dir) if data_dir else None,
        use_ollama_for_intents=use_ollama_for_intents,
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
        ollama_temperature=ollama_temperature,
    )
    AgentGuiApp(root, config=config)
    root.mainloop()
    return 0
