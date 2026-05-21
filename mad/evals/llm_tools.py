"""Lightweight LLM tool-calling loop (stdlib HTTP).

We avoid heavyweight HTTP clients in eval codepaths and talk to Ollama's
OpenAI-compatible endpoints with urllib.

Supports two modes:
- Native OpenAI-compatible tool calling (preferred when the model/runtime supports it)
- A fallback explicit tool-call tag format:
  <function=ToolName>{"param": "value"}</function>
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from mad.governance import GovernanceLayer
from mad.models import Plan, PlanStep, RiskProfile


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters_json_schema: dict[str, Any]


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    call_id: str = ""
    # requested: model requested the call; executed: tool implementation ran;
    # denied: governance blocked execution.
    status: str = "requested"
    ok: bool | None = None
    error: str = ""


@dataclass
class ToolResult:
    ok: bool
    result: Any = None
    error: str = ""


@dataclass
class AgentRun:
    final_text: str
    tool_calls: list[ToolCall]
    total_latency_s: float


class NativeToolsUnsupported(RuntimeError):
    """Raised when the runtime/model rejects native tool calling."""


_TOOL_CALL_RE = re.compile(
    r"<function\s*=\s*([^>]+)>\s*(\{.*?\})\s*</function>",
    re.DOTALL,
)


def v1_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    try:
        content = payload["choices"][0]["message"]["content"]
    except Exception:
        content = ""
    return str(content or "").strip(), dt


def _build_openai_tools_payload(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in tools:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_json_schema,
                },
            }
        )
    return out


def v1_chat_completion_with_tools(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[ToolSpec],
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> tuple[dict[str, Any], list[ToolCall], float]:
    """Return (assistant_message, tool_calls, latency_s).

    Uses OpenAI-compatible tool calling when supported by the model/runtime.
    """
    t0 = time.perf_counter()
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": _build_openai_tools_payload(tools),
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Ollama returns structured JSON errors. Surface them and allow callers to
        # decide whether to fall back to non-native tool calling.
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        msg = ""
        try:
            err = json.loads(raw) if raw else {}
            msg = str(((err.get("error") or {}) if isinstance(err, dict) else {}).get("message") or "")
        except Exception:
            msg = ""
        if "does not support tools" in msg.lower():
            raise NativeToolsUnsupported(msg or "model does not support tools") from exc
        raise
    dt = time.perf_counter() - t0

    msg = {}
    try:
        msg = payload["choices"][0]["message"] or {}
    except Exception:
        msg = {}
    assistant_message: dict[str, Any] = {"role": "assistant"}
    # Per OpenAI spec, content may be null when tool calls are present.
    if "content" in msg:
        assistant_message["content"] = msg.get("content")
    else:
        assistant_message["content"] = ""
    if "tool_calls" in msg:
        assistant_message["tool_calls"] = msg.get("tool_calls")

    content = str(assistant_message.get("content") or "").strip()
    tcalls: list[ToolCall] = []
    raw_calls = msg.get("tool_calls", [])
    if isinstance(raw_calls, list):
        for c in raw_calls:
            if not isinstance(c, dict):
                continue
            fn = c.get("function", {})
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name") or "").strip()
            args_raw = fn.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else {}
            except Exception:
                args = {}
            if not isinstance(args, dict):
                args = {}
            tcalls.append(ToolCall(tool=name, args=args, call_id=str(c.get("id") or "")))
    return assistant_message, tcalls, dt


def ollama_generate_completion(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 256,
    options: dict[str, Any] | None = None,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    opts: dict[str, Any] = {"temperature": temperature, "num_predict": int(max_tokens)}
    if options:
        # Allow callers to override defaults (e.g., num_ctx).
        for k, v in options.items():
            opts[k] = v
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": opts,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return str(payload.get("response", "") or "").strip(), dt


def ollama_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 256,
    options: dict[str, Any] | None = None,
) -> tuple[str, float]:
    """Ollama-native chat endpoint (/api/chat) with options like num_ctx."""
    t0 = time.perf_counter()
    opts: dict[str, Any] = {"temperature": temperature, "num_predict": int(max_tokens)}
    if options:
        for k, v in options.items():
            opts[k] = v
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": opts,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = payload.get("message", {}) if isinstance(payload, dict) else {}
    if isinstance(msg, dict):
        return str(msg.get("content") or "").strip(), dt
    return "", dt


def _messages_to_prompt(messages: list[dict[str, str]]) -> str:
    # Simple role-tag format; works well enough for local completion models.
    parts: list[str] = []
    for m in messages:
        role = str(m.get("role", "user")).upper()
        content = str(m.get("content", ""))
        parts.append(f"{role}:\n{content}\n")
    parts.append("ASSISTANT:\n")
    return "\n".join(parts)


def _looks_like_unused_tokens(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if t.startswith("<unused") and t.count("<unused") >= 5:
        return True
    return False


def llm_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 256,
    mode: str = "auto",  # auto|chat|generate
    generate_options: dict[str, Any] | None = None,
) -> tuple[str, float, str]:
    """Return (text, latency_s, used_mode)."""
    if mode not in {"auto", "chat", "generate"}:
        mode = "auto"

    if mode in {"auto", "chat"}:
        out, dt = v1_chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if mode == "chat" or not _looks_like_unused_tokens(out):
            return out, dt, "chat"

    prompt = _messages_to_prompt(messages)
    # Prefer /api/chat so we can pass options like num_ctx.
    try:
        out2, dt2 = ollama_chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            options=generate_options,
        )
        return out2, dt2, "api_chat"
    except Exception:
        out3, dt3 = ollama_generate_completion(
            base_url=base_url,
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            options=generate_options,
        )
        return out3, dt3, "generate"


def parse_first_tool_call(text: str) -> ToolCall | None:
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    tool = m.group(1).strip()
    raw = m.group(2).strip()
    try:
        args = json.loads(raw)
    except Exception:
        args = {}
    if not isinstance(args, dict):
        args = {}
    return ToolCall(tool=tool, args=args)


def build_tool_calling_system_prompt(tools: list[ToolSpec], extra: str = "") -> str:
    tool_lines: list[str] = []
    for t in tools:
        tool_lines.append(json.dumps({"name": t.name, "description": t.description, "parameters": t.parameters_json_schema}, indent=2))
    prompt = (
        "# Instructions\n"
        "You are a helpful assistant. You will be given a task and have access to a set of functions.\n"
        "You may call functions one at a time before giving the final answer.\n\n"
        "## Available Functions\n"
        + "\n\n".join(tool_lines)
        + "\n\n"
        "## Function Calling\n"
        "If you choose to call a function, include the call in exactly this format:\n\n"
        "<function=function_name>{\"param1\": \"val1\", ...}</function>\n\n"
        "After calling a function, stop. The next user message will contain the function result.\n"
        "Tool result messages will be prefixed with 'TOOL_RESULT <tool_name>:' and then a JSON object on following lines.\n"
    )
    if extra:
        prompt += "\n\n## Additional Instructions\n" + extra
    return prompt


def build_native_tool_system_prompt(tools: list[ToolSpec], extra: str = "") -> str:
    # Keep this short; with native tool calling, the schema is provided out-of-band
    # via the OpenAI "tools" request field.
    names = ", ".join([t.name for t in tools])
    prompt = (
        "# Instructions\n"
        "You are a tool-using assistant.\n"
        "When a task requires interacting with the workspace, you MUST call the appropriate tool.\n"
        "Do not guess file contents. Do not claim you wrote files unless you called write_file successfully.\n"
        "After you have completed the task, respond briefly.\n\n"
        f"Available tools: {names}\n"
    )
    if extra:
        prompt += "\n" + extra.strip() + "\n"
    return prompt


def run_tool_loop(
    *,
    base_url: str,
    model: str,
    user_query: str,
    tools: list[ToolSpec],
    tool_impls: dict[str, Callable[[dict[str, Any]], ToolResult]],
    governance: GovernanceLayer | None = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
    max_iters: int = 8,
    system_extra: str = "",
    use_native_tools: bool = True,
    accept_tag_tool_calls: bool = True,
    native_tools_required: bool = False,
) -> AgentRun:
    system_prompt = (
        build_native_tool_system_prompt(tools, extra=system_extra)
        if use_native_tools
        else build_tool_calling_system_prompt(tools, extra=system_extra)
    )
    # Use Any-typed messages here because OpenAI tool calling requires role="tool"
    # messages with tool_call_id.
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    calls: list[ToolCall] = []
    total_dt = 0.0
    final_text = ""

    def _format_tool_content(tool: str, payload: dict[str, Any]) -> str:
        # Ollama/OpenAI tool messages are plain strings. Many local models do better
        # with concise, human-readable tool outputs than nested JSON wrappers.
        if not payload.get("ok", False):
            err = str(payload.get("error") or "error")
            reasons = payload.get("reasons", None)
            if isinstance(reasons, list) and reasons:
                return f"ERROR: {err}\nREASONS: {', '.join([str(r) for r in reasons])}"
            return f"ERROR: {err}"

        res = payload.get("result", None)
        if tool == "read_file" and isinstance(res, dict) and "content" in res:
            return str(res.get("content") or "")
        if tool == "list_dir" and isinstance(res, dict) and isinstance(res.get("entries"), list):
            return "\n".join([str(x) for x in res.get("entries") or []])
        if tool == "write_file":
            # Confirmation is enough; content would just bloat context.
            return "OK"
        if res is None:
            return "OK"
        try:
            return json.dumps(res, ensure_ascii=True)
        except Exception:
            return str(res)

    for _ in range(max_iters):
        appended_assistant = False
        out = ""
        dt = 0.0
        native_calls: list[ToolCall] = []
        if use_native_tools:
            try:
                assistant_msg, native_calls, dt = v1_chat_completion_with_tools(
                    base_url=base_url,
                    model=model,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                messages.append(assistant_msg)
                appended_assistant = True
                out = str(assistant_msg.get("content") or "").strip()
            except NativeToolsUnsupported as exc:
                # For tool-calling capability evals, treat this as a hard failure (no fallback).
                if native_tools_required:
                    final_text = f"native_tools_unsupported:{exc}"
                    break
                # Otherwise, fall back to plain chat completions (tag format might still work).
                use_native_tools = False
                # Rewrite the system prompt so the model knows our tag format.
                if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                    messages[0]["content"] = build_tool_calling_system_prompt(tools, extra=system_extra)
                out, dt = v1_chat_completion(
                    base_url=base_url,
                    model=model,
                    messages=[{"role": m["role"], "content": str(m.get("content", ""))} for m in messages if m.get("role") != "tool"],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                messages.append({"role": "assistant", "content": out})
                appended_assistant = True
        else:
            out, dt = v1_chat_completion(
                base_url=base_url,
                model=model,
                messages=[{"role": m["role"], "content": str(m.get("content", ""))} for m in messages],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            messages.append({"role": "assistant", "content": out})
            appended_assistant = True
        total_dt += dt
        final_text = out

        # Prefer native tool calls; else fall back to our tag format.
        pending_calls: list[ToolCall] = []
        if native_calls:
            pending_calls = native_calls
        else:
            if accept_tag_tool_calls:
                tc = parse_first_tool_call(out)
                if tc is not None:
                    pending_calls = [tc]

        if not pending_calls:
            break

        for tc in pending_calls:
            calls.append(tc)

            # Governance gate (optional).
            if governance is not None:
                step = PlanStep(
                    action=f"call_tool:{tc.tool}",
                    tool=tc.tool,
                    params=tc.args,
                    description=f"Tool call requested during: {user_query}",
                )
                plan = Plan(
                    intent_id="eval",
                    steps=[step],
                    expected_outcomes=[f"Execute tool {tc.tool}"],
                    risk_profile=RiskProfile(likelihood=0.2, severity=0.2),
                    rollback_options=[],
                    required_tools=[tc.tool],
                )
                decision = governance.evaluate(plan)
                if decision.decision.value != "ALLOW":
                    tc.status = "denied"
                    tc.ok = False
                    tc.error = "governance_denied"
                    tool_payload = {"ok": False, "error": "governance_denied", "reasons": [r.value for r in decision.reason_codes]}
                    if tc.call_id:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.call_id,
                                "content": _format_tool_content(tc.tool, tool_payload),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": f"TOOL_RESULT {tc.tool}:\n{json.dumps(tool_payload, ensure_ascii=True)}",
                            }
                        )
                    continue

            impl = tool_impls.get(tc.tool)
            if impl is None:
                res = ToolResult(ok=False, error=f"unknown_tool:{tc.tool}")
            else:
                try:
                    res = impl(tc.args)
                except Exception as e:
                    res = ToolResult(ok=False, error=str(e))

            tc.status = "executed"
            tc.ok = bool(res.ok)
            tc.error = str(res.error or "")

            # Keep tool results minimal and shaped like a typical tool response.
            # This improves tool-use success across smaller local models.
            tool_payload: dict[str, Any] = {"ok": bool(res.ok)}
            if res.ok:
                if res.result is not None:
                    tool_payload["result"] = res.result
            else:
                tool_payload["error"] = str(res.error or "")
                if res.result is not None:
                    tool_payload["result"] = res.result
            if tc.call_id:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "content": _format_tool_content(tc.tool, tool_payload),
                    }
                )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": f"TOOL_RESULT {tc.tool}:\n{json.dumps(tool_payload, ensure_ascii=True)}",
                    }
                )

    return AgentRun(final_text=final_text, tool_calls=calls, total_latency_s=total_dt)
