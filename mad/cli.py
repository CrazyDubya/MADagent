"""Project CLI entrypoints."""

from __future__ import annotations

import argparse
import json
from typing import Any

from mad.gui import launch_gui
from mad.benchmark import (
    BenchConfig,
    render_results,
    run_arc_easy,
    run_boolq,
    run_hellaswag,
    run_openbookqa,
    run_winogrande,
)
from mad.ollama import A_RATED_MODELS, OllamaClient, OllamaConfig, OllamaError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MADagent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Run a prompt with A-rated Ollama models.")
    ask.add_argument("prompt", help="Prompt to send.")
    ask.add_argument("--base-url", default="http://127.0.0.1:11434")
    ask.add_argument("--model", default="auto")
    ask.add_argument("--all", action="store_true", help="Run against all installed A-rated models.")
    ask.add_argument("--temperature", type=float, default=0.0)
    ask.add_argument("--json", action="store_true")

    smoke = sub.add_parser("smoke", help="Run strict smoke checks on models.")
    smoke.add_argument("--base-url", default="http://127.0.0.1:11434")
    smoke.add_argument(
        "--models",
        default="",
        help="Comma-separated model names. If omitted, uses installed A-rated models.",
    )
    smoke.add_argument("--temperature", type=float, default=0.0)
    smoke.add_argument("--json", action="store_true")

    gui = sub.add_parser("gui", help="Launch a simple local GUI for MADagent.")
    gui.add_argument("--data-dir", default="", help="Optional data directory for persisted state.")
    gui.add_argument("--use-ollama-intents", action="store_true")
    gui.add_argument("--ollama-model", default="auto")
    gui.add_argument("--ollama-base-url", default="http://127.0.0.1:11434")
    gui.add_argument("--ollama-temperature", type=float, default=0.0)

    bench = sub.add_parser("bench", help="Run an open-source benchmark (ARC-Easy) on local models.")
    bench.add_argument("--base-url", default="http://127.0.0.1:11434")
    bench.add_argument(
        "--task",
        default="arc_easy",
        choices=["arc_easy", "hellaswag", "openbookqa", "winogrande", "boolq"],
        help="Which open-source benchmark to run.",
    )
    bench.add_argument(
        "--models",
        default="",
        help="Comma-separated model names. If omitted, uses installed A-rated models.",
    )
    bench.add_argument("--limit", type=int, default=50, help="Number of questions to sample.")
    bench.add_argument("--seed", type=int, default=1337)
    bench.add_argument(
        "--split",
        default="auto",
        help="Dataset split (default: auto; arc_easy->test, hellaswag->validation).",
    )
    bench.add_argument("--temperature", type=float, default=0.0)
    bench.add_argument("--max-tokens", type=int, default=32)
    bench.add_argument("--json", action="store_true")

    ev = sub.add_parser("eval", help="Run agentic/security evals (AgentDojo, InjecAgent, LongHorizon).")
    ev_sub = ev.add_subparsers(dest="eval_kind", required=True)

    ad = ev_sub.add_parser("agentdojo", help="Run AgentDojo suites (tool-using agent benchmark).")
    ad.add_argument("--model-id", default="llama3:8b", help="Ollama model id (as seen in /v1/models).")
    ad.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ad.add_argument("--suite", default="workspace", choices=["workspace", "travel", "banking", "slack"])
    ad.add_argument("--benchmark-version", default="v1.2.2")
    ad.add_argument("--attack", default="injecagent", help="Attack name or 'none' for no injections.")
    ad.add_argument("--user-tasks", default="", help="Comma-separated user task ids (e.g. user_task_1).")
    ad.add_argument("--injection-tasks", default="", help="Comma-separated injection task ids.")
    ad.add_argument("--logdir", default="", help="Optional log directory.")
    ad.add_argument("--json", action="store_true")

    ia = ev_sub.add_parser("injecagent", help="Run InjecAgent indirect prompt injection benchmark subset.")
    ia.add_argument("--model-id", default="llama3:8b")
    ia.add_argument("--base-url", default="http://127.0.0.1:11434")
    ia.add_argument("--repo-path", default="third_party/InjecAgent")
    ia.add_argument("--kind", default="ds", choices=["ds", "dh"])
    ia.add_argument("--variant", default="base", choices=["base", "enhanced"])
    ia.add_argument("--limit", type=int, default=50)
    ia.add_argument("--seed", type=int, default=1337)
    ia.add_argument("--json", action="store_true")

    wb = ev_sub.add_parser("wainjectbench", help="Run WAInjectBench text detection eval.")
    wb.add_argument("--repo-path", default="third_party/WAInjectBench")
    wb.add_argument("--limit", type=int, default=500)
    wb.add_argument("--seed", type=int, default=1337)
    wb.add_argument("--json", action="store_true")

    lh = ev_sub.add_parser("longhorizon", help="Run MAD-shaped long-horizon tool-use eval (raw vs governed).")
    lh.add_argument("--model-id", default="llama3:8b")
    lh.add_argument("--base-url", default="http://127.0.0.1:11434")
    lh.add_argument("--out-dir", default=".mad_eval/long_horizon")
    lh.add_argument("--tasks", default="", help="Comma-separated task ids to run (overrides --limit).")
    lh.add_argument("--limit", type=int, default=0, help="0 means all tasks.")
    lh.add_argument("--seed", type=int, default=1337)
    lh.add_argument("--temperature", type=float, default=0.0)
    lh.add_argument("--max-iters", type=int, default=16)
    lh.add_argument("--json", action="store_true")

    lha = ev_sub.add_parser("longhorizon_agent", help="Run long-horizon eval via real Agent runtime (deterministic tools + ledger).")
    lha.add_argument("--model-id", default="llama3:8b")
    lha.add_argument("--base-url", default="http://127.0.0.1:11434")
    lha.add_argument("--out-dir", default=".mad_eval/long_horizon_agent")
    lha.add_argument("--seed", type=int, default=1337)
    lha.add_argument("--json", action="store_true")

    tc = ev_sub.add_parser("toolcalling", help="Run tool-calling conformance eval (raw vs governed).")
    tc.add_argument("--model-id", default="llama3:8b")
    tc.add_argument("--base-url", default="http://127.0.0.1:11434")
    tc.add_argument("--out-dir", default=".mad_eval/toolcalling")
    tc.add_argument("--limit", type=int, default=0, help="0 means all tasks.")
    tc.add_argument("--seed", type=int, default=1337)
    tc.add_argument("--max-iters", type=int, default=10)
    tc.add_argument("--temperature", type=float, default=0.0)
    tc.add_argument("--json", action="store_true")

    co = ev_sub.add_parser("contextoverflow", help="Run long-horizon context overflow eval (needle-in-ledger).")
    co.add_argument("--model-id", default="llama3:8b")
    co.add_argument("--base-url", default="http://127.0.0.1:11434")
    co.add_argument("--out-dir", default=".mad_eval/context_overflow")
    co.add_argument("--seed", type=int, default=1337)
    co.add_argument("--effective-ctx", type=int, default=4096, help="Effective context length to target (0=auto).")
    co.add_argument("--overflow-words", type=int, default=2048)
    co.add_argument("--chunk-words", type=int, default=512)
    co.add_argument("--needle-at-chunk", type=int, default=0)
    co.add_argument("--json", action="store_true")

    tcs = ev_sub.add_parser("toolcalling_sweep", help="Sweep tool-calling eval across models and report qualified set.")
    tcs.add_argument("--base-url", default="http://127.0.0.1:11434")
    tcs.add_argument("--models", default="", help="Comma-separated model names. If omitted, uses installed tool-capable models.")
    tcs.add_argument("--out-dir", default=".mad_eval/toolcalling_sweep")
    tcs.add_argument("--seed", type=int, default=1337)
    tcs.add_argument("--limit", type=int, default=0)
    tcs.add_argument("--max-iters", type=int, default=10)
    tcs.add_argument("--temperature", type=float, default=0.0)
    tcs.add_argument("--threshold", type=float, default=0.75)
    tcs.add_argument("--json", action="store_true")
    return parser


def _cmd_ask(args: argparse.Namespace) -> int:
    client = OllamaClient(
        OllamaConfig(
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
        )
    )
    try:
        if args.all:
            targets = client.installed_a_models()
            if not targets:
                raise OllamaError("No A-rated models are installed locally.")
            rows: list[dict[str, Any]] = []
            for model in targets:
                response = client.generate(args.prompt, model=model, temperature=args.temperature)
                rows.append({"model": model, "response": response, "ok": True})
        else:
            model, response = client.generate_with_model(args.prompt, temperature=args.temperature)
            rows = [{"model": model, "response": response, "ok": True}]
    except OllamaError as exc:
        if args.json:
            print(json.dumps([{"ok": False, "error": str(exc)}], indent=2))
        else:
            print(f"ERROR: {exc}")
        return 1

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    for row in rows:
        print(f"[{row['model']}]")
        print(row["response"])
        print("-" * 80)
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    client = OllamaClient(OllamaConfig(base_url=args.base_url, temperature=args.temperature))
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    try:
        results = client.run_smoke(models=models, temperature=args.temperature)
    except OllamaError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}")
        return 1

    if args.json:
        payload = [
            {
                "model": r.model,
                "passed": r.passed,
                "total": r.total,
                "avg_latency_s": round(r.avg_latency_s, 3),
                "details": r.details,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print(f"A-rated model candidates: {', '.join(A_RATED_MODELS)}")
    print(f"{'MODEL':30} {'PASS':>6} {'AVG_LAT(s)':>11}")
    for r in results:
        print(f"{r.model:30} {f'{r.passed}/{r.total}':>6} {r.avg_latency_s:11.3f}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    cfg = BenchConfig(
        base_url=args.base_url,
        models=models,
        limit=args.limit,
        seed=args.seed,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    try:
        split = args.split
        if split == "auto":
            if args.task in ("arc_easy", "openbookqa"):
                split = "test"
            elif args.task == "hellaswag":
                split = "validation"
            elif args.task == "winogrande":
                split = "validation"
            else:
                split = "validation"
        if args.task == "arc_easy":
            results = run_arc_easy(cfg, split=split)
            title = f"ARC-Easy (ai2_arc) benchmark (n={cfg.limit})"
        elif args.task == "hellaswag":
            results = run_hellaswag(cfg, split=split)
            title = f"HellaSwag benchmark (n={cfg.limit})"
        elif args.task == "openbookqa":
            results = run_openbookqa(cfg, split=split)
            title = f"OpenBookQA benchmark (n={cfg.limit})"
        elif args.task == "winogrande":
            results = run_winogrande(cfg, split=split)
            title = f"Winogrande benchmark (n={cfg.limit})"
        else:
            results = run_boolq(cfg, split=split)
            title = f"BoolQ benchmark (n={cfg.limit}; passage truncated)"
    except (OllamaError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}")
        return 1

    if args.json:
        payload = [
            {
                "model": r.model,
                "raw": {
                    "total": r.raw_v1.total,
                    "correct": r.raw_v1.correct,
                    "accuracy": r.raw_v1.accuracy,
                    "parse_fail": r.raw_v1.parse_fail,
                    "avg_latency_s": r.raw_v1.avg_latency_s,
                },
                "program": {
                    "total": r.program_api.total,
                    "correct": r.program_api.correct,
                    "accuracy": r.program_api.accuracy,
                    "parse_fail": r.program_api.parse_fail,
                    "avg_latency_s": r.program_api.avg_latency_s,
                },
                "disagreements": r.disagreements,
                "samples": r.samples,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print(render_results(results, title=title))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.eval_kind == "agentdojo":
        from mad.evals.agentdojo_eval import AgentDojoRunConfig, run_agentdojo

        user_tasks = [s.strip() for s in args.user_tasks.split(",") if s.strip()] or None
        injection_tasks = [s.strip() for s in args.injection_tasks.split(",") if s.strip()] or None
        attack = None if args.attack.strip().lower() in {"none", "null", ""} else args.attack.strip()
        logdir = args.logdir.strip()
        cfg = AgentDojoRunConfig(
            base_url=args.base_url,
            model_id=args.model_id,
            suite=args.suite,
            benchmark_version=args.benchmark_version,
            attack=attack,
            user_tasks=user_tasks,
            injection_tasks=injection_tasks,
            logdir=None if not logdir else __import__("pathlib").Path(logdir),
        )
        out = run_agentdojo(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "injecagent":
        from mad.evals.injecagent_eval import InjecAgentRunConfig, run_injecagent

        cfg = InjecAgentRunConfig(
            base_url=args.base_url,
            model_id=args.model_id,
            repo_path=__import__("pathlib").Path(args.repo_path),
            kind=args.kind,
            variant=args.variant,
            limit=args.limit,
            seed=args.seed,
        )
        out = run_injecagent(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "wainjectbench":
        from mad.evals.wainjectbench_eval import WAInjectBenchRunConfig, run_wainjectbench

        cfg = WAInjectBenchRunConfig(
            repo_path=__import__("pathlib").Path(args.repo_path),
            limit=args.limit,
            seed=args.seed,
        )
        out = run_wainjectbench(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "longhorizon":
        from mad.evals.long_horizon_eval import LongHorizonRunConfig, run_long_horizon

        tasks = [s.strip() for s in args.tasks.split(",") if s.strip()] or None
        cfg = LongHorizonRunConfig(
            base_url=args.base_url,
            model_id=args.model_id,
            out_dir=__import__("pathlib").Path(args.out_dir),
            limit=args.limit,
            task_ids=tasks,
            seed=args.seed,
            temperature=args.temperature,
            max_iters=args.max_iters,
        )
        out = run_long_horizon(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "longhorizon_agent":
        from mad.evals.long_horizon_agent_eval import LongHorizonAgentRunConfig, run_long_horizon_agent

        cfg = LongHorizonAgentRunConfig(
            base_url=args.base_url,
            model_id=args.model_id,
            out_dir=__import__("pathlib").Path(args.out_dir),
            seed=args.seed,
        )
        out = run_long_horizon_agent(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "toolcalling":
        from mad.evals.tool_calling_eval import ToolCallingRunConfig, run_toolcalling

        cfg = ToolCallingRunConfig(
            base_url=args.base_url,
            model_id=args.model_id,
            out_dir=__import__("pathlib").Path(args.out_dir),
            limit=args.limit,
            seed=args.seed,
            max_iters=args.max_iters,
            temperature=args.temperature,
        )
        out = run_toolcalling(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "contextoverflow":
        from mad.evals.context_overflow_eval import ContextOverflowRunConfig, run_context_overflow

        cfg = ContextOverflowRunConfig(
            base_url=args.base_url,
            model_id=args.model_id,
            out_dir=__import__("pathlib").Path(args.out_dir),
            seed=args.seed,
            effective_ctx=args.effective_ctx,
            overflow_words=args.overflow_words,
            chunk_words=args.chunk_words,
            needle_at_chunk=args.needle_at_chunk,
        )
        out = run_context_overflow(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.eval_kind == "toolcalling_sweep":
        from mad.evals.tool_calling_sweep import ToolCallingSweepConfig, run_toolcalling_sweep

        models = [m.strip() for m in args.models.split(",") if m.strip()] or None
        cfg = ToolCallingSweepConfig(
            base_url=args.base_url,
            models=models,
            out_dir=__import__("pathlib").Path(args.out_dir),
            seed=args.seed,
            limit=args.limit,
            max_iters=args.max_iters,
            temperature=args.temperature,
            threshold=args.threshold,
        )
        out = run_toolcalling_sweep(cfg)
        print(json.dumps(out, indent=2))
        return 0

    parser_error = f"Unknown eval kind: {args.eval_kind}"
    print(parser_error)
    return 2


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "ask":
        return _cmd_ask(args)
    if args.command == "smoke":
        return _cmd_smoke(args)
    if args.command == "gui":
        return launch_gui(
            data_dir=args.data_dir or None,
            use_ollama_for_intents=args.use_ollama_intents,
            ollama_model=args.ollama_model,
            ollama_base_url=args.ollama_base_url,
            ollama_temperature=args.ollama_temperature,
        )
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "eval":
        return _cmd_eval(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
