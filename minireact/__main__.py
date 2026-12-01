import argparse
import json
from pathlib import Path
import sys
import time

from .agent import Agent, Budget
from .client import ChatClient, ClientError
from .demo import DemoModel, QUESTIONS
from .report import save_result
from .tools import Tools


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mini-ReAct · Wikipedia + calculator · zero runtime dependencies")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--demo", choices=QUESTIONS, help="Scripted offline demo, without a model API")
    parser.add_argument("--local-model", help="Optional locally trained checkpoint; requires the train extra")
    parser.add_argument("--device", default="auto", help="Device for --local-model")
    parser.add_argument("--output", help="Output prefix for JSON, JSONL, and HTML")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=90)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.demo and args.local_model:
        parser.error("Choose --demo or --local-model")
    if not args.demo and not args.question:
        parser.error("Provide a question or use --demo research")

    def show(event):
        if args.quiet or event["kind"] not in {"action", "observation", "error"}:
            return
        print(json.dumps(event, ensure_ascii=False), flush=True)

    try:
        budget = Budget(max_steps=args.max_steps, max_tool_calls=args.max_tool_calls,
                        max_seconds=args.max_seconds)
        if args.local_model:
            from .rl.model import LocalPolicy, load_model
            policy, tokenizer = load_model(args.local_model, args.device)
            model = LocalPolicy(policy, tokenizer, temperature=0.)
        else:
            model = DemoModel(args.demo) if args.demo else ChatClient.from_env()
        question = QUESTIONS[args.demo] if args.demo else args.question
        agent = Agent(model, Tools(offline=bool(args.demo)), budget, on_event=show)
        result = agent.run(question)
        prefix = Path(args.output or (".runs/run-" + str(time.time_ns())))
        save_result(result, prefix)
    except (ClientError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"\n[{result.mode}] {result.stop_reason} | tools={result.tool_calls} | errors={result.tool_errors}")
    if result.answer:
        print(result.answer)
    print("Trace viewer:", prefix.with_suffix(".html").resolve())
    return 0 if result.stop_reason == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

