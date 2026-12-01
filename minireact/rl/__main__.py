"""python -m minireact.rl: smoke/data need no third-party libraries."""
import argparse
import hashlib
import json
from pathlib import Path

from minireact.report import save_result
from .data import write_data
from .reward import score
from .tasks import Expert, tasks, run_episode


def evaluate(args):
    import torch
    from .model import LocalPolicy, load_model
    model, tokenizer = load_model(args.model, args.device)
    policy = LocalPolicy(model, tokenizer, temperature=args.temperature,
                         max_new_tokens=args.max_new_tokens, max_context=args.max_context)
    out = Path(args.output)
    if (out/"evaluation.json").exists():
        raise ValueError("Evaluation output exists; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for task in tasks(args.split):
        for trial in range(args.repeat):
            # Stable paired streams, independent of prior task length/checkpoint.
            stream = int.from_bytes(hashlib.sha256(f"{task.id}:{trial}".encode()).digest()[:4], "big")
            torch.manual_seed(args.seed+stream)
            result = run_episode(policy, task)
            reward = score(task, result)
            record = {"task_id": task.id, "family": task.family, "trial": trial,
                      "reward": reward.to_dict(), "run": result.to_dict(),
                      "policy_tokens": sum(len(d["output_ids"]) for d in policy.decisions),
                      "truncated_actions": sum(d["truncated"] for d in policy.decisions)}
            records.append(record)
            save_result(result, out/f"{task.id}_{trial}")
            print(json.dumps({"task": task.id, "success": reward.success, "stop": result.stop_reason}), flush=True)
    summary = {"model": args.model, "config": vars(args), "trials": len(records),
               "strict_success_rate": sum(r["reward"]["success"] for r in records)/len(records),
               "false_finish_rate": sum(r["reward"]["false_finish"] for r in records)/len(records),
               "families": {}, "records": records}
    for family in sorted({r["family"] for r in records}):
        subset = [r for r in records if r["family"] == family]
        summary["families"][family] = {"trials": len(subset),
                "success_rate": sum(r["reward"]["success"] for r in subset)/len(subset)}
    (out/"evaluation.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "records"}, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mini-ReAct: optional SFT + multi-turn Agentic GRPO")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="Verify every expert task through the original Agent (stdlib only)")
    smoke.add_argument("--output", default=".runs/rl-smoke")
    data = sub.add_parser("data", help="Export train SFT rows and all task splits (stdlib only)")
    data.add_argument("--output", default=".runs/rl-data")
    for command in ["sft", "grpo", "evaluate"]:
        p = sub.add_parser(command)
        p.add_argument("--model", required=True, help="HF model id or local checkpoint directory")
        p.add_argument("--output", required=True)
        p.add_argument("--device", default="auto")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--max-context", type=int, default=4096)
        if command != "evaluate":
            p.add_argument("--steps", type=int, default=120 if command == "sft" else 12)
            p.add_argument("--lr", type=float, default=5e-5 if command == "sft" else 5e-7)
        if command == "sft":
            p.add_argument("--batch-size", type=int, default=4, help="Sequential gradient accumulation")
        else:
            p.add_argument("--max-new-tokens", type=int, default=160)
            p.add_argument("--temperature", type=float, default=1.0 if command == "grpo" else 0.)
        if command == "grpo":
            p.add_argument("--group-size", type=int, default=4)
            p.add_argument("--epochs", type=int, default=1, help="PPO-style reuse epochs per rollout group")
            p.add_argument("--clip", type=float, default=.2)
            p.add_argument("--beta", type=float, default=.1)
            p.add_argument("--reward", choices=["outcome", "process"], default="process")
            p.add_argument("--sampling", choices=["uniform", "balanced"], default="balanced")
        if command == "evaluate":
            p.add_argument("--split", choices=["train", "dev", "test"], default="dev")
            p.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "smoke":
        records = []
        for split in ["train", "dev", "test"]:
            for task in tasks(split):
                result = run_episode(Expert(task), task)
                reward = score(task, result)
                if not reward.success:
                    raise RuntimeError(f"Expert failure: {task.id}")
                records.append({"task_id": task.id, "reward": reward.to_dict()})
                if split == "test" and task.id.endswith("_00"):
                    save_result(result, Path(args.output)/task.id)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out/"smoke.json").write_text(json.dumps({"policy": "scripted_expert", "tasks": len(records),
                                              "records": records}, indent=2)+"\n")
        print(f"Expert/environment smoke: {len(records)}/{len(records)}; not a learned-policy score")
    elif args.command == "data":
        print(f"Wrote {write_data(args.output)} train-only decision samples to {args.output}")
    elif args.command == "evaluate":
        if args.repeat < 1 or args.temperature < 0:
            parser.error("repeat must be positive and temperature nonnegative")
        evaluate(args)
    else:
        from .train import sft, grpo
        (sft if args.command == "sft" else grpo)(args)


if __name__ == "__main__":
    main()
