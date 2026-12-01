"""Small, explicit SFT + multi-turn GRPO; no trainer framework or reward model."""
import copy
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from .data import expert_data
from .model import LocalPolicy, action_logps, clipped_objective, load_model
from .protocol import causal_example
from .reward import score
from .tasks import tasks, run_episode


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2)+"\n")


def setup(args):
    if args.steps < 1 or args.lr <= 0:
        raise ValueError("Positive steps and learning rate are required")
    seed_everything(args.seed)
    out = Path(args.output)
    if (out/"manifest.json").exists():
        raise ValueError("Output already contains a run; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(args.model, args.device, training=True)
    probe = next(p for n, p in model.named_parameters() if "q_proj.weight" in n)
    before = probe.detach().float().cpu().clone()
    return out, model, tokenizer, probe, before


def save(args, out, model, tokenizer, probe, before, summary):
    final = out/"final"
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    manifest = {"stage": args.command, "source_model": args.model,
                "seed": args.seed, "requested_steps": args.steps,
                "parameters": sum(p.numel() for p in model.parameters()),
                "probe": "first attention q_proj.weight", "probe_delta_l2": float((probe.detach().float().cpu()-before).norm()),
                "versions": {p: importlib.metadata.version(p) for p in ["torch", "transformers"]},
                "precision": "FP32 master weights / optimizer; BF16 autocast on supported CUDA",
                "config": vars(args), **summary}
    write_json(out/"manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def sft(args):
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    out, model, tokenizer, probe, before = setup(args)
    rows = expert_data()
    examples = [causal_example(tokenizer, r["messages"], r["completion"]) for r in rows]
    if max(len(e["input_ids"]) for e in examples) > args.max_context:
        raise ValueError("SFT context budget exceeded")
    write_json(out/"data_manifest.json", {"rows": len(rows), "task_ids": sorted({r["task_id"] for r in rows}),
               "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
               "split": "train", "producer": "scripted_expert_using_original_Agent"})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rng, order, cursor = random.Random(args.seed), [], 0
    started = time.monotonic()
    with (out/"metrics.jsonl").open("w") as handle:
        for step in range(args.steps):
            batch = []
            for _ in range(args.batch_size):
                if cursor >= len(order):
                    order = list(range(len(examples)))
                    rng.shuffle(order)
                    cursor = 0
                batch.append(examples[order[cursor]])
                cursor += 1
            total_tokens = sum(len(e["input_ids"])-e["prompt_length"] for e in batch)
            optimizer.zero_grad(set_to_none=True)
            model.train()
            loss_value = 0
            for example in batch:
                boundary = example["prompt_length"]
                decision = {"prompt_ids": example["input_ids"][:boundary], "output_ids": example["labels"][boundary:]}
                loss = -action_logps(model, decision).sum()/total_tokens
                loss.backward()
                loss_value += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            # Cosine schedule; no hidden epoch-based early exit.
            rate = args.lr*.5*(1+math.cos(math.pi*step/args.steps))
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.step()
            record = {"step": step+1, "loss": loss_value, "grad_norm": float(norm), "lr": rate}
            handle.write(json.dumps(record)+"\n")
            handle.flush()
            if step % 10 == 0:
                print(json.dumps(record), flush=True)
    save(args, out, model, tokenizer, probe, before,
         {"optimizer_updates": args.steps, "wall_seconds": time.monotonic()-started})


def grpo(args):
    if args.group_size < 2 or args.epochs < 1 or args.temperature <= 0 or args.beta < 0 or not 0 < args.clip < 1:
        raise ValueError("GRPO needs G>=2, epochs>=1, temperature>0, beta>=0")
    out, model, tokenizer, probe, before = setup(args)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    policy = LocalPolicy(model, tokenizer, temperature=args.temperature,
                         max_new_tokens=args.max_new_tokens, max_context=args.max_context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pool, rng = tasks("train"), random.Random(args.seed)
    families = sorted({t.family for t in pool})
    updates, skipped, started = 0, 0, time.monotonic()
    with (out/"metrics.jsonl").open("w") as metrics, (out/"rollouts.jsonl").open("w") as traces:
        for step in range(args.steps):
            if args.sampling == "balanced":
                family = families[step % len(families)]
                task = rng.choice([t for t in pool if t.family == family])
            else:
                task = rng.choice(pool)
            group = []
            for sample in range(args.group_size):
                result = run_episode(policy, task)
                reward = score(task, result, args.reward)
                decisions = policy.decisions
                with torch.no_grad():
                    for decision in decisions:
                        decision["ref_logps"] = action_logps(reference, decision, args.temperature).cpu().tolist()
                group.append((reward, decisions))
                traces.write(json.dumps({"step": step+1, "sample": sample, "task_id": task.id,
                    "reward": reward.to_dict(), "run": result.to_dict(), "decisions": decisions})+"\n")
            traces.flush()
            rewards = [r.total for r, _ in group]
            mean, std = statistics.mean(rewards), statistics.pstdev(rewards)
            advantages = [(r-mean)/(std+1e-8) for r in rewards]
            grads, kls, clips = [], [], []
            # A tied group has no relative policy signal. Do not manufacture one.
            if std <= 1e-8:
                skipped += 1
            else:
                for epoch in range(args.epochs):
                    optimizer.zero_grad(set_to_none=True)
                    model.train()
                    kl_sum, clip_sum, token_count = 0., 0., 0
                    for advantage, (_, decisions) in zip(advantages, group):
                        length = sum(len(d["output_ids"]) for d in decisions)
                        for decision in decisions:
                            new = action_logps(model, decision, args.temperature)
                            old = new.new_tensor(decision["old_logps"])
                            ref = new.new_tensor(decision["ref_logps"])
                            loss, kl, clipped = clipped_objective(new, old, ref, advantage,
                                                                  clip=args.clip, beta=args.beta)
                            (loss.sum()/(length*args.group_size)).backward()
                            kl_sum += kl.detach().sum().item()
                            clip_sum += clipped.detach().sum().item()
                            token_count += new.numel()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    updates += 1
                    grads.append(float(norm))
                    kls.append(kl_sum/max(1,token_count))
                    clips.append(clip_sum/max(1,token_count))
            record = {"step": step+1, "task_id": task.id, "rewards": rewards,
                      "advantages": advantages, "reward_mean": mean, "reward_std_population": std,
                      "successes": sum(r.success for r, _ in group), "group_size": args.group_size,
                      "zero_variance": std <= 1e-8, "optimizer_updates": updates,
                      "gradient_norms": grads, "mean_kl_per_epoch": kls, "clip_fraction_per_epoch": clips,
                      "policy_tokens": sum(len(d["output_ids"]) for _, ds in group for d in ds),
                      "context_tokens": sum(len(d["prompt_ids"]) for _, ds in group for d in ds),
                      "truncated_actions": sum(d["truncated"] for _, ds in group for d in ds)}
            metrics.write(json.dumps(record)+"\n")
            metrics.flush()
            print(json.dumps(record), flush=True)
    save(args, out, model, tokenizer, probe, before, {"optimizer_updates": updates,
         "skipped_zero_variance_groups": skipped, "sampled_trajectories": args.steps*args.group_size,
         "wall_seconds": time.monotonic()-started, "loss": "GRPO clipped token IS; trajectory-length normalization; k3 reference KL",
         "observation_loss": "excluded: each forward selects only the newly generated action tokens"})
