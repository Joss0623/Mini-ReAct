"""Export small reproducible evidence, redact host paths, retain source hashes."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=".runs/agentic-rl")
    p.add_argument("--output", default="experiments/agentic-rl-20261201")
    args = p.parse_args()
    source, out = Path(args.source), Path(args.output)
    base = json.loads((source/"sft/manifest.json").read_text())["source_model"]
    model_id = "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775"

    def scrub(text):
        return text.replace(base, model_id).replace(str(Path.cwd()), ".").replace(str(Path.home()), "~")

    evidence = []

    def copy_file(path):
        if not path.exists():
            return
        destination = out/path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        raw = path.read_bytes()
        text = scrub(raw.decode())
        destination.write_text(text)
        evidence.append({"file": destination.relative_to(out).as_posix(),
                         "source_sha256": hashlib.sha256(raw).hexdigest(),
                         "export_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                         "transformation": "runtime path redaction only"})

    for name in ["sft", "sft_warmup", "grpo_process", "grpo_outcome", "grpo_stable"]:
        for filename in ["manifest.json", "metrics.jsonl", "data_manifest.json", "rollouts.jsonl"]:
            copy_file(source/name/filename)
    for folder in sorted(source.glob("eval_*")):
        if not folder.is_dir():
            continue
        copy_file(folder/"evaluation.json")
        if folder.name == "eval_stable_test":
            for stem in ["test_wiki_00_0", "test_recover_00_0"]:
                for suffix in [".json", ".html"]:
                    copy_file(folder/(stem+suffix))
        if folder.name == "eval_process_dev":
            copy_file(folder/"dev_wiki_00_0.json")
    for filename in ["tests_final.txt", "deployed_calculator.json", "deployed_calculator.html"]:
        copy_file(source/filename)
    out.mkdir(parents=True, exist_ok=True)
    (out/"export_manifest.json").write_text(json.dumps(evidence, indent=2)+"\n")

    lines = ["# Mini-ReAct · Agentic RL 实测", "",
             "2026-12-01 · Qwen2.5-0.5B-Instruct · 494,032,768 参数 · RTX 4090。训练与 rollout 全部通过本仓库原有 Agent；Wiki 为标注的离线事实样例，计算器与预算实际执行。", "",
             "## 数据与训练", "",
             "60 train / 20 dev / 20 test；训练集产生 180 条决策级监督。完整 SFT 跑 120 步；RL 使用同一份 20 步短预算 SFT 起点。后者在 greedy 开发评测上已经饱和，但温度采样仍存在错误或多余工具调用。", "",
             "| 训练 | 参数设置 | 采样轨迹 | 实际优化更新 | 同分跳过组 | 检查矩阵 L2 变化 |",
             "|---|---|---:|---:|---:|---:|"]
    for name in ["sft", "sft_warmup", "grpo_process", "grpo_outcome", "grpo_stable"]:
        path = out/name/"manifest.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        c = m["config"]
        settings = f"lr={c['lr']}, steps={m['requested_steps']}"
        if name.startswith("grpo"):
            settings += f", G={c['group_size']}, epochs={c['epochs']}, beta={c['beta']}, {c.get('sampling','uniform')}"
        lines.append(f"| [{name}]({name}/manifest.json) | {settings} | {m.get('sampled_trajectories','—')} | {m['optimizer_updates']} | {m.get('skipped_zero_variance_groups','—')} | {m['probe_delta_l2']:.6f} |")
    lines += ["", "process 与 outcome 两臂使用相同的初始配置。stable 配置是在开发集发现退化后组合调整学习率、KL、更新复用次数和任务覆盖的稳定性检查；不能把其变化归因于单独一种因素。稳定配置对应当前 CLI 默认值，原始两臂的超参数完整保留。", "",
              "## 独立任务评测", "",
              "各模型使用同一切分、seed=42、greedy、repeat=1。Wiki 跨人物、算术参数跨范围。开发集用于选择配置，测试集在配置固定后执行。", "",
              "| 检查点 | dev 严格成功 | test 严格成功 | test false finish |",
              "|---|---:|---:|---:|"]
    for stage in ["base", "sft", "warmup", "process", "outcome", "stable"]:
        ds = []
        for split in ["dev", "test"]:
            path = out/f"eval_{stage}_{split}/evaluation.json"
            ds.append(json.loads(path.read_text()) if path.exists() else None)
        if not all(ds):
            continue
        values = [f"{round(d['trials']*d['strict_success_rate'])}/{d['trials']}" for d in ds]
        lines.append(f"| {stage} | {values[0]} | [{values[1]}](eval_{stage}_test/evaluation.json) | {ds[1]['false_finish_rate']:.0%} |")
    lines += ["", "这是小规模封闭任务的单种子检查，**没有证明 GRPO 比 SFT 更好**。记录完整保留退化配置，不把训练 reward 或参数更新当成泛化提升。", "",
              "## 这轮实际发现", "",
              "1. SFT 已经解决简单任务后，GRPO 的奖励方差可能主要来自多余工具调用；例如 1.00 与 0.99 的微小分差经组归一化也会产生较大的相对优势。",
              "2. 初始 `lr=5e-6 / epochs=2 / beta=.02` 配置发生 Wiki 与恢复能力退化。训练 loss、梯度、KL 与开发评测需要一起看。",
              "3. 12 组均匀任务采样在此种子下没有抽中恢复任务。balanced 配置显式轮换三类任务，保证小预算下的覆盖。",
              "4. 同分组不生成虚构训练信号；日志区分采样组数与真正 optimizer updates。下一步扩展任务难度和多种子研究前，先保留可用 SFT 策略作为基线。", "",
              "## 可查看的执行轨迹", "",
              "- [原命令行部署：计算 112](deployed_calculator.json) · [HTML 回放](deployed_calculator.html)",
              "- [稳定策略 Wiki 测试](eval_stable_test/test_wiki_00_0.json) · [HTML 回放](eval_stable_test/test_wiki_00_0.html)",
              "- [稳定策略错误恢复](eval_stable_test/test_recover_00_0.json) · [HTML 回放](eval_stable_test/test_recover_00_0.html)",
              "- [原始退化案例](eval_process_dev/dev_wiki_00_0.json)",
              "- [完整回归测试](tests_final.txt) · [证据文件 SHA256](export_manifest.json)", "",
              "JSONL 保存每次实际生成的动作 token、旧策略与 reference log-prob、组内奖励、运行事件；checkpoint 权重保留在运行机器 `.runs/agentic-rl/*/final/`，不上传到 Git 仓库。HTML 文件下载后可离线打开。", ""]
    (out/"RESULTS.md").write_text("\n".join(lines))
    print(f"Exported {len(evidence)} evidence files to {out}")


if __name__ == "__main__":
    main()
