# Mini-ReAct · Agentic RL 实测

2026-12-01 · Qwen2.5-0.5B-Instruct · 494,032,768 参数 · RTX 4090。训练与 rollout 全部通过本仓库原有 Agent；Wiki 为标注的离线事实样例，计算器与预算实际执行。

## 数据与训练

60 train / 20 dev / 20 test；训练集产生 180 条决策级监督。完整 SFT 跑 120 步；RL 使用同一份 20 步短预算 SFT 起点。后者在 greedy 开发评测上已经饱和，但温度采样仍存在错误或多余工具调用。

| 训练 | 参数设置 | 采样轨迹 | 实际优化更新 | 同分跳过组 | 检查矩阵 L2 变化 |
|---|---|---:|---:|---:|---:|
| [sft](sft/manifest.json) | lr=5e-05, steps=120 | — | 120 | — | 0.288582 |
| [sft_warmup](sft_warmup/manifest.json) | lr=5e-05, steps=20 | — | 20 | — | 0.145628 |
| [grpo_process](grpo_process/manifest.json) | lr=5e-06, steps=12, G=4, epochs=2, beta=0.02, uniform | 48 | 10 | 7 | 0.013249 |
| [grpo_outcome](grpo_outcome/manifest.json) | lr=5e-06, steps=12, G=4, epochs=2, beta=0.02, uniform | 48 | 10 | 7 | 0.012973 |
| [grpo_stable](grpo_stable/manifest.json) | lr=5e-07, steps=12, G=4, epochs=1, beta=0.1, balanced | 48 | 2 | 10 | 0.000612 |

process 与 outcome 两臂使用相同的初始配置。stable 配置是在开发集发现退化后组合调整学习率、KL、更新复用次数和任务覆盖的稳定性检查；不能把其变化归因于单独一种因素。稳定配置对应当前 CLI 默认值，原始两臂的超参数完整保留。

## 独立任务评测

各模型使用同一切分、seed=42、greedy、repeat=1。Wiki 跨人物、算术参数跨范围。开发集用于选择配置，测试集在配置固定后执行。

| 检查点 | dev 严格成功 | test 严格成功 | test false finish |
|---|---:|---:|---:|
| base | 0/20 | [0/20](eval_base_test/evaluation.json) | 20% |
| sft | 20/20 | [20/20](eval_sft_test/evaluation.json) | 0% |
| warmup | 20/20 | [20/20](eval_warmup_test/evaluation.json) | 0% |
| process | 8/20 | [8/20](eval_process_test/evaluation.json) | 40% |
| outcome | 16/20 | [16/20](eval_outcome_test/evaluation.json) | 0% |
| stable | 20/20 | [20/20](eval_stable_test/evaluation.json) | 0% |

这是小规模封闭任务的单种子检查，**没有证明 GRPO 比 SFT 更好**。记录完整保留退化配置，不把训练 reward 或参数更新当成泛化提升。

## 这轮实际发现

1. SFT 已经解决简单任务后，GRPO 的奖励方差可能主要来自多余工具调用；例如 1.00 与 0.99 的微小分差经组归一化也会产生较大的相对优势。
2. 初始 `lr=5e-6 / epochs=2 / beta=.02` 配置发生 Wiki 与恢复能力退化。训练 loss、梯度、KL 与开发评测需要一起看。
3. 12 组均匀任务采样在此种子下没有抽中恢复任务。balanced 配置显式轮换三类任务，保证小预算下的覆盖。
4. 同分组不生成虚构训练信号；日志区分采样组数与真正 optimizer updates。下一步扩展任务难度和多种子研究前，先保留可用 SFT 策略作为基线。

## 可查看的执行轨迹

- [原命令行部署：计算 112](deployed_calculator.json) · [HTML 回放](deployed_calculator.html)
- [稳定策略 Wiki 测试](eval_stable_test/test_wiki_00_0.json) · [HTML 回放](eval_stable_test/test_wiki_00_0.html)
- [稳定策略错误恢复](eval_stable_test/test_recover_00_0.json) · [HTML 回放](eval_stable_test/test_recover_00_0.html)
- [原始退化案例](eval_process_dev/dev_wiki_00_0.json)
- [完整回归测试](tests_final.txt) · [证据文件 SHA256](export_manifest.json)

JSONL 保存每次实际生成的动作 token、旧策略与 reference log-prob、组内奖励、运行事件；checkpoint 权重保留在运行机器 `.runs/agentic-rl/*/final/`，不上传到 Git 仓库。HTML 文件下载后可离线打开。
