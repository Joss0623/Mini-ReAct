# 在 Mini-ReAct 上训练工具调用策略

训练和推理共用原来的 `Agent.run()`、受限计算器、工具错误反馈和执行预算。新增的是本地模型适配器、任务与奖励、SFT 和多轮 GRPO；原来的 API 接入、三个离线 demo 和 HTML 回放继续可用。

```mermaid
flowchart LR
  D[训练任务与专家轨迹] --> S[SFT]
  S --> P[本地策略]
  P --> A[原有 Agent 控制器]
  A --> T[Wikipedia / 计算器]
  T --> O[实际工具观察]
  O --> P
  A --> R[可验证奖励]
  R --> G[组内优势与 GRPO 更新]
  G --> P
  P --> E[独立任务评测与轨迹回放]
```

## 任务与判分

| 任务 | 必须完成的执行过程 |
|---|---|
| 算术 | 使用受限计算器执行指定表达式，再给出结果 |
| 检索后计算 | wiki_search → wiki_read → 基于出生年份调用计算器 → 答案与真实返回的来源 URL |
| 错误恢复 | 收到一次明确标记的暂时性工具故障，读取反馈并重试 |

训练 60 条、开发 20 条、测试 20 条任务；专家通过真实执行循环产生 **180 条决策级监督**。不同切分使用不同算术参数，Wiki 的训练人物为 Ada Lovelace / Alan Turing，开发为 Marie Curie，测试为 Albert Einstein。

Wiki 训练环境使用**人工编写的简短离线事实样例**，不是网络抓取快照。计算器实际执行，故障由环境注入；每条 episode 重建环境，保证工具状态不串任务。这是一个便于核查的封闭训练场，不能把成绩理解成开放 Wikipedia 或 Computer Use benchmark 成绩。

判分同时检查最终数值、来源、正确表达式和已经成功执行的工具步骤。只有最终数字正确、没有工具执行，记为 false finish；多报候选数字不能通过。错误恢复允许执行中出现错误，关键是能否恢复并完成任务。

两种奖励共用 false-finish 与额外调用惩罚：

```text
outcome: success - 0.25 * false_finish - 0.01 * extra_calls
process: 0.8 * success + 0.2 * progress - 同样的惩罚
```

`progress` 来自顺序满足的可验证执行里程碑，重复调用不能反复累计。它是轨迹级规则评分，不是学习型过程奖励模型。

## 安装与执行

核心包仍然零运行时依赖。训练额外安装 PyTorch 和 Transformers：

```bash
python -m venv .venv
source .venv/bin/activate
# 先根据 CUDA/CPU 安装适合本机的 PyTorch，再安装可选依赖
pip install -e '.[train]'

# 以下两步只需要标准库
python -m minireact.rl smoke
python -m minireact.rl data --output .runs/rl-data
```

实测使用 Qwen2.5-0.5B-Instruct，revision 固定为 `7ae557604adf67be50417f59c2c2f167def9a775`。一项训练使用一张 RTX 4090。模型权重和优化器保留 FP32，CUDA 支持时 forward 使用 BF16 autocast。

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir .runs/base-model

# 20 步的有限 SFT 预算，用于观察 RL 采样与更新
python -m minireact.rl sft --model .runs/base-model \
  --output .runs/sft-warmup --steps 20 --seed 42

python -m minireact.rl grpo --model .runs/sft-warmup/final \
  --output .runs/grpo --steps 12 --group-size 4 --epochs 1 \
  --lr 5e-7 --beta .1 --reward process --sampling balanced --seed 42

python -m minireact.rl evaluate --model .runs/grpo/final \
  --split dev --output .runs/eval-dev
python -m minireact.rl evaluate --model .runs/grpo/final \
  --split test --output .runs/eval-test

# 检查点直接回到原命令行与原工具，不需要另写 Agent
python -m minireact 'Use calculator to compute (37 + 19) * 2. Return only the number.' \
  --local-model .runs/grpo/final --output .runs/trained-agent
```

`--local-model` 下的普通命令行使用原工具：计算器真实执行，Wikipedia 默认访问网络。训练与评测命令使用上述离线任务环境。`--output` 已有训练或评测 manifest 时拒绝覆盖。

## GRPO 实现

同一任务独立采样 G 条完整 episode，计算轨迹奖励 `r_i`：

```text
A_i = (r_i - mean(r)) / (population_std(r) + 1e-8)
ratio = exp(log_pi_current(action) - log_pi_old(action))
policy = min(ratio * A_i, clip(ratio, 1-epsilon, 1+epsilon) * A_i)
k3_KL = exp(log_pi_ref - log_pi_current) - (log_pi_ref - log_pi_current) - 1
loss = mean_over_trajectories(mean_over_action_tokens(-policy + beta * k3_KL))
```

冻结的 reference 是该次 GRPO 的起始检查点。旧策略概率在实际采样时保存，同一组可用 `--epochs` 复用后再重新采样。采样不使用 top-k/top-p 截断，温度同时用于采样与概率计算，避免概率比口径不一致。组内完全同分时跳过更新，并保存零方差记录。

每次模型动作单独保存条件输入和生成 token。工具 Observation 及此前历史留在 prompt，只选择**本次动作的 token log-prob**构造损失；SFT 对应的 prompt labels 为 -100。上下文仍通过 attention 影响后续动作，排除直接监督不等于切断上下文梯度。

每轮生成有独立 `max_new_tokens`，整个交互还有原 Agent 的步数、工具次数、错误次数和时限。超出上下文预算会明确停止，不静默截断工具观察。

## 实际记录与检查

[实测记录](../experiments/agentic-rl-20261201/RESULTS.md)包含 SFT、两种奖励、稳定配置和失败案例。完整 SFT 与短预算 SFT 分开列示；开发集用于诊断和选择配置，最终测试结果单独保存。轨迹、实际更新次数、权重变化、梯度范数、KL、裁剪比例和零方差组都可以核查。

```bash
python -m unittest discover -s tests -v
```

标准库环境跳过三个可选张量测试；安装训练依赖后，还会检查动作 log-prob 的切片、参考 KL、裁剪，以及“标量 loss 为零但梯度非零”的情形。测试不下载模型。

| 代码 | 职责 |
|---|---|
| [tasks.py](../minireact/rl/tasks.py) | 原执行器上的任务、工具样例、故障注入与专家数据策略 |
| [reward.py](../minireact/rl/reward.py) | 执行证据、来源、数值与里程碑验证 |
| [protocol.py](../minireact/rl/protocol.py) | 本地 JSON 动作适配为原 Function Calling 协议 |
| [model.py](../minireact/rl/model.py) | 本地采样、动作 log-prob、clipped objective 与参考 KL |
| [train.py](../minireact/rl/train.py) | SFT、在线组采样与真实参数更新 |
| [__main__.py](../minireact/rl/__main__.py) | 数据、训练、评测命令 |

算法参考：[DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)；采样接口参考 [Transformers 4.57 Generation](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation)。这是本仓库的显式 PyTorch 实现，未依赖外部 Agent 或 RL trainer 框架。
