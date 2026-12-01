# Mini-ReAct

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-087F8C)](LICENSE)

**一个能查 Wikipedia、调用计算器、根据工具反馈继续执行的极简 ReAct Agent。**

现已在同一个执行器上加入 **Agentic RL：SFT → 多轮工具采样 → 可验证奖励 → GRPO 更新 → 任务评测与轨迹回放**。核心推理仍然零依赖，训练使用可选 PyTorch / Transformers 依赖。见[训练指南](docs/agentic-rl.md)和[实测记录](experiments/agentic-rl-20261201/RESULTS.md)。

从工具调用到停止条件都显式实现，核心代码不依赖 Agent 框架。Python 标准库即可运行；接入支持 Function Calling 的 OpenAI-compatible 模型后，由模型决定调用哪个工具以及何时回答。

```text
Question → Model → Action → Tool → Observation
               ↑                       │
               └───────────────────────┘
                      ↓
             Final answer + sources
```

## 30 秒运行

```bash
git clone https://github.com/Joss0623/Mini-ReAct.git
cd Mini-ReAct
python3 -m minireact --demo research --output .runs/research
```

无需安装依赖或填写 Key。这会执行真实的工具调度与计算器，使用固定模型策略及 Wikipedia 样例，输出：

```text
wiki_search("Ada Lovelace birth year") → page title + source
wiki_read("Ada Lovelace")             → birth year: 1815
calculator("1815 + 100")              → 1915
Final answer                         → 1915 + Wikipedia URL
```

打开 `.runs/research.html` 可逐步播放 **Action / Observation / Final**。同目录还生成 JSON 和 JSONL，适合检查轨迹、定位失败和扩展评测。

![Mini-ReAct 轨迹回放](examples/trace-preview.png)

macOS 可直接运行：

```bash
open .runs/research.html
```

另有两个可复现案例：

```bash
# 工具报错 → 观察错误 → 修正参数 → 完成
python3 -m minireact --demo recovery --output .runs/recovery

# 重复相同动作 → 控制器终止；退出码为 1，属于预期行为
python3 -m minireact --demo loop --output .runs/loop
```

已生成的示例见 [research trace](examples/research.json)、[recovery trace](examples/recovery.json)，HTML 可下载到本地打开。每条记录包含运行模式；`scripted_demo` 是执行机制演示，真实模型的表现需在 `live` 模式评测。

## 接入真实模型

本地训练后的检查点可直接接回原命令行：

```bash
python -m minireact 'Use calculator to compute (37 + 19) * 2. Return only the number.' \
  --local-model .runs/grpo/final --output .runs/trained-agent
```

这一路径需要安装 `pip install -e '.[train]'`；原有 API 模式和离线 demo 仍无需第三方依赖。

配置一个支持 Chat Completions Function Calling 的模型：

```bash
export OPENAI_API_KEY='your-key'
export OPENAI_MODEL='your-tool-calling-model'
export OPENAI_BASE_URL='https://api.openai.com/v1'

python3 -m minireact \
  '查找 Ada Lovelace 的出生年份，再用计算器算出 100 年后是哪一年，附来源。' \
  --output .runs/live
```

也可将 `OPENAI_BASE_URL` 改为其他兼容服务的 `/v1` 基地址，模型名按服务商填写。本地模型服务支持 `http://127.0.0.1:PORT/v1`。变量名和示例见 [.env.example](.env.example)；程序直接读取环境变量，不自动加载 `.env`。

真实模式会访问模型服务和英文 Wikipedia；问题、工具观察及当前对话会发送到你配置的模型服务。Wikipedia 网络错误以结构化观察返回，模型可以调整检索词或据实结束。

## 三个工具

| 工具 | 输入 | 观察 |
| --- | --- | --- |
| `wiki_search` | 英文 query | 最多 3 个标题、摘要和来源 URL |
| `wiki_read` | 搜索得到的 title | 页面简介、标题和 URL |
| `calculator` | 数值表达式 | 计算结果或明确的参数错误 |

计算器使用受限 AST 解释器，支持 `+ - * / // % **` 和括号，限制表达式长度、深度、指数和结果范围。没有 `eval`、Shell 或任意 Python 执行工具。

## 执行机制

实现采用 [ReAct](https://arxiv.org/abs/2210.03629) 的动作—观察迭代方式，以结构化 Function Calling 表达 Action。模型收到实际工具输出后决定下一步，工具错误也进入同一条反馈路径。

- **协议保持**：assistant 的 `tool_calls` 先进入历史，再追加匹配 `tool_call_id` 的工具观察。
- **错误恢复**：参数缺失、无效 JSON、未知工具和计算错误作为观察交还模型。
- **执行预算**：同时限制模型轮数、工具次数、累计工具错误和运行时间；同一动作累计重复多次会停止。
- **可追溯性**：保留简短动作、工具输出、终止原因和最终回答；不要求或保存模型私有推理链。
- **输入边界**：网页内容作为参考数据处理，系统提示要求忽略其中的指令；工具仅开放 Wikipedia 与受限算术。

```bash
python3 -m minireact '计算 (37 * 12 - 18) / 6' \
  --max-steps 6 --max-tool-calls 6 --max-seconds 60
```

`completed` 返回退出码 0；预算终止或模型错误返回 1；配置错误返回 2。达到限制时保留轨迹，方便区分工具问题、模型决策问题与执行预算问题。

## 代码入口

| 文件 | 内容 |
| --- | --- |
| [agent.py](minireact/agent.py) | 显式执行循环、消息历史与预算 |
| [client.py](minireact/client.py) | OpenAI-compatible HTTP 客户端 |
| [tools.py](minireact/tools.py) | 工具 schema、校验、Wikipedia、计算器 |
| [demo.py](minireact/demo.py) | 可复现的固定策略与失败案例 |
| [report.py](minireact/report.py) | 独立 HTML 轨迹播放器与结构化导出 |
| [test_agent.py](tests/test_agent.py) | 工具边界、协议、错误恢复与停止机制 |

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试包括本地 HTTP 服务上的完整模型接口—工具循环，不需要外部 API Key。另附 [GitHub Actions 模板](ci/github-actions.yml)，配置 Python 3.10 / 3.12 / 3.13；当前未启用自动 CI，需有 workflow 写权限的凭据将模板放至 `.github/workflows/tests.yml`。离线案例用于验证执行机制，不作为真实模型任务成功率。

## 可以展开讨论的设计问题

1. 工具调用失败后，什么信息应该作为 Observation 返回给模型？
2. 如何区分模型已完成任务、工具报错、重复动作和预算耗尽？
3. 只有答案正确是否足够，还应如何检查来源和工具使用过程？
4. GRPO 的组内同分、小幅成本差异和策略退化分别如何从训练日志与独立评测中识别？

## 参考

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [MediaWiki REST API](https://www.mediawiki.org/wiki/API:REST_API/Reference)
- [TextExtracts API](https://www.mediawiki.org/wiki/Extension:TextExtracts#API)

[个人主页](https://joss0623.github.io/) · [GitHub](https://github.com/Joss0623)

