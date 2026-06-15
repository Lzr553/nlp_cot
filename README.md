# 基于大语言模型的思维链推理

CoT 推理策略探索与评测框架 — 选题二。

## 特点

- **纯 API 调用**，不需要 GPU，不需要下载模型权重
- 支持 4 种推理策略: CoT / Self-Consistency / RAG-CoT / Multi-Agent Debate
- 数据集: AQuA-RAT (~254 条代数应用题)，自动从 HuggingFace 下载

## 项目结构

```
cot_reasoning_project/
├── main.py                          # 主入口
├── pyproject.toml                   # 依赖 (openai, pyyaml, tqdm, datasets)
├── configs/default.yaml             # 配置 (API key, 策略参数)
└── src/cot_reasoning/
    ├── config.py                    # 配置 dataclass
    ├── data/aqua.py                 # AQuA 加载 + prompt 格式化 + 答案提取
    ├── llm/client.py                # OpenAI 兼容 API 客户端
    ├── strategies/
    │   ├── base.py                  # 策略基类
    │   ├── cot.py                   # 基础 Chain-of-Thought
    │   ├── self_consistency.py      # Self-Consistency (多路径投票)
    │   ├── rag_cot.py               # 检索增强 CoT
    │   └── multi_agent.py           # Multi-Agent Debate
    └── evaluation/metrics.py        # 准确率计算
```

## 快速开始

### 1. 安装

```bash
cd cot_reasoning_project
uv sync
```

### 2. 设置 API key

```powershell
# DeepSeek (推荐，便宜)
$env:DEEPSEEK_API_KEY = "sk-..."

# 或 OpenAI
$env:OPENAI_API_KEY = "sk-..."
```

也可以在 `configs/default.yaml` 中直接写 `llm.api_key`。

### 3. 运行

```bash
# 默认 50 条样本 + Few-shot CoT
python main.py

# Self-Consistency (5 条路径投票)
python main.py -s self_consistency

# Multi-Agent Debate
python main.py -s multi_agent

# 跑全量 254 条
python main.py -n 254
```

### 4. 切换 API 提供商

编辑 `configs/default.yaml`:

```yaml
llm:
  provider: openai                    # deepseek | openai | qwen
  api_base: "https://api.openai.com/v1"
  model: "gpt-4o-mini"
```

## 策略说明

| 策略 | 说明 | API 调用数/题 |
|------|------|-------------|
| `cot` | Zero/few-shot CoT + "Let's think step by step" | 1 |
| `self_consistency` | 生成多条路径，多数投票 | 5 |
| `rag_cot` | 检索相似题目作为 few-shot 示例 | 1 |
| `multi_agent` | 多个 Agent 辩论后投票 | 2-6 |

## 参考论文

- Chain-of-Thought: [Wei et al., 2022](https://arxiv.org/abs/2201.11903)
- Self-Consistency: [Wang et al., 2022](https://arxiv.org/abs/2203.11171)
- IRCoT: [Trivedi et al., 2022](https://arxiv.org/abs/2212.10509)
- Multi-Agent Debate: [Du et al., 2023](https://arxiv.org/abs/2305.14325)
