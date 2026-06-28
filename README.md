# 基于大语言模型的思维链推理

CoT 推理策略探索与评测框架 — 选题二。

## 特点

- **纯 API 调用**，不需要 GPU，不需要下载模型权重
- 实现并对比 6 种推理策略：Direct / Few-shot CoT / Self-Consistency / Multi-Agent Debate / Step-Aware Verifier / IRCoT
- 两个数据集：
  - **MATH (Hendrycks)** 竞赛数学（Level 5 最难档）— 跑 5 种策略消融
  - **HotpotQA** 多跳问答 — 跑 IRCoT vs Direct（检索增强需要多跳数据集）

## 项目结构

```
nlp_cot/
├── src/
│   ├── math/                    # MATH 竞赛数学实验
│   │   ├── direct.py            # Direct（无 CoT 基线）
│   │   ├── cot.py               # Few-shot CoT
│   │   ├── sc.py                # Self-Consistency
│   │   ├── ma.py                # Multi-Agent Debate
│   │   ├── verifier.py          # Step-Aware Verifier
│   │   └── compare.py           # 一次性跑所有策略，输出对比表
│   ├── hotpotqa/                # HotpotQA 多跳问答实验
│   │   ├── direct.py            # Direct 基线
│   │   └── ircot.py             # IRCoT
│   └── cot_reasoning/           # 核心库
│       ├── config.py            # 配置 dataclass
│       ├── llm/client.py        # OpenAI 兼容 API 客户端
│       ├── data/math_dataset.py # MATH 数据加载 + SymPy 等价匹配
│       ├── math_strategies.py   # MATH 策略函数 + 评估工具
│       └── hotpotqa_strategies.py
├── scripts/
│   └── download_hotpotqa.py     # 下载 HotpotQA 验证集
├── configs/default.yaml         # API 配置（模型、并发数等）
├── data/.hotpotqa_dev.json      # HotpotQA 验证集缓存（需下载，不进 git）
└── output/                      # 实验结果输出
```

## 快速开始

### 1. 安装依赖

```bash
pip install -e .
```

### 2. 设置 API Key

在项目根目录新建 `.env`：

```
DEEPSEEK_API_KEY=sk-...
```

或在 `configs/default.yaml` 里填写 `llm.api_key`。

### 3. 准备 HotpotQA 数据

MATH 数据集会在首次运行时通过 HuggingFace 自动下载。HotpotQA 需手动下载：

```bash
python scripts/download_hotpotqa.py
```

### 4. 运行实验

**单独跑某个策略（MATH）：**

```bash
python src/math/direct.py -n 50         # Direct 基线
python src/math/cot.py -n 50            # Few-shot CoT
python src/math/sc.py -n 50             # Self-Consistency
python src/math/ma.py -n 50             # Multi-Agent Debate
python src/math/verifier.py -n 50       # Step-Aware Verifier
```

**一次性跑所有策略对比：**

```bash
python src/math/compare.py -n 50
```

**HotpotQA 实验：**

```bash
python src/hotpotqa/direct.py -n 100    # Direct 基线
python src/hotpotqa/ircot.py -n 100     # IRCoT
```

**常用参数：**

| 参数 | 说明 | 默认 |
|------|------|------|
| `-n` / `--max-samples` | 题目数量 | 50 |
| `--min-level` | MATH 最低难度（1-5） | 5 |
| `--max-level` | MATH 最高难度（1-5） | 5 |
| `--paths` | SC / Verifier 采样路径数 | 5 |
| `--agents` | MA agent 数量 | 3 |
| `--rounds` | MA 辩论轮数 | 2 |

## 策略说明

| 策略 | 说明 | API 调用数/题 |
|------|------|-------------|
| Direct | 直接作答，无 CoT | 1 |
| Few-shot CoT | few-shot + "Let's think step by step" | 1 |
| Self-Consistency | 多路采样，按答案多数投票 | 5 |
| Multi-Agent Debate | 多 Agent 独立作答 → 辩论 → 投票 | 9 |
| Step-Aware Verifier | 多路采样 + 逐步骤评分 + step-level 加权投票 | 10 |
| IRCoT | 交叉检索与推理（HotpotQA） | 4 |

## 评测说明

- **MATH**：答案先做字符串归一化精确匹配，失败再用 **SymPy 数学等价**判断（`1/2`≡`0.5`、`x^2+1`≡`1+x^2`），避免格式差异误判。
- **HotpotQA**：同时报告 **EM** 和 **Token-F1**。
- 两个实验均**剔除 API 调用失败的题**（重试 3 次仍为空），避免网络问题污染准确率。

## 参考论文

- Chain-of-Thought: [Wei et al., 2022](https://arxiv.org/abs/2201.11903)
- Self-Consistency: [Wang et al., 2022](https://arxiv.org/abs/2203.11171)
- Step-Aware Verifier (DIVERSE): [Li et al., 2023](https://arxiv.org/abs/2206.02336)
- IRCoT: [Trivedi et al., 2023](https://arxiv.org/abs/2212.10509)
- Multi-Agent Debate: [Du et al., 2023](https://arxiv.org/abs/2305.14325)
