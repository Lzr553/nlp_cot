"""MATH 策略共享模块：prompt 模板、策略函数、评估工具。

被 math/direct.py / math/cot.py / ... / math/compare.py 导入，不直接运行。
"""

from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from cot_reasoning.data.math_dataset import (
    MATHSample, extract_answer, answers_match, normalize_answer,
)
from cot_reasoning.llm.client import LLMClient

# ─────────────────────────── Few-shot 示例 ───────────────────────────

FEW_SHOT_EXAMPLES = [
    {
        "problem": "What is $\\frac{1}{2} + \\frac{1}{3}$?",
        "solution": "We need a common denominator. "
                    "$\\frac{1}{2} + \\frac{1}{3} = \\frac{3}{6} + \\frac{2}{6} = \\frac{5}{6}$.",
        "answer": "\\frac{5}{6}",
    },
    {
        "problem": "Simplify $\\sqrt{12}$.",
        "solution": "$\\sqrt{12} = \\sqrt{4 \\cdot 3} = 2\\sqrt{3}$.",
        "answer": "2\\sqrt{3}",
    },
    {
        "problem": "If $f(x) = x^2 - 3$, what is $f(4)$?",
        "solution": "Substituting $x = 4$: $f(4) = 4^2 - 3 = 16 - 3 = 13$.",
        "answer": "13",
    },
]


def _build_few_shot_prefix() -> str:
    parts = []
    for ex in FEW_SHOT_EXAMPLES:
        parts.append(
            f"Problem: {ex['problem']}\n\n"
            f"Let's think step by step.\n\n"
            f"{ex['solution']}\n\n"
            f"The answer is $\\boxed{{{ex['answer']}}}$."
        )
    return "\n\n---\n\n".join(parts)


FEW_SHOT_PREFIX = _build_few_shot_prefix()
_COT_SUFFIX = "Let's think step by step. Put your final answer inside \\boxed{}."


# ─────────────────────────── 公共工具 ───────────────────────────

def chat(client: LLMClient, prompt: str, retries: int = 3) -> str:
    """带重试的 API 调用；连续失败返回空串。"""
    for _ in range(retries):
        resp = client.chat(prompt)
        if resp.strip():
            return resp
    return ""


# ─────────────────────────── 策略函数 ───────────────────────────
# 返回 None  → API 真实失败（剔除出分母）
# 返回 ""    → 有回复但无 \boxed{} 答案（计入分母算错）
# 返回 答案串 → 正常

def reason_direct(sample: MATHSample, client: LLMClient) -> str | None:
    """Direct：禁止推理过程，只输出最终答案。"""
    prompt = (
        f"Problem: {sample.problem}\n\n"
        f"Give ONLY the final answer inside \\boxed{{}}. "
        f"Do NOT show any reasoning, steps, or explanation."
    )
    resp = chat(client, prompt)
    if not resp:
        return None
    return extract_answer(resp) or ""


def reason_cot(sample: MATHSample, client: LLMClient) -> str | None:
    """Few-shot CoT：3 个示例引导逐步推理。"""
    prompt = (
        FEW_SHOT_PREFIX + "\n\n---\n\n"
        + f"Problem: {sample.problem}\n\n"
        + "Let's think step by step."
    )
    resp = chat(client, prompt)
    if not resp:
        return None
    return extract_answer(resp) or ""


def reason_sc(sample: MATHSample, client: LLMClient,
              num_paths: int = 5) -> str | None:
    """Self-Consistency：num_paths 路采样 + 多数投票。"""
    prompt = (
        FEW_SHOT_PREFIX + "\n\n---\n\n"
        + f"Problem: {sample.problem}\n\n" + _COT_SUFFIX
    )
    votes: list[str] = []
    api_ok = False
    for _ in range(num_paths):
        resp = chat(client, prompt)
        if resp:
            api_ok = True
            ans = extract_answer(resp)
            if ans:
                votes.append(normalize_answer(ans))
    if not api_ok:
        return None
    if not votes:
        return ""
    return Counter(votes).most_common(1)[0][0]


def reason_multi_agent(sample: MATHSample, client: LLMClient,
                       num_agents: int = 3, debate_rounds: int = 2) -> str | None:
    """Multi-Agent Debate：独立作答 → 辩论 → 多数投票。"""
    init_prompt = (
        FEW_SHOT_PREFIX + "\n\n---\n\n"
        + f"Problem: {sample.problem}\n\n" + _COT_SUFFIX
    )
    solutions = [chat(client, init_prompt) for _ in range(num_agents)]
    if not any(solutions):
        return None

    for _ in range(debate_rounds):
        new_solutions = []
        for i in range(num_agents):
            others = "\n\n".join(
                f"[Agent {j+1}]:\n{s}"
                for j, s in enumerate(solutions) if j != i and s
            )
            debate_prompt = (
                f"Problem: {sample.problem}\n\n"
                f"Other agents' solutions:\n\n{others}\n\n"
                f"Review the solutions above, identify any errors, "
                f"then solve the problem yourself step by step. "
                f"End with your answer in \\boxed{{}}."
            )
            new_solutions.append(chat(client, debate_prompt))
        solutions = new_solutions

    votes = [normalize_answer(a) for s in solutions if s and (a := extract_answer(s))]
    if not votes:
        return ""
    return Counter(votes).most_common(1)[0][0]


# ─────────── Step-Aware Verifier ───────────

_STEP_VERIFIER_PROMPT = """\
You are an expert math grader. Below is a competition problem and a candidate \
solution split into numbered steps.

Problem:
{problem}

Solution steps:
{numbered}

Evaluate EACH step: is it mathematically correct given the previous steps?
Output ONLY a JSON array of integers (1=correct, 0=incorrect), length={n}.
Example for 3 steps: [1, 1, 0]"""


def _split_steps(solution: str) -> list[str]:
    lines = [l.strip() for l in solution.strip().split("\n") if l.strip()]
    steps: list[str] = []
    for ln in lines:
        parts = re.split(r'(?<=[.;])\s+(?=[A-Z$\\])', ln)
        steps.extend(p.strip() for p in parts if len(p.strip()) > 1)
    return steps or [solution.strip()]


def _parse_step_scores(resp: str, n: int) -> list[float]:
    m = re.search(r'\[([0-9,\s]+)\]', resp)
    if not m:
        return [0.5] * n
    nums = [1.0 if int(x) >= 1 else 0.0 for x in re.findall(r'\d+', m.group(1))]
    if not nums:
        return [0.5] * n
    if len(nums) < n:
        nums += [nums[-1]] * (n - len(nums))
    return nums[:n]


def reason_verifier(sample: MATHSample,
                    client_sample: LLMClient,
                    client_det: LLMClient,
                    num_paths: int = 5) -> str | None:
    """Step-Aware Verifier：多路采样 + 逐步骤评分 + 加权投票。

    每条候选解被拆分为推理步骤，verifier 对每步单独打分（0/1），
    路径权重 = 正确步骤占比，再按答案汇总加权得分取最高。
    """
    gen_prompt = (
        FEW_SHOT_PREFIX + "\n\n---\n\n"
        + f"Problem: {sample.problem}\n\n" + _COT_SUFFIX
    )
    candidates = [chat(client_sample, gen_prompt) for _ in range(num_paths)]
    if not any(candidates):
        return None

    weighted: dict[str, float] = {}
    for sol in candidates:
        if not sol:
            continue
        ans = extract_answer(sol)
        if not ans:
            continue
        steps = _split_steps(sol)
        numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
        verify_prompt = _STEP_VERIFIER_PROMPT.format(
            problem=sample.problem, numbered=numbered, n=len(steps),
        )
        scores = _parse_step_scores(chat(client_det, verify_prompt), len(steps))
        weight = sum(scores) / len(scores) if scores else 0.0
        key = normalize_answer(ans)
        weighted[key] = weighted.get(key, 0.0) + weight

    if not weighted:
        return ""
    return max(weighted, key=weighted.__getitem__)


# ─────────────────────────── 评估工具 ───────────────────────────

def run_strategy(
    fn: Callable[[MATHSample], str | None],
    samples: list[MATHSample],
    workers: int,
) -> tuple[list, float, int, int]:
    """运行策略，返回 (preds, accuracy, api_failed, format_failed)。

    - api_failed:    pred is None，剔除出分母
    - format_failed: pred == ""，有回复但无答案，计入分母算错
    - accuracy = 答对数 / (总题数 - api_failed)
    """
    with ThreadPoolExecutor(max_workers=workers) as ex:
        preds = list(ex.map(fn, samples))
    api_failed = sum(1 for p in preds if p is None)
    scored = [(p, s) for p, s in zip(preds, samples) if p is not None]
    format_failed = sum(1 for p, _ in scored if p == "")
    correct = sum(answers_match(p, s.gold_answer) for p, s in scored if p)
    acc = correct / len(scored) if scored else 0.0
    return preds, acc, api_failed, format_failed


def save_results(out_path: Path, strategy_label: str, model: str,
                 samples: list[MATHSample], preds: list,
                 acc: float, api_failed: int, format_failed: int) -> None:
    """保存 MATH 实验结果：汇总指标 + 逐题明细。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_valid = len(samples) - api_failed
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{strategy_label}\n")
        f.write(f"模型: {model}\n")
        f.write(f"准确率: {acc:.2%}\n")
        f.write(
            f"API失败: {api_failed}/{len(samples)}, "
            f"无答案计错: {format_failed}, 参与统计: {n_valid}题\n\n"
        )
        for i, (s, p) in enumerate(zip(samples, preds)):
            if p is None:
                mark = "API失败"
            elif p == "":
                mark = "✗(无答案)"
            else:
                mark = "✓" if answers_match(p, s.gold_answer) else "✗"
            f.write(f"[{i}] {s.level} | {s.subject}\n")
            f.write(f"Q: {s.problem[:120]}\n")
            f.write(f"Gold: {s.gold_answer}\n")
            f.write(f"Pred: {p!r}  {mark}\n\n")
