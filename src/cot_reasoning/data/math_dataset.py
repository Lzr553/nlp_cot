"""MATH (Hendrycks) 竞赛数学数据集加载。

来源: EleutherAI/hendrycks_math
格式: 自由文本题目 + 解题过程，答案在 \\boxed{...} 中
难度: Level 1-5（Level 3-5 对模型有挑战性）
科目: algebra, counting_and_probability, geometry, ...
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


@dataclass
class MATHSample:
    problem: str
    gold_answer: str      # 从 solution 的 \boxed{} 中提取
    level: str            # "Level 1" ~ "Level 5"
    subject: str
    solution: str = ""    # 完整解题过程（用于 few-shot）
    raw: Dict[str, Any] = field(default_factory=dict)


def extract_boxed(text: str) -> str:
    """从 LaTeX 文本中提取最后一个 \\boxed{...} 的内容。"""
    # 处理嵌套大括号
    matches = []
    i = 0
    while i < len(text):
        if text[i:i+7] == r'\boxed{':
            depth = 0
            j = i + 7
            while j < len(text):
                if text[j] == '{':
                    depth += 1
                elif text[j] == '}':
                    if depth == 0:
                        matches.append(text[i+7:j])
                        break
                    depth -= 1
                j += 1
        i += 1
    return matches[-1].strip() if matches else ""


def normalize_answer(ans: str) -> str:
    """标准化答案：去空格、统一格式。"""
    ans = ans.strip()
    ans = re.sub(r'\s+', '', ans)       # 去所有空格
    ans = ans.replace('\\,', '')        # 去 LaTeX 千位分隔符
    ans = ans.replace('\\!', '')
    return ans.lower()


def _latex_to_sympy_str(s: str) -> str:
    """将常见 LaTeX 记号转成 SymPy 可解析的表达式字符串。"""
    s = s.strip().strip('$')
    s = s.replace('\\left', '').replace('\\right', '')
    s = s.replace('\\!', '').replace('\\,', '').replace('\\ ', '')
    s = s.replace('\\cdot', '*').replace('\\times', '*')
    s = s.replace('\\%', '').replace('%', '')
    s = s.replace('^{\\circ}', '').replace('^\\circ', '')  # 去角度符号
    s = re.sub(r'\\d?frac\{([^{}]+)\}\{([^{}]+)\}', r'(\1)/(\2)', s)
    s = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', s)
    s = re.sub(r'\\sqrt(\w)', r'sqrt(\1)', s)
    s = s.replace('\\pi', 'pi')
    s = s.replace('{', '(').replace('}', ')')
    s = s.replace('^', '**')                    # 幂：LaTeX/普通 ^ -> Python **
    s = re.sub(r'(?<=\d),(?=\d)', '', s)        # 去千位逗号 2,000 -> 2000
    s = re.sub(r'(\d)\(', r'\1*(', s)          # 3(x) -> 3*(x)
    s = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', s)  # 3x -> 3*x
    return s


def _sympy_equal(pred: str, gold: str) -> bool:
    """用 SymPy 判断两个表达式是否数学等价（1/2 == 0.5, x^2+1 == 1+x^2）。"""
    try:
        from sympy import simplify, sympify, Eq, nsimplify
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations,
            implicit_multiplication_application,
        )
        transforms = standard_transformations + (implicit_multiplication_application,)
        p = parse_expr(_latex_to_sympy_str(pred), transformations=transforms)
        g = parse_expr(_latex_to_sympy_str(gold), transformations=transforms)
        diff = simplify(p - g)
        return diff == 0
    except Exception:
        return False


def answers_match(pred: str, gold: str) -> bool:
    """判断预测答案与金标准是否一致。

    先做字符串归一化精确匹配（快），失败再尝试 SymPy 数学等价（处理
    1/2 vs 0.5、x^2+1 vs 1+x^2 等格式差异导致的误判）。
    """
    if not pred or not gold:
        return False
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if p == g:
        return True
    return _sympy_equal(pred, gold)


def load_math(
    split: str = "test",
    max_samples: Optional[int] = None,
    subjects: Optional[List[str]] = None,
    min_level: int = 1,
    max_level: int = 5,
) -> List[MATHSample]:
    """加载 MATH 数据集。"""
    from datasets import load_dataset

    subjects = subjects or SUBJECTS
    samples: List[MATHSample] = []

    for subject in subjects:
        try:
            ds = load_dataset("EleutherAI/hendrycks_math", subject, split=split)
        except Exception as e:
            logger.warning(f"Failed to load {subject}: {e}")
            continue

        for item in ds:
            level_str = item.get("level", "Level 1")
            try:
                level_num = int(level_str.split()[-1])
            except Exception:
                level_num = 1
            if not (min_level <= level_num <= max_level):
                continue

            gold = extract_boxed(item["solution"])
            if not gold:
                continue

            samples.append(MATHSample(
                problem=item["problem"],
                gold_answer=gold,
                level=level_str,
                subject=subject,
                solution=item["solution"],
                raw=dict(item),
            ))
            if max_samples and len(samples) >= max_samples:
                logger.info(f"Loaded {len(samples)} MATH samples")
                return samples

    logger.info(f"Loaded {len(samples)} MATH samples")
    return samples


def format_prompt(sample: MATHSample) -> str:
    return (
        f"Problem: {sample.problem}\n\n"
        f"Solve the problem step by step. "
        f"Put your final answer inside \\boxed{{}}."
    )


def extract_answer(text: str) -> Optional[str]:
    """从模型输出中提取答案。

    优先 \\boxed{}；若无，保守兜底匹配 "the answer is X"（弱模型常不写 boxed）。
    """
    ans = extract_boxed(text)
    if ans:
        return ans
    # 兜底：the answer is $...$ / the answer is X（取该句到行尾/句号前）
    m = re.search(r'answer\s+is[:\s]*\$?\\?\(?\s*([^\n.$]+?)\s*\)?\$?\s*[.\n]',
                  text, re.IGNORECASE)
    if m:
        cand = m.group(1).strip()
        if cand:
            return cand
    return None
