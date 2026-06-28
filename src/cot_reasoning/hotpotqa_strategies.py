"""HotpotQA 数据加载、评估指标与 IRCoT 策略实现。"""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from cot_reasoning.llm.client import LLMClient


# ─────────────── 数据 ───────────────

@dataclass
class HotpotSample:
    question: str
    gold_answer: str
    context: list[tuple[str, list[str]]]


def load_hotpotqa(cache_path: Path, max_samples: int = 100) -> list[HotpotSample]:
    if not cache_path.exists():
        raise FileNotFoundError(
            f"缓存文件不存在: {cache_path}\n"
            f"请先运行: python scripts/download_hotpotqa.py"
        )
    with open(cache_path, encoding="utf-8") as f:
        data = json.load(f)
    samples = []
    for item in data[:max_samples]:
        samples.append(HotpotSample(
            question=item["question"],
            gold_answer=item["answer"],
            context=[(p[0], p[1]) for p in item["context"]],
        ))
    return samples


# ─────────────── 评估 ───────────────

def _normalize(text: str) -> str:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(t for t in text.split() if t not in {"a", "an", "the"}).strip()


def token_f1(pred: str, gold: str) -> float:
    pred_tok = _normalize(pred).split()
    gold_tok = _normalize(gold).split()
    if not pred_tok or not gold_tok:
        return 0.0
    common = Counter(pred_tok) & Counter(gold_tok)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pred_tok)
    r = num_same / len(gold_tok)
    return 2 * p * r / (p + r)


def exact_match(pred: str, gold: str) -> bool:
    """HotpotQA 标准 EM：归一化后完全匹配。"""
    return bool(pred and gold and _normalize(pred) == _normalize(gold))


# ─────────────── 工具 ───────────────

def _chat(client: LLMClient, prompt: str, retries: int = 3) -> str:
    for _ in range(retries):
        resp = client.chat(prompt)
        if resp.strip():
            return resp
    return ""


def _normalize_yn(text: str) -> str:
    m = re.match(r'^(yes|no)\b', text.strip(), re.IGNORECASE)
    return m.group(1).lower() if m else text


def _extract_answer(resp: str) -> str:
    m = re.search(r'the answer is[:\s]+(.+?)(?:\.|$)', resp, re.IGNORECASE)
    if m:
        return _normalize_yn(m.group(1).strip())
    lines = [l.strip() for l in resp.strip().splitlines() if l.strip()]
    return _normalize_yn(lines[-1]) if lines else ""


_STOPWORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could","should",
    "what","which","who","whom","where","when","why","how","that","this",
    "it","its","of","in","on","at","to","for","with","by","from","about",
    "and","or","but","not","no","so","if","as",
}


def _retrieve_one(query: str, passages: list[str], exclude: set[int]) -> int:
    q_words = set(re.findall(r'\w+', query.lower())) - _STOPWORDS
    best_idx, best_score = -1, -1
    for i, p in enumerate(passages):
        if i in exclude:
            continue
        score = len(q_words & (set(re.findall(r'\w+', p.lower())) - _STOPWORDS))
        if score > best_score:
            best_score, best_idx = score, i
    return best_idx


# ─────────────── 策略函数 ───────────────
# 返回 None = API 失败（剔除出分母）；"" = 无答案（算错）

def reason_direct(sample: HotpotSample, client: LLMClient) -> str | None:
    """直接回答，无检索。"""
    prompt = (
        f"Question: {sample.question}\n\n"
        f"Answer in one short phrase. The answer is:"
    )
    resp = _chat(client, prompt)
    if not resp:
        return None
    line = resp.strip().splitlines()[0].strip()
    return _extract_answer("The answer is: " + line) or line


def reason_ircot(sample: HotpotSample, client: LLMClient,
                 num_steps: int = 3) -> str | None:
    """IRCoT：每步推理句引导检索一个相关段落，重复 num_steps 次后生成答案。"""
    passages = [f"{t}: " + " ".join(ss) for t, ss in sample.context]
    retrieved_idx: set[int] = set()
    retrieved: list[str] = []
    cot: list[str] = []

    for step in range(num_steps):
        ctx = ("Retrieved context:\n"
               + "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(retrieved))
               + "\n\n") if retrieved else ""

        prompt = (
            f"Question: {sample.question}\n\n"
            + (f"{ctx}Reasoning so far: {' '.join(cot)}\n\nWrite ONE next reasoning sentence:"
               if step > 0 else
               "What is the first key fact needed to answer this? Write ONE sentence:")
        )

        raw = _chat(client, prompt).strip()
        thought = raw.splitlines()[0].strip() if raw else ""
        if not thought:
            continue
        cot.append(thought)

        idx = _retrieve_one(thought, passages, exclude=retrieved_idx)
        if idx >= 0:
            retrieved_idx.add(idx)
            retrieved.append(passages[idx])

    ctx = "Retrieved context:\n" + "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(retrieved))
    final = (f"Question: {sample.question}\n\n{ctx}\n\n"
             f"Reasoning: {' '.join(cot)}\n\nAnswer in one short phrase. The answer is:")
    resp = _chat(client, final).strip()
    if not resp:
        return None
    line = resp.splitlines()[0].strip()
    return _extract_answer("The answer is: " + line) or line


# ─────────────── 评估工具 ───────────────

def run_strategy(fn, samples: list[HotpotSample],
                 workers: int) -> tuple[list, float, float, int]:
    """返回 (preds, avg_f1, avg_em, api_failed)。None pred 剔除出分母。"""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        preds = list(ex.map(fn, samples))
    api_failed = sum(1 for p in preds if p is None)
    valid = [(p, s) for p, s in zip(preds, samples) if p is not None]
    if not valid:
        return preds, 0.0, 0.0, api_failed
    avg_f1 = sum(token_f1(p, s.gold_answer) for p, s in valid) / len(valid)
    avg_em = sum(exact_match(p, s.gold_answer) for p, s in valid) / len(valid)
    return preds, avg_f1, avg_em, api_failed
