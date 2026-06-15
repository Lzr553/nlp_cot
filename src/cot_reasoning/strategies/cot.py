"""基础 Chain-of-Thought 推理策略。

Zero-shot CoT: "Let's think step by step."
Few-shot CoT:  提供 k 个带 rationale 的示例
"""

from __future__ import annotations

import logging
from typing import List, Optional

from cot_reasoning.data.aqua import AQuASample, extract_answer
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class CoTStrategy(BaseStrategy):
    """基础 Chain-of-Thought 策略。

    使用 "Let's think step by step" 触发思维链推理。
    """

    def reason(self, sample: AQuASample) -> str:
        prompt = self._build_prompt(sample, include_answer=True)
        response = self.client.chat(prompt)
        answer = extract_answer(response)

        if answer is None:
            logger.warning(f"Failed to extract answer from: {response}...")
            answer = "?"  # 无法提取

        return answer
