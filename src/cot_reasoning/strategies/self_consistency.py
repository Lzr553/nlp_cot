"""Self-Consistency 策略。

参考: Self-Consistency Improves Chain of Thought Reasoning in Language Models
- 对同一问题生成多条推理路径
- 对不同路径的答案取多数投票
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import List, Optional

from cot_reasoning.data.aqua import AQuASample, extract_answer
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class SelfConsistencyStrategy(BaseStrategy):
    """Self-Consistency 推理策略。

    生成多条推理路径，对答案取多数投票。
    """

    def __init__(
        self,
        client: LLMClient,
        few_shot_examples: Optional[List[AQuASample]] = None,
        num_paths: int = 5,
    ):
        super().__init__(client, few_shot_examples)
        self.num_paths = num_paths

    def reason(self, sample: AQuASample) -> str:
        """执行 Self-Consistency 推理。

        1. 生成 num_paths 条推理路径 (temperature > 0 产生多样性)
        2. 提取每条路径的答案
        3. 投票选出多数答案
        """
        prompt = self._build_prompt(sample, include_answer=True)
        answers = []

        for _ in range(self.num_paths):
            # 使用非零 temperature 产生多样性
            response = self.client.chat(prompt, temperature=0.7)
            answer = extract_answer(response)
            if answer and answer != "?":
                answers.append(answer)

        if not answers:
            logger.warning("No valid answers extracted from any path")
            return "?"

        # 多数投票
        counter = Counter(answers)
        majority, count = counter.most_common(1)[0]
        logger.debug(f"Self-Consistency votes: {dict(counter)} → {majority}")
        return majority
