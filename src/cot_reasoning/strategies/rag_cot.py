"""检索增强 CoT 策略 (IRCoT)。

参考: Interleaving Retrieval with Chain-of-Thought Reasoning
- 从数据集中检索最相似的 few-shot 示例
- 基于检索结果构建 prompt
"""

from __future__ import annotations

import logging
from typing import List, Optional

from cot_reasoning.data.aqua import AQuASample, extract_answer
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class RAGCoTStrategy(BaseStrategy):
    """检索增强 CoT 策略。

    用 BM25 或简单的关键词匹配从候选池中检索最相关的 few-shot 示例。
    """

    def __init__(
        self,
        client: LLMClient,
        few_shot_examples: Optional[List[AQuASample]] = None,
        top_k: int = 3,
        retriever: str = "bm25",
    ):
        super().__init__(client, few_shot_examples)
        self.top_k = top_k
        self.retriever = retriever

    def reason(self, sample: AQuASample) -> str:
        """执行检索增强 CoT。

        1. 从 few_shot_examples 中检索 top_k 个最相关示例
        2. 用检索到的示例构建 prompt
        3. 调用 LLM 推理
        """
        if not self.few_shot_examples:
            logger.warning("No retrieval pool available, falling back to basic CoT")
            prompt = self._build_prompt(sample, include_answer=True)
        else:
            # 检索相关示例
            retrieved = self._retrieve(sample)
            self.few_shot_examples = retrieved  # 临时替换
            prompt = self._build_prompt(sample, include_answer=True)

        response = self.client.chat(prompt)
        answer = extract_answer(response)
        return answer if answer else "?"

    def _retrieve(self, query: AQuASample) -> List[AQuASample]:
        """从候选池中检索 top_k 个最相关示例。

        使用简单的关键词重叠 (BM25 近似)。
        """
        query_words = set(query.question.lower().split())

        scored = []
        for ex in self.few_shot_examples:
            ex_words = set(ex.question.lower().split())
            overlap = len(query_words & ex_words)
            # Jaccard 相似度
            score = overlap / len(query_words | ex_words) if query_words | ex_words else 0
            scored.append((score, ex))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ex for _, ex in scored[:self.top_k]]
