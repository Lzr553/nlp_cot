"""Multi-Agent Debate 策略。

参考: Improving Factuality and Reasoning in Language Models through Multiagent Debate
- 多个 Agent 独立推理
- Agent 之间互相审查和辩论
- 综合各方意见得出最终答案
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import List, Optional

from cot_reasoning.data.aqua import AQuASample, extract_answer
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class MultiAgentDebateStrategy(BaseStrategy):
    """Multi-Agent Debate 推理策略。

    多个 Agent 独立生成答案后，进入辩论环节，互相审视后重新回答。
    """

    def __init__(
        self,
        client: LLMClient,
        few_shot_examples: Optional[List[AQuASample]] = None,
        num_agents: int = 2,
        debate_rounds: int = 2,
    ):
        super().__init__(client, few_shot_examples)
        self.num_agents = num_agents
        self.debate_rounds = debate_rounds

    def reason(self, sample: AQuASample) -> str:
        """执行 Multi-Agent Debate。

        1. Round 0: 各 Agent 独立推理
        2. Round 1..R: 各 Agent 查看其他 Agent 的推理，重新修正
        3. 最终投票
        """
        prompt = self._build_prompt(sample, include_answer=True)
        agent_names = [f"Agent_{i+1}" for i in range(self.num_agents)]

        # 每个 agent 的固定身份设定 (独立推理和辩论轮都复用)
        agent_systems = {
            name: f"You are {name}, a careful mathematical reasoner. Think step by step."
            for name in agent_names
        }

        # Round 0: 独立推理
        responses = {}
        for name in agent_names:
            resp = self.client.chat(prompt, system=agent_systems[name], temperature=0.3)
            responses[name] = resp

        # Debate rounds
        for r in range(self.debate_rounds):
            new_responses = {}
            for name in agent_names:
                # 收集其他 Agent 的回答
                other_answers = "\n\n".join(
                    f"{other}: {responses[other]}"
                    for other in agent_names if other != name
                )
                debate_prompt = (
                    f"{prompt}\n\n"
                    f"Other agents have provided the following reasoning:\n\n"
                    f"{other_answers}\n\n"
                    f"Now as {name}, review the others' reasoning. "
                    f"If you find any flaws, point them out. "
                    f"Then provide your final answer. "
                    f"End with 'Therefore, the answer is [A/B/C/D/E].'"
                )
                resp = self.client.chat(debate_prompt, system=agent_systems[name], temperature=0.3)
                new_responses[name] = resp
            responses = new_responses

        # 最终投票
        answers = []
        for resp in responses.values():
            ans = extract_answer(resp)
            if ans and ans != "?":
                answers.append(ans)

        if not answers:
            return "?"

        counter = Counter(answers)
        majority, count = counter.most_common(1)[0]
        logger.debug(f"Debate votes: {dict(counter)} → {majority}")
        return majority
