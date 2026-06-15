"""推理策略模块。"""

from cot_reasoning.strategies.base import BaseStrategy
from cot_reasoning.strategies.cot import CoTStrategy
from cot_reasoning.strategies.self_consistency import SelfConsistencyStrategy
from cot_reasoning.strategies.rag_cot import RAGCoTStrategy
from cot_reasoning.strategies.multi_agent import MultiAgentDebateStrategy

__all__ = [
    "BaseStrategy",
    "CoTStrategy",
    "SelfConsistencyStrategy",
    "RAGCoTStrategy",
    "MultiAgentDebateStrategy",
    "create_strategy",
]


def create_strategy(name: str, **kwargs) -> BaseStrategy:
    """策略工厂。"""
    registry = {
        "cot": CoTStrategy,
        "self_consistency": SelfConsistencyStrategy,
        "rag_cot": RAGCoTStrategy,
        "multi_agent": MultiAgentDebateStrategy,
    }
    name_lower = name.lower()
    if name_lower in registry:
        return registry[name_lower](**kwargs)
    raise ValueError(f"Unknown strategy: {name}. Available: {list(registry.keys())}")
