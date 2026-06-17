"""配置管理模块。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class LLMConfig:
    """LLM API 配置。"""

    provider: str = "deepseek"          # deepseek | openai | qwen | custom
    api_key: str = ""                   # API key (留空则从环境变量读取)
    api_base: str = "https://api.deepseek.com/v1"  # API 地址
    model: str = "deepseek-chat"        # 模型名称
    max_tokens: int = 2048
    temperature: float = 0.0            # 0 = 贪婪解码
    top_p: float = 1.0
    timeout: int = 120                  # 请求超时 (秒)


@dataclass
class DataConfig:
    """数据配置。"""

    split: str = "test"                 # 数据分割
    max_samples: Optional[int] = None   # 最大样本数 (调试用)
    min_level: int = 5                  # MATH 最低难度
    max_level: int = 5                  # MATH 最高难度


@dataclass
class StrategyConfig:
    """推理策略配置。"""

    name: str = "cot"                   # direct | zero_shot_cot | cot | self_consistency | multi_agent
    few_shot_examples: int = 3          # Few-shot 示例数
    num_paths: int = 7                  # Self-Consistency: 推理路径数 (奇数避免平票)
    num_agents: int = 3                 # Multi-Agent Debate: Agent 数量
    debate_rounds: int = 2              # Multi-Agent Debate: 辩论轮数


@dataclass
class AppConfig:
    """应用总配置。"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    data: DataConfig = field(default_factory=DataConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    seed: int = 42
    output_dir: str = "./output"
    max_workers: int = 8                # 并发题目数 (1 = 串行)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        llm = LLMConfig(**raw.get("llm", {}))
        data = DataConfig(**raw.get("data", {}))
        strategy = StrategyConfig(**raw.get("strategy", {}))
        return cls(
            llm=llm,
            data=data,
            strategy=strategy,
            seed=raw.get("seed", 42),
            output_dir=raw.get("output_dir", "./output"),
            max_workers=raw.get("max_workers", 8),
        )

    def resolve_api_key(self) -> None:
        """从环境变量解析 API key。"""
        if not self.llm.api_key:
            env_map = {
                "deepseek": "DEEPSEEK_API_KEY",
                "openai": "OPENAI_API_KEY",
                "qwen": "DASHSCOPE_API_KEY",
                "zhipu": "ZHIPU_API_KEY",
                "siliconflow": "SILICONFLOW_API_KEY",
            }
            env_var = env_map.get(self.llm.provider, "OPENAI_API_KEY")
            self.llm.api_key = os.environ.get(env_var, "")
            if not self.llm.api_key:
                raise RuntimeError(
                    f"API key not found. Set environment variable {env_var} "
                    f"or set llm.api_key in config."
                )
