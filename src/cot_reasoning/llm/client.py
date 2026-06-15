"""LLM API 客户端 — OpenAI 兼容接口。

支持: DeepSeek, OpenAI, Qwen (DashScope), 以及任何 OpenAI 兼容 API。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


class LLMClient:
    """统一的 LLM API 客户端。

    使用方式:
        client = LLMClient(api_key="sk-...", api_base="https://api.deepseek.com/v1")
        response = client.chat("Hello!")
        response = client.chat([{"role": "user", "content": "Hello!"}])
    """

    def __init__(
        self,
        api_key: str,
        api_base: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        timeout: int = 120,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=timeout,
        )

    def chat(
        self,
        messages: str | List[Dict[str, str]],
        system: Optional[str] = None,
        **kwargs,
    ) -> str:
        """发送对话请求，返回模型回复文本。

        Args:
            messages: 字符串 (自动包装为 user message) 或消息列表
            system: 可选的 system prompt
            **kwargs: 覆盖默认参数 (temperature, max_tokens 等)

        Returns:
            模型回复文本
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if system:
            messages = [{"role": "system", "content": system}] + list(messages)

        params = {
            "model": self.model,
            "messages": messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
        }

        try:
            response = self.client.chat.completions.create(**params)
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"API call failed: {e}")
            return ""

    def batch_chat(
        self,
        prompts: List[str],
        system: Optional[str] = None,
        **kwargs,
    ) -> List[str]:
        """批量发送请求（顺序执行，非并行）。

        Args:
            prompts: 提示词列表
            system: 可选的 system prompt
            **kwargs: 覆盖默认参数

        Returns:
            回复列表
        """
        return [self.chat(p, system=system, **kwargs) for p in prompts]
