"""Rate-limited LangChain Gemini client for RAGAS evaluation."""

from __future__ import annotations

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from gemini_rate_limit import get_gemini_rate_limiter


class RateLimitedChatGoogleGenerativeAI(ChatGoogleGenerativeAI):
    """ChatGoogleGenerativeAI wrapper that respects shared Gemini rate limits."""

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        limiter = get_gemini_rate_limiter()
        return limiter.execute(lambda: super().invoke(input, config=config, **kwargs))

    def generate(self, messages: Any, **kwargs: Any) -> Any:
        limiter = get_gemini_rate_limiter()
        return limiter.execute(lambda: super().generate(messages, **kwargs))
