"""Gemini-based answer generation module."""

from __future__ import annotations

import logging
import time
from typing import Any

import google.generativeai as genai

from gemini_rate_limit import get_gemini_rate_limiter
from utils import get_google_api_key

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Context: {context}

Question: {question}

Answer using only the provided context."""


class GeminiGenerator:
    """Generate answers from retrieved contexts using Gemini."""

    def __init__(self, config: dict[str, Any]) -> None:
        api_key = get_google_api_key()
        genai.configure(api_key=api_key)
        self.model_name = config["gemini_model"]
        generation_cfg = config.get("generation", {})

        self.generation_config = genai.types.GenerationConfig(
            temperature=generation_cfg.get("temperature", 0.0),
            top_p=generation_cfg.get("top_p", 1.0),
            max_output_tokens=generation_cfg.get("max_output_tokens", 512),
        )
        self.model = genai.GenerativeModel(self.model_name)
        logger.info("Gemini generator initialized (model=%s)", self.model_name)

    def build_prompt(self, question: str, contexts: list[str]) -> str:
        """Format the generation prompt with retrieved contexts."""
        context_block = "\n\n".join(
            f"[{index + 1}] {doc}" for index, doc in enumerate(contexts)
        )
        return PROMPT_TEMPLATE.format(context=context_block, question=question)

    def generate(self, question: str, contexts: list[str]) -> tuple[str, float]:
        """
        Generate an answer from retrieved contexts.

        Returns:
            Tuple of (generated_answer, generation_latency_seconds).
        """
        prompt = self.build_prompt(question, contexts)
        start = time.perf_counter()
        limiter = get_gemini_rate_limiter()

        try:
            response = limiter.execute(
                lambda: self.model.generate_content(
                    prompt,
                    generation_config=self.generation_config,
                )
            )
            answer = response.text.strip()
        except Exception as exc:
            logger.error("Gemini generation failed: %s", exc)
            raise

        latency = time.perf_counter() - start
        return answer, latency
