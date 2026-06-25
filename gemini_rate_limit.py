"""Shared rate limiting and retry logic for Gemini API calls."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from google.api_core import exceptions as google_exceptions

logger = logging.getLogger(__name__)

T = TypeVar("T")

_rate_limiter: "GeminiRateLimiter | None" = None


def init_gemini_rate_limiter(config: dict[str, Any]) -> "GeminiRateLimiter":
    """Initialize the shared Gemini rate limiter from config."""
    global _rate_limiter
    rate_cfg = config.get("gemini_rate_limit", {})
    _rate_limiter = GeminiRateLimiter(
        requests_per_minute=rate_cfg.get("requests_per_minute", 5),
        min_request_interval_seconds=rate_cfg.get("min_request_interval_seconds"),
        max_retries=rate_cfg.get("max_retries", 10),
        retry_buffer_seconds=rate_cfg.get("retry_buffer_seconds", 1.0),
    )
    return _rate_limiter


def get_gemini_rate_limiter() -> "GeminiRateLimiter":
    """Return the shared Gemini rate limiter."""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = GeminiRateLimiter()
    return _rate_limiter


def _parse_retry_delay(error_message: str, default: float = 35.0) -> float:
    """Extract retry delay from a Gemini 429 error message."""
    match = re.search(r"retry in ([\d.]+)s", error_message, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return default


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if the exception indicates an API rate limit."""
    if isinstance(exc, google_exceptions.ResourceExhausted):
        return True
    message = str(exc).lower()
    return "429" in message or "quota" in message or "rate limit" in message


class GeminiRateLimiter:
    """Throttle Gemini requests and retry when rate-limited."""

    def __init__(
        self,
        requests_per_minute: float = 5,
        min_request_interval_seconds: float | None = None,
        max_retries: int = 10,
        retry_buffer_seconds: float = 1.0,
    ) -> None:
        if min_request_interval_seconds is not None:
            self.min_interval = min_request_interval_seconds
        else:
            self.min_interval = 60.0 / requests_per_minute

        self.max_retries = max_retries
        self.retry_buffer_seconds = retry_buffer_seconds
        self._lock = threading.Lock()
        self._last_request_at = 0.0

        logger.info(
            "Gemini rate limiter enabled: min interval %.1fs (~%.1f req/min)",
            self.min_interval,
            60.0 / self.min_interval,
        )

    def _wait_for_slot(self) -> None:
        """Block until the next request slot is available."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_at
            if elapsed < self.min_interval:
                sleep_for = self.min_interval - elapsed
                logger.info(
                    "Gemini rate limit: waiting %.1fs before next request",
                    sleep_for,
                )
                time.sleep(sleep_for)
            self._last_request_at = time.monotonic()

    def execute(self, func: Callable[[], T]) -> T:
        """Run a Gemini API call with throttling and 429 retries."""
        for attempt in range(1, self.max_retries + 1):
            self._wait_for_slot()
            try:
                return func()
            except Exception as exc:
                if not _is_rate_limit_error(exc) or attempt == self.max_retries:
                    raise

                retry_delay = _parse_retry_delay(str(exc)) + self.retry_buffer_seconds
                logger.warning(
                    "Gemini rate limited (attempt %d/%d). Retrying in %.1fs.",
                    attempt,
                    self.max_retries,
                    retry_delay,
                )
                time.sleep(retry_delay)
                with self._lock:
                    self._last_request_at = time.monotonic()

        raise RuntimeError("Gemini rate limiter exhausted all retries")
