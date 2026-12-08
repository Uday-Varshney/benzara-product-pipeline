"""Retry helpers with exponential backoff for transient API and HTTP failures."""

from __future__ import annotations

import logging
from typing import Callable, TypeVar

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _is_retryable(exc: BaseException) -> bool:
    """Retry transient network/5xx errors, but fail fast on 4xx/429 quota errors."""
    msg = str(exc)
    for non_retryable in ("429", "RESOURCE_EXHAUSTED", "400", "INVALID_ARGUMENT", "401", "403"):
        if non_retryable in msg:
            return False
    return True


def run_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 8.0,
) -> T:
    """Execute a callable with exponential backoff on transient exceptions."""

    @retry(
        reraise=True,
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1.5, min=min_wait, max=max_wait),
        retry=retry_if_exception(_is_retryable),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    def _wrapped() -> T:
        return fn()

    return _wrapped()
