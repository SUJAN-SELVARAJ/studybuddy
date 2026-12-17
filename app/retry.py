import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRYABLE_TEXT = (
    "server disconnected",
    "connection reset",
    "connection aborted",
    "timed out",
    "temporarily unavailable",
    "high demand",
    "service unavailable",
    "connecterror",
    "readtimeout",
)


def is_retryable(error: Exception) -> bool:
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    if code is None and hasattr(error, "response"):
        code = getattr(error.response, "status_code", None)
    if code in RETRYABLE_STATUS:
        return True
    message = str(error).lower()
    return any(text in message for text in RETRYABLE_TEXT)


def call_with_retry(
    operation: Callable[[], T], max_attempts: int = 3, base_delay: float = 2.0
) -> T:
    """Run operation; retry temporary API/network failures with exponential delays."""
    for attempt in range(max_attempts):
        try:
            return operation()
        except Exception as error:
            if attempt == max_attempts - 1 or not is_retryable(error):
                raise
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError("unreachable")
