"""Replay options shared with the standard-library-only Colab launcher."""

import contextlib
import os
from collections.abc import Iterator
from contextvars import ContextVar

# Camera encoders can run concurrently. Keep each single-threaded and put
# the MP4 index before the video data so web playback can start immediately.
REPLAY_FFMPEG_ARGS = ("-threads", "1", "-movflags", "+faststart")

#: Include an annotated video alongside clean camera views, unless the caller opts out.
REPLAY_DASHBOARD_ENV = "MESOZOIC_REPLAY_DASHBOARD"
_dashboard_override: ContextVar[bool | None] = ContextVar("replay_dashboard", default=None)


def replay_dashboard_enabled() -> bool:
    """Resolve a session's choice first, then the environment, defaulting to both views."""
    enabled = _dashboard_override.get()
    if enabled is not None:
        return enabled
    raw = os.environ.get(REPLAY_DASHBOARD_ENV, "").strip() or "1"
    if raw not in ("0", "1"):
        raise ValueError(f"{REPLAY_DASHBOARD_ENV} must be 0 or 1, not {raw!r}")
    return raw == "1"


@contextlib.contextmanager
def replay_dashboard(enabled: bool) -> Iterator[None]:
    """Apply a CLI or notebook choice without changing the kernel's environment."""
    token = _dashboard_override.set(enabled)
    try:
        yield
    finally:
        _dashboard_override.reset(token)
