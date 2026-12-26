"""Task limits and wall-clock progress estimates for one worker attempt."""

import json
import os
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import wraps

from environments.shared.swimmer_config import NON_HOLD_TIMESTEPS

START = time.monotonic()
HOUR = 3600
ALERT_HOURS = 4


@dataclass(frozen=True)
class Resources:
    hours: int
    large_disk: bool


def resources(kind, packed, budget, override=None):
    # A short marine smoke test and a full validation need different storage.
    large = kind == "screen" and budget > NON_HOLD_TIMESTEPS
    hours = 72 if packed else 144 if large else 48 if kind == "certify" else 36
    if override is not None:
        if type(override) is not int or not 1 <= override <= 168:
            raise ValueError("Timeout must be an integer from 1 to 168 hours")
        hours = override
    return Resources(hours, large)


def inherited_hours(duration):
    if not isinstance(duration, str) or not duration.endswith("s") or not duration[:-1].isdigit():
        raise ValueError("Expected a Batch duration in whole hours")
    hours, remainder = divmod(int(duration[:-1]), HOUR)
    if remainder or not 1 <= hours <= 168:
        raise ValueError("Invalid original time limit")
    return hours


class Clock:
    """Compare the last five sample intervals with all observed progress on this stage."""

    def __init__(self, seed, swimmer):
        self.seed = seed
        self.swimmer = swimmer
        self.reserve = 8 if swimmer else 4
        self.limit = int(os.environ.get("MESO_TIMEOUT_HOURS", "0"))
        self.recent = deque(maxlen=6)
        self.stage = None

    def event(self, phase, **fields):
        now = datetime.now(UTC)
        event = dict(event="batch_timing", seed=self.seed, phase=phase, utc=now.isoformat(), **fields)
        if self.limit and "remaining_hours" in fields:
            left = self.limit - (time.monotonic() - START) / HOUR
            margin = left - fields["remaining_hours"]
            event.update(
                margin_hours=round(margin, 2),
                at_risk=margin < ALERT_HOURS,
                estimated_finish_utc=(now + timedelta(hours=fields["remaining_hours"])).isoformat(),
            )
        print(json.dumps(event), flush=True)
        return event

    def sample(self, stage, row, *, saved=False):
        now = time.monotonic()
        steps, target = row["steps"], row["target"]
        phase = row["state"]
        if stage != self.stage or steps < self.recent[-1][0]:
            self.stage = stage
            self.first = (steps, now)
            self.recent.clear()
            self.previous = None
        elif not saved and phase == self.previous and steps - self.recent[-1][0] < 50_000:
            return None
        self.previous = phase
        remaining = max(0, target - steps)
        fields = dict(stage=stage, steps=steps, target=target, remaining_steps=remaining)
        if not self.swimmer and row.get("latest_checkpoint") and phase in ("complete", "stopped"):
            return self.event("post_training", training_state=phase, **fields)
        if not self.recent or self.recent[-1][0] != steps:
            self.recent.append((steps, now))
        if len(self.recent) > 1 and phase in ("training", "checkpoint") and remaining:
            seconds = max((now - t) / (steps - n) for n, t in (self.first, self.recent[0]))
            fields.update(
                remaining_hours=round(remaining * seconds / HOUR + self.reserve, 3), finish_reserve_hours=self.reserve
            )
        return self.event(phase, **fields)


def timed_publication(publish):
    """Log the final transfer boundary even on a publication-only attempt."""

    @wraps(publish)
    def wrapped(storage):
        clock = Clock(storage.identity.get("seed"), "budget" in storage.identity)
        clock.event("publishing")
        result = publish(storage)
        clock.event("published")
        return result

    return wrapped
