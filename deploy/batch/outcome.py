"""One machine-readable result per seed, independent of the Batch task state."""

import json
from dataclasses import asdict, dataclass


@dataclass
class Outcome:
    seed: int
    publication: str = "unconfirmed"
    science: str = "unmeasured"
    recount: str = "not_requested"

    def published(self, status):
        self.publication = "verified"
        self.science = {
            "complete": "passed",
            "partial": "partial",
            "failed": "failed",
            "screen": "screen_only",
        }[status]

    def log(self, execution, *, source="worker"):
        record = dict(event="batch_outcome", source=source, execution=execution, **asdict(self))
        print(json.dumps(record, sort_keys=True), flush=True)
