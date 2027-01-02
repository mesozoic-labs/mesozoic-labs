"""One machine-readable result per seed, independent of the Batch task state."""

import json
from dataclasses import asdict, dataclass


@dataclass
class Outcome:
    seed: int
    publication: str = "unconfirmed"
    science: str = "unmeasured"
    recount: str = "not_requested"

    def measured(self, status):
        self.science = {
            "complete": "passed",
            "partial": "partial",
            "failed": "failed",
            "screen": "screen_only",
        }[status]

    def published(self, status):
        self.measured(status)
        self.publication = "verified"

    def log(self, execution, *, source="worker", **identity):
        record = dict(event="batch_outcome", source=source, execution=execution, **identity, **asdict(self))
        if source == "pack":
            del record["recount"]  # Only the worker knows whether its recount succeeded.
        print(json.dumps(record, sort_keys=True), flush=True)
