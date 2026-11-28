from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..rootzone_history.contracts import CropObservation, RecordError
from .analysis import (
    ColdStartDecision,
    ReplayReview,
    ReplayViolation,
    decide,
    decide_cold_zones,
    held_out_replay,
    identify_cold_zones,
)
from .contracts import ReplaySpec, parse_observations


@dataclass(frozen=True, slots=True)
class Intake:
    records: tuple[CropObservation, ...]
    rejected: tuple[dict, ...]
    read_count: int

    @property
    def accepted_count(self) -> int:
        return len(self.records)

    def rejection_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(item["reason"] for item in self.rejected).items()))

    def evidence(self) -> dict:
        return {
            "read": self.read_count,
            "accepted": self.accepted_count,
            "excluded": len(self.rejected),
            "reason_counts": self.rejection_counts(),
            "rejected": list(self.rejected),
        }


def inspect(documents: Iterable[Mapping]) -> Intake:
    accepted, rejected = parse_observations(documents)
    return Intake(accepted, rejected, len(accepted) + len(rejected))


def replay_summary(decisions):
    """工作台环节证据：每棚判断 + 触发挂起/降级的回放明细。"""
    rows = [decision.evidence() for decision in decisions]
    details = []
    seen = set()
    for decision in decisions:
        for violation in decision.violations:
            key = (decision.crop, violation.day, violation.zone)
            if key in seen:
                continue
            seen.add(key)
            details.append({"作物": decision.crop, **violation.evidence()})
    return rows, details
