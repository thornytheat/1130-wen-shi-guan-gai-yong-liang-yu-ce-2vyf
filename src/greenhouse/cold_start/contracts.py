from collections.abc import Mapping
from dataclasses import dataclass

from ..rootzone_history.contracts import CropObservation, RecordError, magnitude


@dataclass(frozen=True, slots=True)
class ReplaySpec:
    """冷棚借样回放的时间与参数选择约定。"""

    candidates: tuple[float, ...]
    cutoff: int
    days: int
    calibration_days: int
    alpha: float
    exceed_tolerance: float
    default_penalty: float
    min_donor_zones: int

    @classmethod
    def parse(cls, document: Mapping) -> "ReplaySpec":
        if not isinstance(document, Mapping):
            raise RecordError("document", "OBJECT_REQUIRED")
        raw_candidates = document.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise RecordError("candidates", "LIST_REQUIRED")
        candidates = []
        for value in raw_candidates:
            if isinstance(value, bool):
                raise RecordError("candidates", "NUMBER_REQUIRED")
            try:
                penalty = float(value)
            except (ValueError, TypeError) as error:
                raise RecordError("candidates", "NUMBER_INVALID") from error
            if penalty <= 0:
                raise RecordError("candidates", "NUMBER_RANGE")
            candidates.append(penalty)
        cutoff = magnitude(document, "cutoff", 1, 365, whole=True)
        days = magnitude(document, "days", 1, 365, whole=True)
        calibration_days = magnitude(document, "calibration_days", 1, 365, whole=True)
        alpha = magnitude(document, "alpha", 0.001, 0.499, whole=False)
        exceed_tolerance = magnitude(document, "exceed_tolerance", 0.0, 1.0, whole=False)
        default_penalty = magnitude(document, "default_penalty", 0.0001, 1e6, whole=False)
        min_donor_zones = magnitude(document, "min_donor_zones", 1, 100, whole=True)
        if calibration_days >= days:
            raise RecordError("calibration_days", "WINDOW_ORDER")
        return cls(
            tuple(candidates),
            cutoff,
            days,
            calibration_days,
            alpha,
            exceed_tolerance,
            default_penalty,
            min_donor_zones,
        )

    def tuning_policy(self) -> dict:
        return {
            "candidates": list(self.candidates),
            "cutoff": self.cutoff,
            "days": self.days,
            "default": self.default_penalty,
        }

    def evidence(self) -> dict:
        return {
            "candidates": list(self.candidates),
            "cutoff": self.cutoff,
            "days": self.days,
            "calibration_days": self.calibration_days,
            "alpha": self.alpha,
            "exceed_tolerance": self.exceed_tolerance,
            "default_penalty": self.default_penalty,
            "min_donor_zones": self.min_donor_zones,
        }


def parse_observations(documents):
    """冷棚开班复用根区观测合同，非法行隔离到拒绝列表。"""
    accepted = []
    rejected = []
    for row, document in enumerate(documents, start=1):
        try:
            accepted.append(CropObservation.parse(document))
        except RecordError as exc:
            raw_key = document.get("zone") if isinstance(document, Mapping) else None
            identifier = str(raw_key)[:140] if raw_key is not None else ""
            rejected.append(
                {"row": row, "source": identifier, "field": exc.field, "reason": exc.reason}
            )
    return tuple(accepted), tuple(rejected)
