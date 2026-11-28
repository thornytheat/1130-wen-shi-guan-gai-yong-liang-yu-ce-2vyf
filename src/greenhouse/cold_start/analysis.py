from collections import defaultdict
from dataclasses import dataclass

from ..evapotranspiration.analysis import forecast, train
from ..evapotranspiration.forecast_audit import benchmark_choice
from ..moisture_band.analysis import dryness_index, learn_uncertainty


# 决策状态：只有“借样放行”可以进入自动拨水，其余全部转人工或暂缓。
STATE_AUTO = "借样放行"
STATE_REPLAY_HELD = "回放超限暂缓"
STATE_SOLAR_OUT = "光照域外人工"
STATE_WEAK_CALIBRATION = "借样校准不足"
STATE_FEW_DONORS = "借样棚区不足"
STATE_NO_DONOR = "无同作物借样"


@dataclass(frozen=True, slots=True)
class ReplayViolation:
    day: int
    zone: str
    actual_l: float
    upper_l: float

    def evidence(self) -> dict:
        return {
            "回放日": self.day,
            "留出演练棚": self.zone,
            "实灌（升）": round(self.actual_l, 2),
            "预测上界（升）": round(self.upper_l, 2),
        }


@dataclass(frozen=True, slots=True)
class ReplayReview:
    crop: str
    held_out_zone: str
    penalty: float
    donor_zones: tuple[str, ...]
    trial_rows: int
    band_support: int
    solar_min: float
    solar_max: float
    violations: tuple[ReplayViolation, ...]
    tolerance: float

    @property
    def conclusive(self) -> bool:
        return self.trial_rows > 0 and self.band_support >= 3

    @property
    def excessive(self) -> bool:
        """实灌突破预测上界的比例超过容忍度，才判定借样回放不过关。"""
        return self.trial_rows > 0 and len(self.violations) / self.trial_rows > self.tolerance

    def evidence(self) -> dict:
        return {
            "作物": self.crop,
            "整棚留出": self.held_out_zone,
            "岭惩罚": self.penalty,
            "借样棚区": list(self.donor_zones),
            "回放行数": self.trial_rows,
            "残差校准量": self.band_support,
            "借样光照范围": [round(self.solar_min, 2), round(self.solar_max, 2)],
            "超限容忍率": round(self.tolerance, 3),
            "超限行": len(self.violations),
        }


@dataclass(frozen=True, slots=True)
class ColdStartDecision:
    zone: str
    crop: str
    state: str
    solar: float
    solar_min: float | None
    solar_max: float | None
    need_l: float
    lower_l: float
    upper_l: float
    urgency: float
    donor_rows: int
    donor_zones: tuple[str, ...]
    trial_rows: int
    violations: tuple[ReplayViolation, ...]

    @property
    def auto_released(self) -> bool:
        return self.state == STATE_AUTO

    def evidence(self) -> dict:
        return {
            "棚区": self.zone,
            "作物": self.crop,
            "处置": self.state,
            "当日光照": round(self.solar, 2),
            "借样光照下界": None if self.solar_min is None else round(self.solar_min, 2),
            "借样光照上界": None if self.solar_max is None else round(self.solar_max, 2),
            "预测需水（升）": round(self.need_l, 1),
            "保底（升）": round(self.lower_l, 1),
            "需水上界（升）": round(self.upper_l, 1),
            "借样行数": self.donor_rows,
            "借样棚区数": len(self.donor_zones),
            "回放行数": self.trial_rows,
            "回放超限行": len(self.violations),
        }


def identify_cold_zones(live, past):
    """当天有根区读数、但没有任何历史聚合的棚区即为无实灌历史新棚。"""
    seasoned = {row.zone for row in past}
    return sorted({row.zone for row in live if row.zone not in seasoned})


def _donor_rows(history, crop, held_out_zone):
    # 防御性再过滤：留出棚的任何记录都不得进入拟合、校准或选参。
    return [
        row
        for row in history
        if row.crop == crop and row.zone != held_out_zone
    ]


def held_out_replay(history, *, crop, held_out_zone, spec):
    """整棚留出回放：借样棚逐棚轮换留出，校核实灌是否突破预测上界。"""
    donors = _donor_rows(history, crop, held_out_zone)
    donor_zones = tuple(sorted({row.zone for row in donors}))
    if not donors:
        return None
    penalty, _curve = benchmark_choice(donors, spec.tuning_policy())
    historical = sorted(donors, key=lambda row: (row.day, row.zone))
    first_day = spec.cutoff - spec.days
    violations: list[ReplayViolation] = []
    trial_rows = 0
    band_support = 0
    for day in range(first_day, spec.cutoff):
        fitting = [
            row for row in historical
            if row.day < day and row.published_day < day
        ]
        if len(fitting) < 4:
            continue
        fitted = train([(row.features(), row.water) for row in fitting], ridge=penalty)
        calibration = [
            row for row in fitting if row.day >= day - spec.calibration_days
        ]
        band = learn_uncertainty(
            [row.water - forecast(fitted, row.features()) for row in calibration],
            alpha=spec.alpha,
        )
        if band.support < 3:
            continue
        band_support = max(band_support, band.support)
        fixtures = [row for row in historical if row.day == day]
        for row in fixtures:
            trial_rows += 1
            upper = forecast(fitted, row.features()) + band.high
            if row.water > upper:
                violations.append(ReplayViolation(day, row.zone, row.water, upper))
    solar_values = [row.solar for row in donors]
    return ReplayReview(
        crop=crop,
        held_out_zone=held_out_zone,
        penalty=penalty,
        donor_zones=donor_zones,
        trial_rows=trial_rows,
        band_support=band_support,
        solar_min=min(solar_values),
        solar_max=max(solar_values),
        violations=tuple(violations),
        tolerance=spec.exceed_tolerance,
    )


def decide(candidate, history, *, spec, asset_limit):
    """对单个无历史新棚给出首班需水判断。"""
    donors = _donor_rows(history, candidate.crop, candidate.zone)
    donor_zones = tuple(sorted({row.zone for row in donors}))
    base = dict(
        zone=candidate.zone,
        crop=candidate.crop,
        solar=candidate.solar,
        donor_rows=len(donors),
        donor_zones=donor_zones,
    )

    def hold(state, *, solar_min=None, solar_max=None, review=None):
        return ColdStartDecision(
            state=state,
            solar_min=solar_min,
            solar_max=solar_max,
            need_l=0.0,
            lower_l=0.0,
            upper_l=0.0,
            urgency=dryness_index(27 * (0.40 - candidate.moisture)),
            trial_rows=0 if review is None else review.trial_rows,
            violations=() if review is None else review.violations,
            **base,
        )

    if not donors:
        return hold(STATE_NO_DONOR)
    if len(donor_zones) < spec.min_donor_zones:
        return hold(STATE_FEW_DONORS)

    review = held_out_replay(
        history, crop=candidate.crop, held_out_zone=candidate.zone, spec=spec
    )
    if review is None or not review.conclusive:
        return hold(STATE_WEAK_CALIBRATION, review=review)
    if review.excessive:
        return hold(
            STATE_REPLAY_HELD,
            solar_min=review.solar_min,
            solar_max=review.solar_max,
            review=review,
        )
    # 回放过关但当日光照超出借样分布，降级人工配水。
    if candidate.solar < review.solar_min or candidate.solar > review.solar_max:
        return hold(
            STATE_SOLAR_OUT,
            solar_min=review.solar_min,
            solar_max=review.solar_max,
            review=review,
        )

    fitting = sorted(donors, key=lambda row: (row.day, row.zone))
    fitted = train([(row.features(), row.water) for row in fitting], ridge=review.penalty)
    latest_day = max(row.day for row in fitting)
    calibration = [
        row for row in fitting if row.day >= latest_day - spec.calibration_days + 1
    ]
    band = learn_uncertainty(
        [row.water - forecast(fitted, row.features()) for row in calibration],
        alpha=spec.alpha,
    )
    need = forecast(fitted, candidate.features())
    lower = min(asset_limit, max(0.0, need + band.low))
    upper = min(asset_limit, max(lower, need + band.high))
    return ColdStartDecision(
        state=STATE_AUTO,
        solar_min=review.solar_min,
        solar_max=review.solar_max,
        need_l=need,
        lower_l=lower,
        upper_l=upper,
        urgency=dryness_index(27 * (0.40 - candidate.moisture)),
        trial_rows=review.trial_rows,
        violations=review.violations,
        **base,
    )


def decide_cold_zones(live, past, *, spec, asset_limit):
    cold_zones = identify_cold_zones(live, past)
    live_by_zone = {}
    for row in live:
        live_by_zone.setdefault(row.zone, row)
    decisions = []
    for zone in cold_zones:
        decisions.append(
            decide(live_by_zone[zone], past, spec=spec, asset_limit=asset_limit)
        )
    return decisions
