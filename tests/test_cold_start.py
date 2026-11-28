import pytest

from greenhouse.cold_start.analysis import (
    STATE_AUTO,
    STATE_FEW_DONORS,
    STATE_NO_DONOR,
    STATE_REPLAY_HELD,
    STATE_SOLAR_OUT,
    STATE_WEAK_CALIBRATION,
    decide,
    held_out_replay,
    identify_cold_zones,
)
from greenhouse.cold_start.contracts import ReplaySpec
from greenhouse.rootzone_history.analysis import RootVector


SPEC = ReplaySpec(
    candidates=(0.25, 1.0, 4.0),
    cutoff=24,
    days=6,
    calibration_days=5,
    alpha=0.10,
    exceed_tolerance=0.25,
    default_penalty=1.0,
    min_donor_zones=2,
)


def _water(solar, temp):
    return 300 + 6.0 * solar + 5.0 * temp - 66 + 62


def donor_history(crop="黄瓜", zones=("D1", "D2", "D3"), days=23, drift_zone=None, drift=500.0):
    """精确线性构造：默认回放越界率稳定在分位带期望水平；
    drift_zone 从第 15 天起持续高灌，模拟不可靠借样棚。"""
    rows = []
    for day in range(1, days + 1):
        for index, zone in enumerate(zones):
            solar = 12 + (day * 2 + index * 3) % 36
            temp = 20 + index
            extra = drift if zone == drift_zone and day >= 15 else 0.0
            rows.append(
                RootVector(
                    zone=zone,
                    day=day,
                    crop=crop,
                    moisture=0.31,
                    solar=solar,
                    temp=temp,
                    humidity=0.55,
                    water=_water(solar, temp) + extra,
                    probe_count=2,
                    published_day=day,
                )
            )
    return rows


def cold_zone(zone="NEW-1", crop="黄瓜", solar=30.0, moisture=0.31):
    return RootVector(
        zone=zone,
        day=24,
        crop=crop,
        moisture=moisture,
        solar=solar,
        temp=22,
        humidity=0.55,
        water=0.0,
        probe_count=2,
        published_day=24,
    )


def test_clean_replay_releases_borrowed_quota_with_band():
    decision = decide(cold_zone(), donor_history(), spec=SPEC, asset_limit=1800)
    assert decision.state == STATE_AUTO
    assert decision.auto_released is True
    assert decision.need_l > 0 and decision.lower_l <= decision.upper_l
    assert decision.upper_l <= 1800
    assert decision.donor_zones == ("D1", "D2", "D3")
    assert decision.trial_rows > 0
    review = held_out_replay(
        donor_history(), crop="黄瓜", held_out_zone="NEW-1", spec=SPEC
    )
    assert not review.excessive


def test_held_out_zone_never_enters_fitting_or_tuning():
    # 即便留出棚自身带极端记录，也不允许改变借样回放结果（样本泄漏防线）。
    from dataclasses import replace

    history = donor_history()
    leaked = replace(history[0], zone="NEW-1", water=99999.0)
    review_clean = held_out_replay(
        history, crop="黄瓜", held_out_zone="NEW-1", spec=SPEC
    )
    review_with_leak = held_out_replay(
        history + [leaked], crop="黄瓜", held_out_zone="NEW-1", spec=SPEC
    )
    assert review_clean == review_with_leak
    assert "NEW-1" not in review_clean.donor_zones


def test_actual_above_predicted_upper_holds_borrowing():
    # 借样棚 D3 在留出窗内持续高灌，越界率突破容忍度。
    history = donor_history(drift_zone="D3")
    review = held_out_replay(
        history, crop="黄瓜", held_out_zone="NEW-1", spec=SPEC
    )
    assert review.excessive
    decision = decide(cold_zone(), history, spec=SPEC, asset_limit=1800)
    assert decision.state == STATE_REPLAY_HELD
    assert decision.auto_released is False
    assert decision.need_l == 0 and decision.upper_l == 0
    violation = decision.violations[0].evidence()
    assert 18 <= violation["回放日"] <= 23 and violation["留出演练棚"] == "D3"
    assert violation["实灌（升）"] > violation["预测上界（升）"]


def test_sparse_exceedance_within_tolerance_still_releases():
    # 分位带本身允许约 10% 越界，干净构造的越界率低于容忍度，不触发暂缓。
    review = held_out_replay(
        donor_history(), crop="黄瓜", held_out_zone="NEW-1", spec=SPEC
    )
    assert review.violations and not review.excessive
    decision = decide(cold_zone(), donor_history(), spec=SPEC, asset_limit=1800)
    assert decision.state == STATE_AUTO


def test_solar_beyond_donor_range_downgrades_even_when_replay_clean():
    decision = decide(
        cold_zone(solar=88.0), donor_history(), spec=SPEC, asset_limit=1800
    )
    assert decision.state == STATE_SOLAR_OUT
    assert decision.auto_released is False
    assert decision.solar > decision.solar_max
    # 边界上恰好等于样本范围上界不算域外。
    at_edge = decide(
        cold_zone(solar=decision.solar_max),
        donor_history(),
        spec=SPEC,
        asset_limit=1800,
    )
    assert at_edge.state == STATE_AUTO


def test_replay_violation_takes_precedence_over_solar_out_of_range():
    history = donor_history(drift_zone="D3")
    decision = decide(cold_zone(solar=90.0), history, spec=SPEC, asset_limit=1800)
    assert decision.state == STATE_REPLAY_HELD
    assert decision.solar > decision.solar_max


def test_missing_same_crop_history_is_explicitly_unjudgeable():
    decision = decide(
        cold_zone(crop="番茄"),
        donor_history(crop="黄瓜"),
        spec=SPEC,
        asset_limit=1800,
    )
    assert decision.state == STATE_NO_DONOR
    assert decision.donor_rows == 0 and decision.solar_min is None


def test_single_donor_zone_is_below_holdout_threshold():
    history = donor_history(zones=("ONLY",))
    decision = decide(cold_zone(), history, spec=SPEC, asset_limit=1800)
    assert decision.state == STATE_FEW_DONORS


def test_too_short_calibration_window_keeps_decision_manual():
    short_history = donor_history(days=8)
    review = held_out_replay(
        short_history, crop="黄瓜", held_out_zone="NEW-1", spec=SPEC
    )
    assert review is not None and review.conclusive is False
    decision = decide(cold_zone(), short_history, spec=SPEC, asset_limit=1800)
    assert decision.state == STATE_WEAK_CALIBRATION


def test_identify_cold_zones_only_matches_zones_without_past():
    live = [cold_zone("NEW-9"), cold_zone("OLD-1", solar=20)]
    past = donor_history(zones=("OLD-1",), days=5)
    assert identify_cold_zones(live, past) == ["NEW-9"]


def test_replay_spec_rejects_invalid_windows():
    with pytest.raises(ValueError, match="WINDOW_ORDER"):
        ReplaySpec.parse(
            {
                "candidates": [1.0],
                "cutoff": 24,
                "days": 3,
                "calibration_days": 3,
                "alpha": 0.10,
                "exceed_tolerance": 0.25,
                "default_penalty": 1.0,
                "min_donor_zones": 2,
            }
        )
    with pytest.raises(ValueError, match="LIST_REQUIRED"):
        ReplaySpec.parse(
            {
                "candidates": [],
                "cutoff": 24,
                "days": 6,
                "calibration_days": 5,
                "alpha": 0.10,
                "exceed_tolerance": 0.25,
                "default_penalty": 1.0,
                "min_donor_zones": 2,
            }
        )
    parsed = ReplaySpec.parse({**SPEC.evidence()})
    assert parsed == SPEC
