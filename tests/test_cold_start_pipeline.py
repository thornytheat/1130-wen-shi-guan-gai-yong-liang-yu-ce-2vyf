"""冷棚开班在完整管道中的端到端约束。"""

from greenhouse.pipeline import run


COLD_ZONES = {"棚-13", "棚-14", "棚-15", "棚-16"}


def test_cold_zones_are_absent_from_seasoned_model_evidence():
    # 新棚记录只能出现在冷棚环节，不得进入常规蒸腾回归的拟合证据。
    result = run(40)
    regression = next(stage for stage in result["stages"] if stage["title"] == "蒸腾回归")
    fitted_zones = {
        row.get("棚区")
        for row in regression["records"]
        if isinstance(row, dict) and "棚区" in row
    }
    assert not (fitted_zones & COLD_ZONES)
    cold = next(stage for stage in result["stages"] if stage["title"] == "冷棚开班")
    assert {row["棚区"] for row in cold["records"] if "处置" in row} == COLD_ZONES


def test_held_and_downgraded_cold_zones_never_consume_water():
    result = run(70)
    cold_rows = {
        row["棚区"]: row
        for row in next(s for s in result["stages"] if s["title"] == "冷棚开班")["records"]
        if "处置" in row
    }
    blocked = {zone for zone, row in cold_rows.items() if row["处置"] != "借样放行"}
    drafted = {row["zone"]: row for row in result["rows"]}
    assert all(drafted[zone]["amount_l"] == 0 for zone in blocked)
    released = COLD_ZONES - blocked
    if released:
        zone = next(iter(released))
        assert drafted[zone]["reason"] == "已批准"
        assert drafted[zone]["amount_l"] > 0


def test_capacity_change_does_not_alter_cold_start_stage():
    # 冷棚判断只依赖历史与当天观测，与班次额度无关。
    narrow = run(5)
    broad = run(90)
    cold_narrow = next(s for s in narrow["stages"] if s["title"] == "冷棚开班")
    cold_broad = next(s for s in broad["stages"] if s["title"] == "冷棚开班")
    assert cold_narrow == cold_broad
