from greenhouse.pipeline import run


def test_seed_reconciles_pumps_and_holds_unobserved_zones():
    result=run(31)
    assert len(result["stages"])==7
    assert 0 < result["metrics"]["已配水（升）"] <= 3100
    reasons={item["reason"] for item in result["rows"]}
    assert {"根区探头不足","遥测断档","需水工况未见"} <= reasons
    assert result["metrics"]["待查计量单"]>=2
    cold=next(stage for stage in result["stages"] if stage["title"]=="冷棚开班")
    cold_states={row["处置"] for row in cold["records"] if "处置" in row}
    assert {"借样放行","回放超限暂缓","光照域外人工"} <= cold_states
    # 挂起与降级的新棚不得产生自动配水量。
    held={row["棚区"] for row in cold["records"] if row.get("处置")!="借样放行" and "处置" in row}
    assert all(row["amount_l"]==0 for row in result["rows"] if row["zone"] in held)


def test_budget_refresh_keeps_held_stages_fixed():
    restricted, expanded=run(1),run(85)
    assert restricted["metrics"]["已配水（升）"] < expanded["metrics"]["已配水（升）"]
    assert restricted["audit_id"] != expanded["audit_id"]
    assert [x["records"] for x in restricted["stages"][:4]] == [x["records"] for x in expanded["stages"][:4]]
