"""Tests for pipeline hardening: Stage 3 valuation_core enforcement, 1C retention,
SEC XBRL pretax/debt dedup, yfinance peer P/FCF fallback, and exogenous growth in Route A.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from stock_agent.config import Settings, load_settings
from stock_agent.data.market import _extract_peer_fcf, compute_peer_medians
from stock_agent.data.sec_edgar import METRIC_TAGS, SECEdgarClient
from stock_agent.data.web_search import filter_blind_search_results, simplify_search_query
from stock_agent.engine.valuation_core import (
    BridgeItems,
    PaidDividend,
    RouteAConfig,
    ScenarioParamsA,
    run_route_a,
)
from stock_agent.tools.toolkit import StageToolkit


@pytest.mark.asyncio
async def test_stage3_enforces_run_route_a_call_and_facts_json(tmp_path: Path) -> None:
    (tmp_path / "02_assumptions.md").write_text(
        "STATUS: OK\n估值路线：A 标准（测试公司）\n", encoding="utf-8"
    )
    settings = Settings()
    tk = StageToolkit("3", "MCD", tmp_path, settings)

    # 1. Importing valuation_core without calling run_route_a (the exact MCD bug) -> REJECTED
    handcoded_cheat = (
        "from stock_agent.engine.valuation_core import run_route_a\n"
        "print('handcoded custom model')\n"
    )
    r1 = json.loads(await tk.execute("write_and_run_model", {"code": handcoded_cheat}))
    assert r1["exit_code"] == 1
    assert "POLICY_VIOLATION" in r1["error"]
    assert tk.python_executed_ok is False

    # 2. Dead-code call that never emits 03_facts.json -> REJECTED
    dead_code = (
        "from stock_agent.engine.valuation_core import run_route_a\n"
        "if False:\n"
        "    run_route_a(None)\n"
        "print('skipped')\n"
    )
    r2 = json.loads(await tk.execute("write_and_run_model", {"code": dead_code}))
    assert r2["exit_code"] == 1
    assert "03_facts.json" in r2["error"]
    assert tk.python_executed_ok is False

    # 3. Genuine Route A execution using valuation_core -> SUCCEEDS & emits 03_facts.json
    real_code = """
from datetime import date
from stock_agent.engine.valuation_core import (
    BridgeItems, RouteAConfig, ScenarioParamsA, format_route_a_markdown, run_route_a
)
p = ScenarioParamsA(
    name="基准", g1=0.05, g2=0.03, ri1=0.20, ri2=0.15, roiic1=0.25, roiic2=0.20, roiic_term=0.20,
    tax_rate=0.21, payout_ratio=0.50, sbc_dilution_rate=0.002, marginal_debt_rate=0.055,
    target_debt_to_ebit=1.5, ke=0.085, wacc=0.078, g_term=0.025, exit_pe=20.0,
)
pb = ScenarioParamsA(**{**p.__dict__, "name": "悲观", "g1": 0.03, "g2": 0.02, "exit_pe": 17.0})
pu = ScenarioParamsA(**{**p.__dict__, "name": "乐观", "g1": 0.07, "g2": 0.04, "exit_pe": 23.0})
cfg = RouteAConfig(
    company="TestCo", ticker="TEST", currency="USD",
    start_date=date(2026, 9, 30), price_date=date(2026, 12, 24),
    current_price=100.0, ebit0=1000.0, ni0=700.0, pretax0=890.0, shares0=100.0,
    bridge=BridgeItems(cash_and_marketable=500.0, total_debt=1000.0),
    scenarios={"悲观": pb, "基准": p, "乐观": pu},
)
res = run_route_a(cfg)
print(format_route_a_markdown(res))
"""
    r3 = json.loads(await tk.execute("write_and_run_model", {"code": real_code}))
    assert r3["exit_code"] == 0, r3
    assert tk.python_executed_ok is True
    assert (tmp_path / "03_facts.json").exists()
    facts = json.loads((tmp_path / "03_facts.json").read_text(encoding="utf-8"))
    assert facts["all_passed"] is True


@pytest.mark.asyncio
async def test_stage1c_retention_guard_catches_dropped_shareholder_columns(tmp_path: Path) -> None:
    (tmp_path / "01b_history.md").write_text(
        "STATUS: PARTIAL\n"
        "|FY|营收|净利|期末股本|回购额|现金分红|DPS|\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        "|2025|26,885|8,563|710.6|2,056|5,115|7.17|\n\n"
        "|CAGR|3年|5年|10年|\n"
        "|---|---:|---:|---:|\n"
        "|每股分红/年均净股本缩减率|8.3%/-1.0%|7.3%/-1.0%|7.6%/-2.4%|\n",
        encoding="utf-8",
    )
    settings = Settings()
    tk = StageToolkit("1c", "MCD", tmp_path, settings)

    # Dropping columns from tables (even if mentioned in prose!) -> REJECTED
    bad_merged = (
        "STATUS: PARTIAL\n"
        "|FY|营收|净利|\n|---|---:|---:|\n|2025|26,885|8,563|\n"
        "注：DPS及净股本缩减率作为非核心不纳入。\n"
    )
    r_bad = json.loads(
        await tk.execute("write_stage_artifact", {"filename": "01_data.md", "content": bad_merged})
    )
    assert "error" in r_bad
    assert "REJECTED" in r_bad["error"]
    assert "期末股本" in r_bad["error"]
    assert "现金分红" in r_bad["error"]
    assert not (tmp_path / "01_data.md").exists()

    # Preserving all shareholder-return columns in Markdown tables -> ACCEPTED
    good_merged = (
        "STATUS: PARTIAL\n"
        "|FY|营收|净利|期末股本|回购金额|现金分红|每股分红(DPS)|\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        "|2025|26,885|8,563|710.6|2,056|5,115|7.17|\n\n"
        "|指标|3年|5年|10年|\n|---|---:|---:|---:|\n"
        "|年均净股本缩减率|-1.0%|-1.0%|-2.4%|\n"
    )
    r_good = json.loads(
        await tk.execute("write_stage_artifact", {"filename": "01_data.md", "content": good_merged})
    )
    assert r_good["ok"] is True
    assert (tmp_path / "01_data.md").exists()


@pytest.mark.asyncio
async def test_sec_edgar_pretax_no_domestic_and_debt_dedup(tmp_path: Path) -> None:
    # Ensure domestic-only pretax tag is removed from schema
    _, pretax_tags, _ = METRIC_TAGS["pretax_income"]
    assert "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic" not in pretax_tags

    # Synthetic debt dedup check: when LongTermDebt (total incl. current) + LongTermDebtCurrent both exist
    from stock_agent.data.sec_edgar import CompanyInfo

    sec_dummy = SECEdgarClient("TestAgent/1.0 test@example.com", tmp_path)
    compact_synthetic = sec_dummy._format_compact_facts(
        info=CompanyInfo(ticker="SYN", cik="0000000001", cik_int=1, name="Synthetic Corp"),
        selected_metrics=["interest_expense", "long_term_debt", "short_term_debt"],
        annual_out={
            "interest_expense": [{"end": "2025-12-31", "val": 1_582e6, "form": "10-K", "filed": "2026-02-20", "accession_number": "1", "tag": "InterestExpense"}],
            "long_term_debt": [{"end": "2025-12-31", "val": 39_973e6, "form": "10-K", "filed": "2026-02-20", "accession_number": "1", "tag": "LongTermDebt"}],
            "short_term_debt": [{"end": "2025-12-31", "val": 725e6, "form": "10-K", "filed": "2026-02-20", "accession_number": "1", "tag": "LongTermDebtCurrent"}],
        },
        quarterly_out={},
        dei_shares=[],
        tag_used={},
        years=5,
    )
    syn_ratio = compact_synthetic["derived_ratios_table_md"]
    assert "39,973.0" in syn_ratio
    assert "40,698.0" not in syn_ratio
    assert "3.96%" in syn_ratio

    s = load_settings()
    mcd_facts = s.library_dir / "MCD" / "sec" / "facts_0000063908.json"
    if not mcd_facts.exists() and not (s.cache_dir / "edgar" / "facts_0000063908.json").exists():
        pytest.skip("Local cached MCD SEC facts not present")

    sec = SECEdgarClient(s.sec_user_agent, s.cache_dir, library_dir=s.library_dir)
    res = await sec.get_financial_facts("MCD", years=5, include_quarterly=False, compact=True)
    ann_md = res["annual_table_md"]
    ratio_md = res["derived_ratios_table_md"]

    # MCD FY2025 consolidated pretax income synthesized from Domestic (3,291) + Foreign (7,606) = 10,897.0
    pretax_line = [ln for ln in ann_md.splitlines() if ln.startswith("| pretax_income |")][0]
    assert "10,897.0" in pretax_line
    assert "3,291.0" not in pretax_line
    assert "total_debt_dedup_USDm" in ratio_md


def test_market_peer_fcf_fallback_and_sample_size_guard() -> None:
    class DummyTicker:
        def __init__(self) -> None:
            self.quarterly_cashflow = pd.DataFrame(
                {
                    "2026-09-30": [20_000.0, -5_000.0],
                    "2026-06-30": [18_000.0, -4_500.0],
                    "2026-03-31": [17_000.0, -4_000.0],
                    "2025-12-31": [19_000.0, -4_500.0],
                },
                index=["Operating Cash Flow", "Capital Expenditure"],
            )
            self.cashflow = pd.DataFrame()

    fcf, src = _extract_peer_fcf(DummyTicker(), {"freeCashflow": None})
    assert fcf == pytest.approx(56_000.0)
    assert src == "quarterly_cashflow.OCF-CapEx"

    peers = [
        {"ticker": "ORCL", "forward_pe": 28.0, "p_fcf": None, "beta": 1.1},
        {"ticker": "GOOGL", "forward_pe": 22.0, "p_fcf": None, "beta": 1.05},
        {"ticker": "AMZN", "forward_pe": 32.0, "p_fcf": None, "beta": 1.2},
        {"ticker": "ADBE", "forward_pe": 24.0, "p_fcf": None, "beta": 1.3},
        {"ticker": "CRM", "forward_pe": 25.0, "p_fcf": 7.3, "beta": 1.15},
    ]
    meds = compute_peer_medians(peers, min_reliable_samples=3)
    assert meds["forward_pe"]["reliable"] is True
    assert meds["forward_pe"]["median"] == 25.0
    assert meds["p_fcf"]["valid_count"] == 1
    assert meds["p_fcf"]["reliable"] is False
    assert "warning" in meds["p_fcf"]


def test_route_a_exogenous_growth_center_cell_and_reverse_dcf() -> None:
    def _make_cfg(exog1: float, exog2: float) -> RouteAConfig:
        base = ScenarioParamsA(
            name="基准", g1=0.055, g2=0.035, ri1=0.12, ri2=0.10,
            roiic1=0.25, roiic2=0.20, roiic_term=0.22,
            tax_rate=0.22, payout_ratio=0.60, sbc_dilution_rate=0.003,
            existing_debt_rate=0.0396, marginal_debt_rate=0.06,
            target_debt_to_ebit=2.5, ke=0.078, wacc=0.074, g_term=0.025, exit_pe=22.0,
            exog_growth1=exog1, exog_growth2=exog2,
        )
        bear = ScenarioParamsA(
            **{**base.__dict__, "name": "悲观", "g1": 0.03, "g2": 0.02, "ri1": 0.10, "ri2": 0.08, "exit_pe": 18.0}
        )
        bull = ScenarioParamsA(
            **{**base.__dict__, "name": "乐观", "g1": 0.07, "g2": 0.045, "ri1": 0.14, "ri2": 0.12, "exit_pe": 25.0}
        )
        return RouteAConfig(
            company="McDonald's", ticker="MCD", currency="USD",
            start_date=date(2026, 9, 30), price_date=date(2026, 12, 24),
            current_price=287.03, ebit0=13279.0, ni0=9178.0, pretax0=11423.0, shares0=711.8,
            bridge=BridgeItems(cash_and_marketable=1193.0, total_debt=39820.0),
            paid_dividends=[PaidDividend(amount_per_share=1.93, pay_date=date(2026, 12, 15))],
            scenarios={"悲观": bear, "基准": base, "乐观": bull},
        )

    res_exog = run_route_a(_make_cfg(exog1=0.025, exog2=0.015))
    res_plain = run_route_a(_make_cfg(exog1=0.0, exog2=0.0))

    assert res_exog["all_passed"] is True
    base_ps = res_exog["scenarios"]["基准"]["dcf"]["per_share"]
    # Sensitivity center cell [2][2] matches base DCF exactly when g1 == ri1*roiic1 + exog_growth1
    center_ps = res_exog["sensitivity"]["wacc_x_g1"][2][2]
    assert abs(center_ps - base_ps) < 1e-6
    # Higher g1 (+1%) increases value
    assert res_exog["sensitivity"]["wacc_x_g1"][2][3] > center_ps
    # Reverse DCF converges accurately
    assert res_exog["reverse_g"] is not None
    assert abs(res_exog["reverse_check_ps"] - 287.03) < 0.01
    # Accounting for non-reinvestment franchisee growth yields lower implied g than forcing 100% CapEx funding
    assert res_exog["reverse_g"] < res_plain["reverse_g"]


@pytest.mark.asyncio
async def test_stage1c_retention_guard_preserves_1a_segment_tables(tmp_path: Path) -> None:
    (tmp_path / "01a_core.md").write_text(
        "STATUS: OK\n"
        "## 1. 公司画像\n"
        "|分部|FY24收入|FY25收入|FY26收入|收入占比|营业利润率|\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "|智能云|96,000|115,000|137,791|41.5%|41.3%|\n\n"
        "|产品/服务|FY24|FY25|FY26|\n"
        "|---|---:|---:|---:|\n"
        "|服务器与云服务|80,000|98,000|120,000|\n",
        encoding="utf-8",
    )
    settings = Settings()
    tk = StageToolkit("1c", "MSFT", tmp_path, settings)

    # Collapsing segment & product tables into a 1-line summary -> REJECTED
    collapsed = (
        "STATUS: OK\n"
        "|分部FY26|智能云 137,791/56,972|\n"
    )
    r_bad = json.loads(
        await tk.execute("write_stage_artifact", {"filename": "01_data.md", "content": collapsed})
    )
    assert "error" in r_bad
    assert "分部业绩表" in r_bad["error"]
    assert "细分产品/服务收入表" in r_bad["error"]

    # Preserving both tables -> ACCEPTED
    preserved = (
        "STATUS: OK\n"
        "|分部|FY24收入|FY25收入|FY26收入|收入占比|营业利润率|\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "|智能云|96,000|115,000|137,791|41.5%|41.3%|\n\n"
        "|产品/服务|FY24|FY25|FY26|\n"
        "|---|---:|---:|---:|\n"
        "|服务器与云服务|80,000|98,000|120,000|\n"
    )
    r_ok = json.loads(
        await tk.execute("write_stage_artifact", {"filename": "01_data.md", "content": preserved})
    )
    assert r_ok["ok"] is True


def test_route_a_cash_interest_income_improves_net_cash_irr_with_exact_identity() -> None:
    def _cfg(cash_yield: float) -> RouteAConfig:
        base = ScenarioParamsA(
            name="基准", g1=0.125, g2=0.075, ri1=0.28, ri2=0.22,
            roiic1=0.32, roiic2=0.28, roiic_term=0.25,
            tax_rate=0.19, payout_ratio=0.10, sbc_dilution_rate=0.005,
            existing_debt_rate=0.0244, marginal_debt_rate=0.058,
            target_debt_to_ebit=0.60, ke=0.103, wacc=0.100, g_term=0.035, exit_pe=21.0,
            cash_interest_rate=cash_yield,
        )
        bear = ScenarioParamsA(**{**base.__dict__, "name": "悲观", "g1": 0.08, "g2": 0.05, "g_term": 0.03, "exit_pe": 18.0})
        bull = ScenarioParamsA(**{**base.__dict__, "name": "乐观", "g1": 0.16, "g2": 0.10, "g_term": 0.04, "exit_pe": 24.0})
        return RouteAConfig(
            company="Alphabet", ticker="GOOG", currency="USD",
            start_date=date(2026, 9, 30), price_date=date(2026, 12, 28),
            current_price=285.76, ebit0=156_976.0, ni0=133_323.0, pretax0=162_705.0, shares0=12_294.0,
            bridge=BridgeItems(
                cash_and_marketable=265_098.0,
                total_debt=129_823.0,
                preferred_stock=18_023.0,
                non_operating_assets=128_169.0,
                excess_cash_available=135_275.0,
            ),
            scenarios={"悲观": bear, "基准": base, "乐观": bull},
        )

    res_with = run_route_a(_cfg(0.038))
    res_zero = run_route_a(_cfg(0.0))

    assert res_with["all_passed"] is True
    # DCF intrinsic value must be identical (cash interest does NOT double-count into FCFF)
    assert abs(res_with["scenarios"]["基准"]["dcf"]["per_share"] - res_zero["scenarios"]["基准"]["dcf"]["per_share"]) < 1e-9
    # Year 1 cash interest income accurately reflects $265,098m * 3.8%
    y1_inc = res_with["scenarios"]["基准"]["sh"]["rows"][0]["interest_income"]
    assert abs(y1_inc - 265_098.0 * 0.038) < 1e-3
    # Shareholder return IRR improves realistically when cash earns interest (~+40 bps/yr on GOOG)
    assert res_with["scenarios"]["基准"]["sh"]["irr"] > res_zero["scenarios"]["基准"]["sh"]["irr"] + 0.003


@pytest.mark.asyncio
async def test_stage2_segment_rollup_guard_enforces_table_for_multi_segment(tmp_path: Path) -> None:
    (tmp_path / "01_data.md").write_text(
        "STATUS: OK\n标签：多元业务、净现金\n"
        "|分部名称|收入|收入占比|营业利润率|\n|---|---:|---:|---:|\n"
        "|Google Services|376,341|79.9%|42.4%|\n|Google Cloud|93,169|19.8%|34.2%|\n",
        encoding="utf-8",
    )
    tk = StageToolkit("2", "GOOG", tmp_path, Settings())

    # Skipping segment roll-up table -> REJECTED
    no_rollup = (
        "STATUS: OK\n估值路线：A 标准\n"
        "|参数|悲观|基准|乐观|\n|---|---:|---:|---:|\n|前5年EBIT增长|6%|10%|14%|\n"
    )
    r_bad = json.loads(
        await tk.execute("write_stage_artifact", {"filename": "02_assumptions.md", "content": no_rollup})
    )
    assert "error" in r_bad
    assert "B0" in r_bad["error"]

    # Including bottom-up segment roll-up table -> ACCEPTED
    with_rollup = (
        "STATUS: OK\n估值路线：A 标准\n"
        "## B0. 分部增长与营业利润汇总（基准情景）\n"
        "|分部|起点TTM收入|前5年收入CAGR|第5年预测收入|第5年营业利润率|第5年预测EBIT|\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "|Google Services|376,341|8.5%|565,889|42.0%|237,673|\n"
        "|Google Cloud|93,169|22.0%|251,809|35.0%|88,133|\n"
        "|汇总|471,098|11.7%|819,233|35.0%|286,731|\n"
    )
    r_ok = json.loads(
        await tk.execute("write_stage_artifact", {"filename": "02_assumptions.md", "content": with_rollup})
    )
    assert r_ok["ok"] is True


def test_web_search_query_simplification_and_blind_result_scrubbing() -> None:
    verbose = 'What is the latest "Alphabet Q3 2026" earnings call CapEx guidance and Google Cloud backlog growth?'
    simple = simplify_search_query(verbose, max_terms=8)
    assert len(simple.split()) <= 8
    assert "Alphabet" in simple and "CapEx" in simple

    raw_results = [
        {"title": "Alphabet Q3 CapEx guidance raised to $90B", "url": "https://a", "snippet": "Cloud backlog surged 45%"},
        {"title": "GOOG stock price jumps to $290 as analyst raises price target", "url": "https://b", "snippet": "Shares trading at $290"},
        {"title": "谷歌市值突破3.5万亿，市盈率19倍", "url": "https://c", "snippet": "当前股价大涨"},
    ]
    safe = filter_blind_search_results(raw_results, forbid_price_for_ticker="GOOG")
    assert len(safe) == 1
    assert "CapEx guidance" in safe[0]["title"]


def test_provenance_builder_generates_exact_formulas_from_03_facts(tmp_path: Path) -> None:
    from stock_agent.engine.provenance import build_artifact_provenance, build_route_a_provenance

    facts = {
        "route": "A",
        "company": "Alphabet Inc.",
        "ticker": "GOOG",
        "currency": "USD",
        "start_date": "2026-09-30",
        "price_date": "2026-12-28",
        "s": 0.243836,
        "current_price": 285.76,
        "shares0": 12324.0,
        "ebit0": 159076.0,
        "base_scenario_key": "基准",
        "bridge": {
            "cash_and_marketable": 265098.0,
            "total_debt": 129823.0,
            "net_debt_total": -135275.0,
            "non_operating_assets": 135230.0,
        },
        "scenarios": {
            "基准": {
                "per_share": 297.74,
                "current_mos": 0.0402,
                "pv_fcff": 1211092.4,
                "pv_tv": 2102939.0,
                "tv_share": 0.6346,
                "ev": 3314031.4,
                "eq_val": 3669343.6,
                "irr": 0.1418,
                "term_price": 995.87,
                "eps10": 41.49,
                "cum_dps": 26.03,
                "net_share_shrink_end": 0.0297,
                "wacc": 0.101,
                "ke": 0.104,
                "g_term": 0.038,
                "exit_pe": 24.0,
            }
        },
        "buy_prices": {
            "mos_prices": {"20%": 238.19, "30%": 208.42, "40%": 178.64},
            "return_prices": {"10%": 408.31, "12%": 343.63, "15%": 267.01},
            "buy_cap": 208.42,
            "target_return_pct": 10.0,
            "margin_of_safety_pct": 30.0,
        },
        "reverse_g": 0.1149,
    }
    entries = build_route_a_provenance(facts)
    by_id = {e["id"]: e for e in entries}

    assert "buy_cap" in by_id
    assert "$208.42" in by_id["buy_cap"]["tokens"]
    assert "min(" in by_id["buy_cap"]["formula"]
    assert "dcf_ps_基准" in by_id
    assert "$297.74" in by_id["dcf_ps_基准"]["tokens"]
    assert "1,211,092.4" in by_id["dcf_ps_基准"]["formula"]
    assert "irr_基准" in by_id
    assert "14.18%" in by_id["irr_基准"]["tokens"]
    assert "ret_price_10%" in by_id
    assert "$408.31" in by_id["ret_price_10%"]["tokens"]
    assert "reverse_g" in by_id
    assert "11.49%" in by_id["reverse_g"]["tokens"]
    assert by_id["current_price"]["url"] == "https://finance.yahoo.com/quote/GOOG"

    # Verify build_artifact_provenance scopes entries properly per artifact
    (tmp_path / "03_facts.json").write_text(json.dumps(facts), encoding="utf-8")
    p_report = build_artifact_provenance(tmp_path, "04_report.md")
    assert len(p_report["auto_entries"]) >= len(entries)
    p_mkt = build_artifact_provenance(tmp_path, "01_market.md")
    assert [e["id"] for e in p_mkt["auto_entries"]] == ["current_price"]


def test_v2_xbrl_and_yearly_sensitivity_provenance(tmp_path: Path) -> None:
    from stock_agent.engine.provenance import (
        build_artifact_provenance,
        build_xbrl_cell_provenance,
        build_yearly_and_sensitivity_provenance,
    )

    # 1. Test offline XBRL cell provenance on synthetic cache
    edgar_dir = tmp_path / "cache" / "edgar"
    edgar_dir.mkdir(parents=True)
    (edgar_dir / "company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 1652044, "ticker": "GOOG", "title": "Alphabet Inc."}}),
        encoding="utf-8",
    )
    (edgar_dir / "submissions_0001652044.json").write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "accessionNumber": ["0001652044-26-000018"],
                        "primaryDocument": ["goog-20251231.htm"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (edgar_dir / "facts_0001652044.json").write_text(
        json.dumps(
            {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "start": "2025-01-01",
                                        "end": "2025-12-31",
                                        "val": 402_836_000_000,
                                        "form": "10-K",
                                        "filed": "2026-02-05",
                                        "accn": "0001652044-26-000018",
                                    }
                                ]
                            }
                        },
                        "NetCashProvidedByUsedInOperatingActivities": {
                            "units": {
                                "USD": [
                                    {
                                        "start": "2025-01-01",
                                        "end": "2025-12-31",
                                        "val": 164_713_000_000,
                                        "form": "10-K",
                                        "filed": "2026-02-05",
                                        "accn": "0001652044-26-000018",
                                    }
                                ]
                            }
                        },
                        "PaymentsToAcquirePropertyPlantAndEquipment": {
                            "units": {
                                "USD": [
                                    {
                                        "start": "2025-01-01",
                                        "end": "2025-12-31",
                                        "val": 91_447_000_000,
                                        "form": "10-K",
                                        "filed": "2026-02-05",
                                        "accn": "0001652044-26-000018",
                                    }
                                ]
                            }
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    xcells = build_xbrl_cell_provenance("GOOG", tmp_path / "cache")
    assert "revenue|2025" in xcells
    assert xcells["revenue|2025"]["kind"] == "fact"
    assert "goog-20251231.htm" in xcells["revenue|2025"]["url"]
    assert "fcf|2025" in xcells
    assert xcells["fcf|2025"]["kind"] == "calc"
    assert "73,266.0" in xcells["fcf|2025"]["formula"]

    # 2. Test structured yearly + sensitivity provenance from run_route_a export
    base = ScenarioParamsA(
        name="基准", g1=0.12, g2=0.07, ri1=0.30, ri2=0.22,
        roiic1=0.30, roiic2=0.27, roiic_term=0.25,
        tax_rate=0.19, payout_ratio=0.10, sbc_dilution_rate=0.005,
        existing_debt_rate=0.0244, marginal_debt_rate=0.058,
        target_debt_to_ebit=0.60, ke=0.104, wacc=0.101, g_term=0.038, exit_pe=24.0,
    )
    bear = ScenarioParamsA(**{**base.__dict__, "name": "悲观", "g1": 0.08, "g2": 0.05, "g_term": 0.025, "exit_pe": 18.0})
    bull = ScenarioParamsA(**{**base.__dict__, "name": "乐观", "g1": 0.16, "g2": 0.10, "g_term": 0.04, "exit_pe": 28.0})
    cfg = RouteAConfig(
        company="Alphabet", ticker="GOOG", currency="USD",
        start_date=date(2026, 9, 30), price_date=date(2026, 12, 28),
        current_price=285.76, ebit0=159_076.0, ni0=135_000.0, pretax0=165_000.0, shares0=12_324.0,
        bridge=BridgeItems(cash_and_marketable=265_098.0, total_debt=129_823.0, non_operating_assets=135_230.0),
        scenarios={"悲观": bear, "基准": base, "乐观": bull},
    )
    from stock_agent.engine.valuation_core import export_route_a_facts

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(json.dumps({"ticker": "GOOG"}), encoding="utf-8")
    res = run_route_a(cfg)
    facts_payload = export_route_a_facts(res, run_dir / "03_facts.json")
    assert len(facts_payload["base_yearly_rows"]) == 10
    assert len(facts_payload["sensitivity"]["wacc_x_g1"]) == 5

    ycells, scells = build_yearly_and_sensitivity_provenance(facts_payload, run_dir)
    assert "1|ni" in ycells and "10|eps" in ycells and "5|dcf" in ycells
    assert len(scells) >= 20

    full_prov = build_artifact_provenance(run_dir, "04_report.md", cache_dir=tmp_path / "cache")
    assert "revenue|2025" in full_prov["xbrl_cells"]
    assert "10|eps" in full_prov["yearly_cells"]
    assert len(full_prov["sens_cells"]) >= 20

    # 3. Verify 02_assumptions.md parsing & no 20.0% collision from 19.95% IRR
    (run_dir / "02_assumptions.md").write_text(
        "STATUS: OK\n"
        "## B0. 分部增长与营业利润汇总（基准情景）\n"
        "|分部|起点TTM收入|前5年收入CAGR|第5年预测收入|第5年营业利润率|第5年预测EBIT|\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "|Google Cloud|93,169|22.0%|251,809|35.0%|88,133|\n\n"
        "## B. 参数表\n"
        "|参数|历史参考|悲观|基准|乐观|推导依据|\n"
        "|---|---|---:|---:|---:|---|\n"
        "|前5年营业利润增长率|Cloud增35.8%|9.0%|15.5%|20.0%|由B0分部加总反推|\n"
        "|有效税率|TTM 18.1%|16.5%|18.0%|20.0%|接近TTM中性取值|\n"
        "|WACC / Ke|Rf 5.04%, ERP 4.62%|9.9%/10.2%|10.1%/10.4%|10.3%/10.6%|CAPM 4%目标债权|\n",
        encoding="utf-8",
    )
    full_prov2 = build_artifact_provenance(run_dir, "04_report.md", cache_dir=tmp_path / "cache")
    amap = full_prov2["assumptions_map"]
    assert "ebit_growth" in amap and "Google Cloud" in amap["ebit_growth"]["b0_summary"]
    assert "tax_rate" in amap and amap["tax_rate"]["base"] == "18.0%"
    assert "wacc_ke" in amap and "CAPM" in amap["wacc_ke"]["rationale"]
    # Confirm IRR 19.95% does NOT generate a colliding 20.0% token
    for e in full_prov2["auto_entries"]:
        if e["id"].startswith("irr_"):
            assert "20.0%" not in e["tokens"]
    # Confirm prose-level Stage 2 assumptions (15.5%, WACC 10.1%, g_term 3.8%, 24.0x) are available for Section 6 hover
    prose_by_id = {e["id"]: e for e in full_prov2["auto_entries"]}
    assert "assump_prose_g1" in prose_by_id and "15.5%" in prose_by_id["assump_prose_g1"]["tokens"]
    assert "Google Cloud" in prose_by_id["assump_prose_g1"]["formula"]
    assert "assump_prose_wacc" in prose_by_id and "10.1%" in prose_by_id["assump_prose_wacc"]["tokens"]
    assert "assump_prose_exit_pe" in prose_by_id and "24.0x" in prose_by_id["assump_prose_exit_pe"]["tokens"]


def test_metrics_ledger_builds_all_core_metrics_and_markdown(tmp_path: Path) -> None:
    from stock_agent.engine.metrics_ledger import build_metrics_ledger, render_metrics_ledger_markdown

    run_dir = tmp_path / "20261230_GOOG"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(
        json.dumps({"company": "Google", "ticker": "GOOG"}), encoding="utf-8"
    )
    (run_dir / "02_assumptions.md").write_text(
        "STATUS: OK\n"
        "## B0. 分部增长与营业利润汇总\n"
        "|分部|起点TTM收入|前5年收入CAGR|第5年预测收入|第5年营业利润率|第5年预测EBIT|\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "|Google Cloud|93,169|25.0%|284,286|38.0%|108,029|\n\n"
        "## B. 参数表\n"
        "|参数|历史参考|悲观|基准|乐观|推导依据|\n"
        "|---|---|---:|---:|---:|---|\n"
        "|前5年营业利润增长率|分部表|9.0%|15.5%|20.0%|B0分部加总|\n"
        "|后5年营业利润增长率|成熟收敛|5.0%|8.0%|11.0%|Cloud收敛|\n"
        "|前5年再投资率|69.2%|32%|30%|28%|数据中心投入|\n"
        "|后5年再投资率|同上|25%|20%|18%|利用率提升|\n"
        "|ROIIC（前5年/后5年/永续）|ROIC 37%|15%/12%/15%|30%/28%/25%|40%/40%/30%|护城河支持|\n",
        encoding="utf-8",
    )
    (run_dir / "03_facts.json").write_text(
        json.dumps(
            {
                "currency": "USD",
                "ticker": "GOOG",
                "start_date": "2026-09-30",
                "price_date": "2026-12-28",
                "s": 0.2438,
                "current_price": 285.76,
                "shares0": 12324.0,
                "ebit0": 159076.0,
                "base_scenario_key": "基准",
                "bridge": {"cash_and_marketable": 265098.0, "total_debt": 129823.0, "net_debt_total": -135275.0, "non_operating_assets": 135230.0, "equity_adjustment": 270505.0},
                "scenarios": {
                    "悲观": {"per_share": 178.10, "wacc": 0.103, "ke": 0.106, "g_term": 0.025, "exit_pe": 18.0, "irr": 0.0607, "tv_share": 0.548, "current_mos": -0.604, "ev": 1873833.0, "eq_val": 2194947.0, "net_share_shrink_end": 0.032},
                    "基准": {"per_share": 297.74, "wacc": 0.101, "ke": 0.104, "g_term": 0.038, "exit_pe": 24.0, "irr": 0.1418, "tv_share": 0.635, "current_mos": 0.040, "ev": 3314031.4, "eq_val": 3669343.6, "eps10": 41.49, "term_price": 995.87, "cum_dps": 26.03, "net_share_shrink_end": 0.0297},
                    "乐观": {"per_share": 427.81, "wacc": 0.099, "ke": 0.102, "g_term": 0.040, "exit_pe": 28.0, "irr": 0.1995, "tv_share": 0.678, "current_mos": 0.332, "ev": 4881044.0, "eq_val": 5272287.0, "net_share_shrink_end": 0.0275},
                },
                "buy_prices": {
                    "mos_prices": {"20%": 238.19, "30%": 208.42, "40%": 178.64},
                    "return_prices": {"10%": 408.31, "12%": 343.63, "15%": 267.01},
                    "buy_cap": 208.42,
                    "target_return_pct": 10.0,
                    "margin_of_safety_pct": 30.0,
                },
                "reverse_g": 0.1149,
            }
        ),
        encoding="utf-8",
    )

    ledger = build_metrics_ledger(run_dir)
    by_id = {m["id"]: m for m in ledger["metrics"]}
    assert len(by_id) >= 24
    assert by_id["wacc"]["current_value"] == "10.10%"
    assert by_id["terminal_reinvestment"]["current_value"] == "15.2%"
    assert len(by_id["reinvestment_rate"]["timeline"]) == 4
    assert "Google Cloud" in by_id["ebit_growth"]["calculation"]
    assert by_id["buy_cap"]["current_value"] == "$208.42"

    md = render_metrics_ledger_markdown(ledger)
    assert "# Google（GOOG）估值金融指标查询表" in md
    assert "永续再投资率" in md
    assert "WACC" in md


def test_metrics_ledger_normalizes_legacy_raw_route_a_facts(tmp_path: Path):
    """Legacy runs where 03_model.py dumped raw run_route_a(cfg) must still populate all ledger metrics."""
    from stock_agent.engine.metrics_ledger import build_metrics_ledger

    run_dir = tmp_path / "run_legacy_msft"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(json.dumps({"ticker": "MSFT", "company": "Microsoft"}), encoding="utf-8")
    (run_dir / "03_facts.json").write_text(
        json.dumps(
            {
                "config": {
                    "company": "Microsoft",
                    "ticker": "MSFT",
                    "currency": "USD",
                    "start_date": "2026-09-30",
                    "price_date": "2026-12-28",
                    "current_price": 450.0,
                    "ebit0": 165000.0,
                    "ni0": 125000.0,
                    "shares0": 7446.0,
                    "base_scenario_key": "基准",
                    "target_return_pct": 10.0,
                    "margin_of_safety_pct": 30.0,
                    "bridge": {
                        "cash_and_marketable": 64509.0,
                        "total_debt": 106454.0,
                        "preferred_stock": 0.0,
                        "minority_interest": 0.0,
                        "other_debt_like": 0.0,
                        "non_operating_assets": 0.0,
                    },
                },
                "scenarios": {
                    "悲观": {
                        "params": {"wacc": 0.096, "ke": 0.10, "g_term": 0.03, "exit_pe": 20.0},
                        "dcf": {"ev": 2147367.4, "eq_val": 2154127.8, "per_share": 289.30, "pv_fcff": 900000.0, "pv_tv": 1247367.4, "tv_share": 0.581},
                        "sh": {"irr": 0.0727, "term_price": 800.0, "cum_dps": 40.0, "net_share_shrink_end": 0.01, "rows": [{"k": 10, "eps": 40.0}], "buy_prices_by_return": {"10.0": 400.0}},
                        "current_mos": -0.55,
                    },
                    "基准": {
                        "params": {"wacc": 0.096, "ke": 0.10, "g_term": 0.035, "exit_pe": 26.0},
                        "dcf": {"ev": 3481554.9, "eq_val": 3519233.3, "per_share": 472.63, "pv_fcff": 1200000.0, "pv_tv": 2281554.9, "tv_share": 0.655, "yearly": [{"k": 1, "pv": 79012.6}]},
                        "sh": {"irr": 0.1521, "term_price": 1700.0, "cum_dps": 60.0, "net_share_shrink_end": 0.015, "rows": [{"k": 1, "ebit": 187996.0, "ni": 148373.3, "core_cf": 82718.3, "eps": 20.06, "dps": 4.01}], "buy_prices_by_return": {"10.0": 716.15, "12.0": 604.27, "15.0": 471.59}},
                        "current_mos": 0.048,
                    },
                    "乐观": {
                        "params": {"wacc": 0.096, "ke": 0.10, "g_term": 0.04, "exit_pe": 30.0},
                        "dcf": {"ev": 4655827.4, "eq_val": 4720689.5, "per_share": 633.99, "pv_fcff": 1500000.0, "pv_tv": 3155827.4, "tv_share": 0.678},
                        "sh": {"irr": 0.2041, "term_price": 2500.0, "cum_dps": 80.0, "net_share_shrink_end": 0.02, "rows": [{"k": 10, "eps": 83.3}], "buy_prices_by_return": {"10.0": 1000.0}},
                        "current_mos": 0.29,
                    },
                },
                "mos_prices": {"20.0": 378.11, "30.0": 330.84, "40.0": 283.58},
                "buy_cap": 330.84,
                "reverse_g": 0.132,
            }
        ),
        encoding="utf-8",
    )

    ledger = build_metrics_ledger(run_dir)
    by_id = {m["id"]: m for m in ledger["metrics"]}
    assert by_id["equity_value"]["current_value"] == "$472.63/股"
    assert by_id["equity_value"]["scenarios"] == {"悲观": "$289.30", "基准": "$472.63", "乐观": "$633.99"}
    assert "2026-09-30 → 2026-12-28 = 0.2438 年" in by_id["equity_value"]["calculation"]
    assert by_id["wacc"]["current_value"] == "9.60%"
    assert by_id["buy_cap"]["current_value"] == "$330.84"
    assert by_id["irr"]["current_value"] == "15.21%"


def test_metrics_ledger_dag_acyclicity_recursive_assumptions_and_zero_branch_pruning(tmp_path: Path):
    """Verify Route A DAG solid edges are strictly acyclic, recursive assumption propagation works,
    inapplicable zero branches are pruned, and Option C detail tables attach to the 3 key leaves."""
    from stock_agent.engine.metrics_ledger import build_metrics_ledger, render_metrics_ledger_markdown

    run_dir = tmp_path / "run_dag_test"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(json.dumps({"ticker": "TEST", "company": "TestCorp"}), encoding="utf-8")
    (run_dir / "01_data.md").write_text(
        "# 4. 正常化表\n\n"
        "|项目|报告值|调整|正常化值|\n|---|---:|---:|---:|\n|营业利润|1000|+50|1050|\n\n"
        "# 5. 估值桥接表\n\n"
        "|项目|金额|处理|\n|---|---:|---|\n|有息负债|500|扣减|\n|现金|800|加回|\n\n"
        "# 7. 折现率输入\n\n"
        "|指标|数值|来源|\n|---|---|---|\n"
        "|美国10年国债|4.50%|FRED DGS10|\n"
        "|AAA优质公司债|5.20%|FRED AAA|\n"
        "|TEST原始Beta|1.10|Yahoo|\n"
        "|美国隐含ERP|4.60%|Damodaran|\n",
        encoding="utf-8",
    )
    (run_dir / "02_assumptions.md").write_text(
        "## B0. 分部增长与营业利润汇总\n\n"
        "|分部|起点EBIT|前5年增速|\n|---|---:|---:|\n|Core|1050|10.0%|\n\n"
        "## B. 参数表\n\n"
        "|参数|历史参考|悲观|基准|乐观|推导依据|\n|---|---|---|---|---|---|\n"
        "|前/后5年营业利润增长|10%|6% / 4%|10% / 6%|13% / 8%|核心稳健|\n"
        "|有效税率|20%|21%|20%|19%|中性|\n"
        "|前/后5年再投资率|30%|30% / 20%|25% / 15%|20% / 12%|高转换|\n"
        "|前/后5年及永续ROIIC|35%|20% / 18% / 15%|30% / 25% / 20%|38% / 32% / 25%|护城河|\n",
        encoding="utf-8",
    )
    # Zero exog_growth and zero cash_interest_rate -> both conditional branches must be pruned
    (run_dir / "03_facts.json").write_text(
        json.dumps(
            {
                "route": "A",
                "company": "TestCorp",
                "ticker": "TEST",
                "currency": "USD",
                "start_date": "2026-09-30",
                "price_date": "2026-12-28",
                "s": 0.2438,
                "current_price": 100.0,
                "shares0": 100.0,
                "ebit0": 1050.0,
                "ni0": 800.0,
                "base_scenario_key": "基准",
                "bridge": {"cash_and_marketable": 800.0, "total_debt": 500.0, "net_debt_total": -300.0, "non_operating_assets": 0.0, "equity_adjustment": 300.0},
                "scenarios": {
                    "基准": {
                        "per_share": 120.0, "current_mos": 0.167, "pv_fcff": 4500.0, "pv_tv": 7200.0,
                        "tv_share": 0.615, "ev": 11700.0, "eq_val": 12000.0, "irr": 0.125,
                        "term_price": 260.0, "eps10": 13.0, "cum_dps": 15.0, "net_share_shrink_end": 0.02,
                        "wacc": 0.092, "ke": 0.095, "g_term": 0.03, "exit_pe": 20.0,
                        "exog_growth1": 0.0, "exog_growth2": 0.0, "cash_interest_rate": 0.0,
                    }
                },
                "buy_prices": {
                    "mos_prices": {"20%": 96.0, "30%": 84.0, "40%": 72.0},
                    "return_prices": {"10%": 122.0, "12%": 103.0, "15%": 81.0},
                    "buy_cap": 84.0, "target_return_pct": 10.0, "margin_of_safety_pct": 30.0,
                },
                "reverse_g": 0.082,
            }
        ),
        encoding="utf-8",
    )

    ledger = build_metrics_ledger(run_dir)
    by_id = {m["id"]: m for m in ledger["metrics"]}

    # 1. Conditional zero branches must be pruned completely
    assert "exog_growth" not in by_id
    assert "cash_interest_rate" not in by_id
    assert all(e["from"] in by_id and e["to"] in by_id for e in ledger["edges"])

    # 2. Strict DAG layer monotonicity on all solid edges (guarantees zero cycles)
    for e in ledger["edges"]:
        if e["kind"] == "solid":
            assert by_id[e["from"]]["layer"] < by_id[e["to"]]["layer"], f"Bad edge layer order: {e}"

    # 3. Bidirectional consistency between inputs and outputs
    for m in ledger["metrics"]:
        for inp in m["inputs"]:
            assert any(o["id"] == m["id"] for o in by_id[inp["id"]]["outputs"])

    # 4. Recursive assumption-dependency propagation
    assert by_id["ke"]["depends_on_assumption"] is False
    assert by_id["relative_val"]["depends_on_assumption"] is False
    assert by_id["wacc"]["depends_on_assumption"] is True
    assert "target_capital" in by_id["wacc"]["assumption_ancestors"]
    assert by_id["buy_cap"]["depends_on_assumption"] is True
    assert {"ebit_growth", "reinvestment_rate", "g_term", "exit_pe", "target_capital"}.issubset(
        set(by_id["buy_cap"]["assumption_ancestors"])
    )

    # 5. Option C detail tables + observed discount-rate fact extraction
    assert by_id["rf"]["current_value"] == "4.50%"
    assert by_id["ebit_growth"]["detail_table"]["rows"][0][0] == "Core"
    assert by_id["ebit_norm"]["detail_table"]["rows"][0][0] == "营业利润"
    assert by_id["net_debt"]["detail_table"]["rows"][0][0] == "有息负债"

    # 6. Markdown export includes Mermaid DAG and derivedAssump orange stroke class
    md = render_metrics_ledger_markdown(ledger)
    assert "```mermaid" in md
    assert "classDef derivedAssump" in md
    assert "buy_cap[" in md

    # 7. Per-scenario LaTeX formulas & automatic DAG scenario diffs
    assert r"\frac{" in by_id["equity_value"]["formula_latex"]
    assert r"\begin{aligned}" in by_id["equity_value"]["scenario_calculations"]["基准"]["latex"]
    assert by_id["ebit_growth"]["changed_in_scenario"]["悲观"] is True
    assert by_id["ebit_growth"]["changed_in_scenario"]["乐观"] is True
    assert by_id["rf"]["changed_in_scenario"]["悲观"] is False
    assert any(d["id"] == "ebit_growth" for d in by_id["nopat"]["scenario_diffs"]["悲观"]["direct"])
    assert any(d["id"] == "ebit_growth" for d in by_id["equity_value"]["scenario_diffs"]["悲观"]["assumptions"])


def test_company_library_decoupling_completeness_gate_and_ttl(tmp_path: Path):
    """Verify CompanyLibrary decouples runs vs library, enforces 4-way completeness gate,
    expires third-party data after TTL days, and catches newer SEC filings."""
    import asyncio
    import os
    import time
    from stock_agent.engine.company_library import CompanyLibrary

    lib_dir = tmp_path / "library"
    cache_dir = tmp_path / ".cache"
    runs_dir = tmp_path / "runs"
    (cache_dir / "edgar").mkdir(parents=True)
    (cache_dir / "fred").mkdir(parents=True)

    cik = "0000063908"
    (cache_dir / "edgar" / "company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 63908, "ticker": "MCD", "title": "MCDONALDS CORP"}}),
        encoding="utf-8",
    )
    (cache_dir / "edgar" / f"facts_{cik}.json").write_text(json.dumps({"facts": {}}), encoding="utf-8")
    (cache_dir / "edgar" / f"submissions_{cik}.json").write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "form": ["10-Q", "10-K"],
                        "accessionNumber": ["0000063908-26-000083", "0000063908-26-000035"],
                        "filingDate": ["2026-11-06", "2026-02-24"],
                        "reportDate": ["2026-09-30", "2025-12-31"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "edgar" / f"text_{cik}_000006390826000083_mcd.txt").write_text("10-Q body", encoding="utf-8")
    (cache_dir / "fred" / "DGS10.csv").write_text("DATE,DGS10\n2026-12-24,5.04\n", encoding="utf-8")
    (cache_dir / "fred" / "damodaran_erp.html").write_text("Implied ERP on Dec 1, 2026 = 4.62%", encoding="utf-8")

    # Simulate a completed run and archive its verified Stage 1 snapshot
    run1 = runs_dir / "20261229_094639_MCD"
    run1.mkdir(parents=True)
    (run1 / "01a_core.md").write_text("STATUS: OK\n## 1. 公司画像\n资产负债表日 2026-09-30\n|FCF|7,491|\n", encoding="utf-8")
    (run1 / "01b_history.md").write_text("STATUS: OK\n## 3. 历史估值倍数\n|年|PE|P/FCF|\n|---|---:|---:|\n|FY25|24.0x|28.0x|\n", encoding="utf-8")
    (run1 / "01_data.md").write_text("STATUS: OK\n## 5. 估值桥接表\n2026-09-30\n", encoding="utf-8")
    (run1 / "01d_audit.md").write_text("STATUS: OK\nVERDICT: PASS\n", encoding="utf-8")

    lib = CompanyLibrary(lib_dir, cache_dir)
    saved = lib.save_stage1_snapshot(run1, "MCD", company="McDonald's", source_run_id=run1.name)
    assert saved["saved"] is True

    # 1. Deleting the run MUST NOT affect the company library
    import shutil
    shutil.rmtree(run1)
    comp = asyncio.run(lib.assess_completeness("MCD", ttl_days=7, check_online=False))
    assert comp["status"] == "complete"
    assert comp["can_mode_a"] is True
    assert comp["can_mode_b"] is True
    assert comp["missing_items"] == []

    # 2. If third-party FRED cache ages > 7 days, Mode A MUST be blocked (status == stale) while Mode B stays usable
    old_ts = time.time() - 9 * 86400
    os.utime(cache_dir / "fred" / "DGS10.csv", (old_ts, old_ts))
    comp_stale = asyncio.run(lib.assess_completeness("MCD", ttl_days=7, check_online=False))
    assert comp_stale["can_mode_a"] is False
    assert comp_stale["can_mode_b"] is True
    assert comp_stale["status"] == "stale"

    # Refresh FRED timestamp, then simulate a newer 10-K appearing in SEC submissions
    now_ts = time.time()
    os.utime(cache_dir / "fred" / "DGS10.csv", (now_ts, now_ts))
    (cache_dir / "edgar" / f"submissions_{cik}.json").write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "form": ["10-K", "10-Q"],
                        "accessionNumber": ["0000063908-27-000010", "0000063908-26-000083"],
                        "filingDate": ["2027-02-20", "2026-11-06"],
                        "reportDate": ["2026-12-31", "2026-09-30"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    comp_new_filing = asyncio.run(lib.assess_completeness("MCD", ttl_days=7, check_online=False))
    assert comp_new_filing["can_mode_a"] is False
    assert comp_new_filing["checks"]["sec_has_newer_filing"] is True
    assert any("10-K" in msg for msg in comp_new_filing["missing_items"])

    # 3. Deleting company from library cleans library/MCD and CIK cache files cleanly
    del_res = lib.delete_company("MCD")
    assert del_res["removed_library_dir"] is True
    assert del_res["removed_edgar_files"] >= 3
    comp_after = asyncio.run(lib.assess_completeness("MCD", ttl_days=7, check_online=False))
    assert comp_after["exists"] is False
    assert comp_after["can_mode_a"] is False
    assert comp_after["can_mode_b"] is False


def test_web_search_and_market_disk_cache_ttl(tmp_path: Path):
    """Verify 7-day disk caches in MarketDataClient and WebSearchClient hit cache and respect force_refresh."""
    import asyncio
    from stock_agent.data.market import MarketDataClient
    from stock_agent.data.web_search import WebSearchClient

    # Market cache hit test
    m_dir = tmp_path / "mkt"
    mc = MarketDataClient(cache_dir=m_dir, ttl_seconds=86400 * 7)
    mc._write_cache(
        "year_end_prices_MCD_12y_m12.json",
        {"ticker": "MCD", "year_end_prices": [{"year": 2025, "close": 290.0}]},
    )
    res = asyncio.run(mc.get_historical_year_end_prices("MCD", years=12, fiscal_year_end_month=12))
    assert res["cache_hit"] is True
    assert res["year_end_prices"][0]["close"] == 290.0

    # Web search cache hit + Stage 2 blind price filter still applied on cached read!
    w_dir = tmp_path / "web"
    wc = WebSearchClient(cache_dir=w_dir, ttl_seconds=86400 * 7)
    wc._write_cache(
        "Alphabet Cloud growth",
        6,
        {
            "provider": "mock",
            "query": "Alphabet Cloud growth",
            "results": [
                {"title": "Google Cloud expands AI enterprise share", "url": "https://ex.com/1", "snippet": "Cloud revenue up 35%"},
                {"title": "GOOG stock price target raised to $350", "url": "https://ex.com/2", "snippet": "stock price target"},
            ],
        },
    )
    cached_blind = asyncio.run(wc.search("Alphabet Cloud growth", max_results=6, forbid_price_for_ticker="GOOG"))
    assert cached_blind["cache_hit"] is True
    assert len(cached_blind["results"]) == 1
    assert "Google Cloud" in cached_blind["results"][0]["title"]


def test_company_library_migrates_legacy_cache_into_unified_layout(tmp_path: Path):
    """Verify legacy .cache/edgar & .cache/fred cleanly migrate into library/{TICKER}/sec/ and library/_global/."""
    from stock_agent.data.sec_edgar import SECEdgarClient
    from stock_agent.engine.company_library import CompanyLibrary
    from stock_agent.engine.provenance import build_xbrl_cell_provenance

    lib_dir = tmp_path / "library"
    cache_dir = tmp_path / ".cache"
    (cache_dir / "edgar").mkdir(parents=True)
    (cache_dir / "fred").mkdir(parents=True)

    cik = "0000063908"
    (cache_dir / "edgar" / "company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 63908, "ticker": "MCD", "title": "MCDONALDS CORP"}}),
        encoding="utf-8",
    )
    (cache_dir / "edgar" / f"facts_{cik}.json").write_text(json.dumps({"facts": {}}), encoding="utf-8")
    (cache_dir / "edgar" / f"raw_{cik}_000006390826000083_mcd.htm").write_text("<html></html>", encoding="utf-8")
    (cache_dir / "edgar" / f"text_{cik}_000006390826000083_mcd.txt").write_text("10-Q text", encoding="utf-8")
    (cache_dir / "fred" / "DGS10.csv").write_text("DATE,DGS10\n2026-12-24,5.04\n", encoding="utf-8")

    lib = CompanyLibrary(lib_dir, cache_dir)
    res = lib.migrate_legacy_cache()
    assert res["moved_global"] == 2
    assert res["moved_sec"] == 3
    assert (lib_dir / "_global" / "company_tickers.json").exists()
    assert (lib_dir / "_global" / "fred" / "DGS10.csv").exists()
    assert (lib_dir / "MCD" / "sec" / f"facts_{cik}.json").exists()
    assert (lib_dir / "MCD" / "sec" / f"raw_{cik}_000006390826000083_mcd.htm").exists()
    assert not (cache_dir / "edgar").exists()
    assert not (cache_dir / "fred").exists()

    # SECEdgarClient resolves paths directly into library/MCD/sec/
    sec = SECEdgarClient("TestAgent/1.0 test@example.com", cache_dir, library_dir=lib_dir, ticker="MCD")
    assert sec._resolve_cache_path(f"facts_{cik}.json") == lib_dir / "MCD" / "sec" / f"facts_{cik}.json"
    assert sec._resolve_cache_path("company_tickers.json") == lib_dir / "_global" / "company_tickers.json"
    # Provenance still resolves XBRL from migrated library_dir without .cache/edgar
    assert build_xbrl_cell_provenance("MCD", cache_dir, library_dir=lib_dir) == {}


def test_stage1d_xbrl_coverage_footnote_topics_and_material_8k_gate(tmp_path: Path):
    """Verify the 3 deterministic anti-omission upgrades:
    1) XBRL annual coverage vs 01_data.md catches silently omitted metrics;
    2) Footnote topic coverage flags unsearched 10-K notes from logs;
    3) Material 8-K (Item 2.02/1.01) blocks Mode A while routine Item 8.01 is advisory only."""
    import asyncio
    from stock_agent.engine.company_library import CompanyLibrary
    from stock_agent.engine.stage1_audit import build_stage1_coverage_dossier

    lib_dir = tmp_path / "library"
    cache_dir = tmp_path / ".cache"
    run_dir = tmp_path / "runs" / "20261231_TEST"
    (lib_dir / "_global" / "fred").mkdir(parents=True)
    (lib_dir / "TEST" / "sec").mkdir(parents=True)
    (run_dir / "logs").mkdir(parents=True)

    cik = "0000099999"
    (lib_dir / "_global" / "company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 99999, "ticker": "TEST", "title": "TestCorp"}}),
        encoding="utf-8",
    )
    (lib_dir / "_global" / "fred" / "DGS10.csv").write_text("DATE,DGS10\n2026-12-30,4.5\n", encoding="utf-8")
    (lib_dir / "_global" / "fred" / "damodaran_erp.html").write_text("Implied ERP on Dec 1, 2026 = 4.60%", encoding="utf-8")

    # Build 6 years of XBRL revenue & share_repurchases
    rev_vals = [
        {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": 1_000_000_000 * (y - 2018), "form": "10-K"}
        for y in range(2020, 2026)
    ]
    rep_vals = [
        {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": 100_000_000, "form": "10-K"}
        for y in range(2020, 2026)
    ]
    (lib_dir / "TEST" / "sec" / f"facts_{cik}.json").write_text(
        json.dumps(
            {
                "facts": {
                    "us-gaap": {
                        "Revenues": {"units": {"USD": rev_vals}},
                        "PaymentsForRepurchaseOfCommonStock": {"units": {"USD": rep_vals}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "TEST" / "sec" / f"text_{cik}_000009999926000001_test.txt").write_text("10-K body", encoding="utf-8")
    (lib_dir / "TEST" / "sec" / f"submissions_{cik}.json").write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "form": ["8-K", "10-K"],
                        "accessionNumber": ["0000099999-26-000002", "0000099999-26-000001"],
                        "filingDate": ["2026-05-01", "2026-02-20"],
                        "reportDate": ["2026-05-01", "2025-12-31"],
                        "items": [["2.02"], []],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    # 01_data.md includes revenue (6 years) but SILENTLY OMITS share_repurchases!
    (run_dir / "01a_core.md").write_text("STATUS: OK\n2025-12-31\n", encoding="utf-8")
    (run_dir / "01b_history.md").write_text("STATUS: OK\n", encoding="utf-8")
    (run_dir / "01_data.md").write_text(
        "STATUS: OK\n|财年|2020|2021|2022|2023|2024|2025|\n|---|---:|---:|---:|---:|---:|---:|\n|营收|2000|3000|4000|5000|6000|7000|\n",
        encoding="utf-8",
    )
    (run_dir / "01d_audit.md").write_text("STATUS: OK\nVERDICT: PASS\n", encoding="utf-8")
    # Stage 1A only searched "Segment Information" -> other 5 footnote topics unsearched!
    (run_dir / "logs" / "stage_1a.jsonl").write_text(
        json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0000099999-26-000001", "query": "Segment Information"}}) + "\n",
        encoding="utf-8",
    )

    dossier = build_stage1_coverage_dossier(run_dir, "TEST", cache_dir, rework_round=0, library_dir=lib_dir)
    assert "XBRL 主表逐年覆盖对账" in dossier
    assert "股票回购（share_repurchases）" in dossier
    assert "六大必查附注主题检索覆盖" in dossier
    assert "债务明细与利率" in dossier
    assert "附注主题覆盖提醒" in dossier

    # Save snapshot, then test Item 8.01 (advisory only -> Mode A still True) vs Item 2.02 (blocks Mode A!)
    lib = CompanyLibrary(lib_dir, cache_dir)
    lib.save_stage1_snapshot(run_dir, "TEST", company="TestCorp", source_run_id=run_dir.name)
    comp0 = asyncio.run(lib.assess_completeness("TEST", ttl_days=7, check_online=False))
    assert comp0["can_mode_a"] is True

    # Add a newer routine Item 8.01 8-K -> advisory notice only, Mode A remains True!
    (lib_dir / "TEST" / "sec" / f"submissions_{cik}.json").write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "form": ["8-K", "8-K", "10-K"],
                        "accessionNumber": ["0000099999-26-000009", "0000099999-26-000002", "0000099999-26-000001"],
                        "filingDate": ["2026-06-15", "2026-05-01", "2026-02-20"],
                        "reportDate": ["2026-06-15", "2026-05-01", "2025-12-31"],
                        "items": [["8.01"], ["2.02"], []],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    comp_801 = asyncio.run(lib.assess_completeness("TEST", ttl_days=7, check_online=False))
    assert comp_801["can_mode_a"] is True
    assert any("Item 8.01" in n for n in comp_801["notice_items"])

    # Now add a newer material Item 2.02 earnings 8-K -> MUST block Mode A (stale)!
    (lib_dir / "TEST" / "sec" / f"submissions_{cik}.json").write_text(
        json.dumps(
            {
                "filings": {
                    "recent": {
                        "form": ["8-K", "8-K", "10-K"],
                        "accessionNumber": ["0000099999-26-000020", "0000099999-26-000002", "0000099999-26-000001"],
                        "filingDate": ["2026-08-05", "2026-05-01", "2026-02-20"],
                        "reportDate": ["2026-08-05", "2026-05-01", "2025-12-31"],
                        "items": [["2.02"], ["2.02"], []],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    comp_202 = asyncio.run(lib.assess_completeness("TEST", ttl_days=7, check_online=False))
    assert comp_202["can_mode_a"] is False
    assert comp_202["status"] == "stale"
    assert any("8-K" in m and "2.02" in m for m in comp_202["missing_items"])











