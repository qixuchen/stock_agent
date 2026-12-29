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
    if not (s.cache_dir / "edgar" / "facts_0000063908.json").exists():
        pytest.skip("Local cached MCD SEC facts not present")

    sec = SECEdgarClient(s.sec_user_agent, s.cache_dir)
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


