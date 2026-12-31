"""Comprehensive tests for P0 & P1 upgrades: valuation_core, compact XBRL, ERP parser, anti-overwrite."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from stock_agent.config import Settings, load_settings
from stock_agent.data.fred import parse_damodaran_erp_html
from stock_agent.data.sec_edgar import SECEdgarClient
from stock_agent.engine.pre_stage4_audit import run_pre_stage4_audit
from stock_agent.engine.valuation_core import (
    BridgeItems,
    PaidDividend,
    RouteAConfig,
    ScenarioParamsA,
    export_route_a_facts,
    format_route_a_markdown,
    linear_midyear_prices,
    run_route_a,
    run_route_b_fcfe,
    run_route_c_affo,
    run_route_d_growth,
)
from stock_agent.tools.toolkit import MAX_TOOL_OUTPUT_CHARS, StageToolkit


def test_linear_midyear_prices_monotonic_and_exact() -> None:
    mids = linear_midyear_prices(289.20, 679.41, years=10)
    assert len(mids) == 10
    assert abs(mids[0] - (289.20 + (679.41 - 289.20) * 0.05)) < 1e-9
    assert abs(mids[4] - (289.20 + (679.41 - 289.20) * 0.45)) < 1e-9
    assert abs(mids[9] - (289.20 + (679.41 - 289.20) * 0.95)) < 1e-9
    # Every mid-year price must lie strictly between current and terminal
    assert all(289.20 < p < 679.41 for p in mids)


def test_route_a_goog_fixes_year1_issuance_and_midyear_price() -> None:
    cfg = RouteAConfig(
        company="Alphabet",
        ticker="GOOG",
        currency="USD",
        start_date=date(2026, 9, 30),
        price_date=date(2026, 12, 24),
        current_price=289.20,
        ebit0=156976.0,
        ni0=129511.0,
        pretax0=156976.0 / 1.0,
        shares0=12294.0,
        bridge=BridgeItems(
            cash_and_marketable=56334.0 + 208764.0,
            total_debt=1016.0 + 125102.0 + 3705.0,
            preferred_stock=18023.0,
            minority_interest=6900.0,
            non_operating_assets=135230.0,
        ),
        paid_dividends=[PaidDividend(amount_per_share=0.22, pay_date=date(2026, 12, 14))],
        aaa_bond_yield=0.0565,
        scenarios={
            "悲观": ScenarioParamsA(
                name="悲观", g1=0.08, g2=0.05, ri1=0.32, ri2=0.25, roiic1=0.25, roiic2=0.20, roiic_term=0.15,
                tax_rate=0.20, payout_ratio=0.08, sbc_dilution_rate=0.005, existing_debt_rate=0.035,
                marginal_debt_rate=0.0565, target_debt_to_ebit=0.25, ke=0.10, wacc=0.092, g_term=0.02, exit_pe=18.0,
            ),
            "基准": ScenarioParamsA(
                name="基准", g1=0.12, g2=0.07, ri1=0.40, ri2=0.28, roiic1=0.30, roiic2=0.25, roiic_term=0.20,
                tax_rate=0.19, payout_ratio=0.10, sbc_dilution_rate=0.002, existing_debt_rate=0.035,
                marginal_debt_rate=0.0565, target_debt_to_ebit=0.25, ke=0.10, wacc=0.092, g_term=0.025, exit_pe=22.0,
            ),
            "乐观": ScenarioParamsA(
                name="乐观", g1=0.16, g2=0.09, ri1=0.50, ri2=0.30, roiic1=0.32, roiic2=0.30, roiic_term=0.25,
                tax_rate=0.18, payout_ratio=0.12, sbc_dilution_rate=0.0, existing_debt_rate=0.035,
                marginal_debt_rate=0.055, target_debt_to_ebit=0.20, ke=0.10, wacc=0.092, g_term=0.03, exit_pe=26.0,
            ),
        },
        relative_multiples={"历史PE中位数": (27.7, 10.53)},
        ev_relative_multiples={"同业EV/营收中位数": (7.405, 471098.0)},
    )
    res = run_route_a(cfg)
    assert res["all_passed"] is True
    base_rows = res["scenarios"]["基准"]["sh"]["rows"]
    # With gradual deleveraging + excess cash buffer, Google NEVER issues equity in Year 1!
    assert base_rows[0]["issue"] == 0.0
    # Mid-year buyback price in Year 1 must be > current price (not $181!)
    assert base_rows[0]["exec_price"] > cfg.current_price
    # Markdown formatter outputs all 7 sections cleanly
    md = format_route_a_markdown(res)
    for sec in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7."):
        assert sec in md


def test_route_a_mcd_realistic_wacc_and_debt_rate_transition() -> None:
    cfg = RouteAConfig(
        company="McDonald's",
        ticker="MCD",
        currency="USD",
        start_date=date(2026, 9, 30),
        price_date=date(2026, 12, 24),
        current_price=287.03,
        ebit0=13279.0,
        ni0=9180.0,
        pretax0=11659.0,
        shares0=711.6,
        bridge=BridgeItems(cash_and_marketable=1193.0, total_debt=39820.0),
        paid_dividends=[PaidDividend(amount_per_share=1.93, pay_date=date(2026, 12, 15))],
        aaa_bond_yield=0.0565,
        alt_share_count=705.785,
        alt_bridge_deduction=("扣除融资租赁 $2,352m 的基准每股价值", 2352.0),
        scenarios={
            "悲观": ScenarioParamsA(
                name="悲观", g1=0.025, g2=0.02, ri1=0.10, ri2=0.08, roiic1=0.25, roiic2=0.25, roiic_term=0.20,
                tax_rate=0.23, payout_ratio=0.58, sbc_dilution_rate=0.003, existing_debt_rate=0.041,
                marginal_debt_rate=0.0565, target_debt_to_ebit=3.0, ke=0.080, wacc=0.072, g_term=0.02, exit_pe=20.0,
            ),
            "基准": ScenarioParamsA(
                name="基准", g1=0.05, g2=0.03, ri1=0.11, ri2=0.08, roiic1=0.45, roiic2=0.38, roiic_term=0.30,
                tax_rate=0.22, payout_ratio=0.60, sbc_dilution_rate=0.002, existing_debt_rate=0.041,
                marginal_debt_rate=0.0565, target_debt_to_ebit=3.0, ke=0.080, wacc=0.072, g_term=0.025, exit_pe=23.0,
            ),
            "乐观": ScenarioParamsA(
                name="乐观", g1=0.07, g2=0.04, ri1=0.14, ri2=0.10, roiic1=0.50, roiic2=0.40, roiic_term=0.35,
                tax_rate=0.21, payout_ratio=0.60, sbc_dilution_rate=0.002, existing_debt_rate=0.041,
                marginal_debt_rate=0.055, target_debt_to_ebit=3.0, ke=0.080, wacc=0.072, g_term=0.03, exit_pe=26.0,
            ),
        },
    )
    res = run_route_a(cfg)
    assert res["all_passed"] is True
    base_ps = res["scenarios"]["基准"]["dcf"]["per_share"]
    # Realistic WACC 7.2% yields sensible value (~$280-$315), not distorted $400!
    assert 260.0 < base_ps < 325.0
    assert len(res["alt_outputs"]) == 2


def test_routes_b_c_d_helpers() -> None:
    rb = run_route_b_fcfe(
        equity0=10000.0, shares0=500.0, roe1=0.14, roe2=0.12, roe_term=0.11,
        g_eq1=0.06, g_eq2=0.04, g_term=0.03, ke=0.10,
    )
    assert rb["valid"]
    # FCFE and Residual Income Model should agree closely (within mid-year discounting convention tolerance)
    assert abs(rb["per_share_fcfe"] - rb["per_share_rim"]) / rb["per_share_fcfe"] < 0.08

    rc = run_route_c_affo(
        affo0=1000.0, shares0=200.0, ss_g1=0.03, ss_g2=0.025, ext_inv1=300.0, ext_inv2=200.0,
        inv_yield1=0.07, inv_yield2=0.065, debt_ratio_new=0.4, debt_rate=0.055,
        g_term=0.025, roi_term=0.065, ke=0.09,
    )
    assert rc["valid"] and rc["per_share"] > 0

    rd = run_route_d_growth(
        rev0=500.0, g_rev1=0.25, g_rev2=0.12,
        margin_path=[-0.10, -0.05, 0.0, 0.05, 0.10, 0.14, 0.17, 0.19, 0.20, 0.20],
        sales_to_capital=2.0, tax_rate=0.21, nol_carryforward=100.0, roiic_term=0.20,
        wacc=0.11, g_term=0.03, ke=0.12,
        bridge=BridgeItems(cash_and_marketable=300.0, total_debt=50.0),
        shares0=100.0, failure_prob=0.10, failure_recovery_ps=2.0,
    )
    assert rd["valid"] and rd["per_share"] > 0


def test_parse_damodaran_erp_html() -> None:
    sample_html = """
    <html><body>
    <p><b>Implied ERP on December 1, 2026= 4.32%</b> (Trailing 12 month, with adjusted payout)</p>
    </body></html>
    """
    res = parse_damodaran_erp_html(sample_html)
    assert res["available"] is True
    assert res["value_pct"] == 4.32
    assert "December 1, 2026" in res["as_of_date"]


@pytest.mark.asyncio
async def test_stage3_anti_overwrite_and_scratch_tool(tmp_path: Path) -> None:
    settings = Settings()
    tk = StageToolkit("3", "MCD", tmp_path, settings)

    # First write and run a full (>1200 char) valuation script
    full_code = "# Full model\n" + ("x = 1\n" * 260) + "print('FULL_MODEL_OK')\n"
    r1 = json.loads(await tk.execute("write_and_run_model", {"code": full_code}))
    assert r1["exit_code"] == 0
    assert tk.python_executed_ok is True

    # Attempting to overwrite with a tiny stub must be refused!
    stub_code = "assert True\nprint('stub')\n"
    r2 = json.loads(await tk.execute("write_and_run_model", {"code": stub_code}))
    assert r2["exit_code"] == 1
    assert "Refused to overwrite" in r2["error"]
    assert "FULL_MODEL_OK" in (tmp_path / "03_model.py").read_text(encoding="utf-8")

    # run_python_scratch runs cleanly WITHOUT touching 03_model.py
    r3 = json.loads(await tk.execute("run_python_scratch", {"code": "print('SCRATCH_CHECK=42')\n"}))
    assert r3["exit_code"] == 0
    assert "SCRATCH_CHECK=42" in r3["stdout"]
    assert "FULL_MODEL_OK" in (tmp_path / "03_model.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_compact_xbrl_zero_truncation_on_cached_filings() -> None:
    """Verify compact XBRL output on real cached MCD/GOOG/APP facts fits with zero truncation."""
    s = load_settings()
    mcd_facts = s.library_dir / "MCD" / "sec" / "facts_0000063908.json"
    if not mcd_facts.exists() and not (s.cache_dir / "edgar" / "facts_0000063908.json").exists():
        pytest.skip("Local cached SEC facts not present")

    sec = SECEdgarClient(s.sec_user_agent, s.cache_dir, library_dir=s.library_dir)
    for ticker, expected_metrics in [
        ("MCD", ["ending_shares", "dividends_paid", "dividends_per_share", "share_repurchases"]),
        ("GOOG", ["ending_shares", "share_repurchases"]),
        ("APP", ["ending_shares", "share_repurchases"]),
    ]:
        res = await sec.get_financial_facts(ticker, years=11, include_quarterly=True, compact=True)
        serialized = json.dumps(res, ensure_ascii=False, indent=2)
        assert len(serialized) < MAX_TOOL_OUTPUT_CHARS, f"{ticker} compact facts exceeded limit: {len(serialized)}"
        table = res["annual_table_md"]
        for m in expected_metrics:
            assert f"| {m} |" in table, f"{ticker} missing {m} in compact table"
        if ticker == "MCD":
            assert "effective_debt_interest_rate" in res["derived_ratios_table_md"]
            assert "dividend_payout_ratio" in res["derived_ratios_table_md"]


def test_pre_stage4_audit_passes_and_catches_real_conflicts(tmp_path: Path) -> None:
    (tmp_path / "01_data.md").write_text("STATUS: OK\nData", encoding="utf-8")
    (tmp_path / "01_market.md").write_text("STATUS: OK\n|当前股价|USD 466.63|\n", encoding="utf-8")
    (tmp_path / "02_assumptions.md").write_text("STATUS: OK\nAssumptions", encoding="utf-8")
    (tmp_path / "03_valuation.md").write_text(
        "STATUS: PARTIAL\n基准每股价值：316.85\n", encoding="utf-8"
    )
    facts_ok = {
        "currency": "USD",
        "current_price": 466.63,
        "base_scenario_key": "基准",
        "scenarios": {"基准": {"per_share": 316.85, "current_mos": -0.4727}},
        "all_passed": True,
        "checks": [{"name": "IRR", "passed": True, "deviation": "$0.00"}],
    }
    (tmp_path / "03_facts.json").write_text(json.dumps(facts_ok), encoding="utf-8")

    # 1. Valid run passes audit and injects SYSTEM_PRE_STAGE4_AUDIT banner
    ok = run_pre_stage4_audit(tmp_path)
    assert ok.passed is True
    assert "SYSTEM_PRE_STAGE4_AUDIT: PASSED" in ok.prompt_banner
    assert "316.85" in ok.prompt_banner

    # 2. Real cross-file price mismatch is caught deterministically by Python
    facts_bad_price = dict(facts_ok, current_price=400.00)
    (tmp_path / "03_facts.json").write_text(json.dumps(facts_bad_price), encoding="utf-8")
    bad = run_pre_stage4_audit(tmp_path)
    assert bad.passed is False
    assert any("跨文件股价冲突" in e for e in bad.hard_errors)

    # 3. Failed model check is caught deterministically
    facts_bad_check = dict(
        facts_ok, all_passed=False, checks=[{"name": "IRR代回", "passed": False, "deviation": "$0.50"}]
    )
    (tmp_path / "03_facts.json").write_text(json.dumps(facts_bad_check), encoding="utf-8")
    bad2 = run_pre_stage4_audit(tmp_path)
    assert bad2.passed is False
    assert any("校验未全部通过" in e for e in bad2.hard_errors)


@pytest.mark.asyncio
async def test_stage4_blocks_false_mental_math_blocked_output(tmp_path: Path) -> None:
    settings = Settings()
    tk = StageToolkit("4", "MSFT", tmp_path, settings)
    tk.pre_stage4_audit_passed = True

    # LLM mistakenly tries to write STATUS: BLOCKED despite passed Python audit -> REJECTED!
    rejected = json.loads(
        await tk.execute(
            "write_stage_artifact",
            {"filename": "04_report.md", "content": "STATUS: BLOCKED（心算觉得 -92% 不对）\n"},
        )
    )
    assert "error" in rejected
    assert "REJECTED" in rejected["error"]
    assert not (tmp_path / "04_report.md").exists()

    # LLM rewrites complete report with STATUS: PARTIAL -> ACCEPTED!
    accepted = json.loads(
        await tk.execute(
            "write_stage_artifact",
            {"filename": "04_report.md", "content": "STATUS: PARTIAL\n# Microsoft 估值报告\n"},
        )
    )
    assert accepted["ok"] is True
    assert (tmp_path / "04_report.md").exists()
