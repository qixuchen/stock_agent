"""Tests for Stage 3B (Valuation Method Critique & Verdict) diagnostics, gating, and integration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from stock_agent.config import Settings
from stock_agent.engine.llm_session import IsolatedStageSession
from stock_agent.engine.pre_stage4_audit import run_pre_stage4_audit
from stock_agent.engine.provenance import build_artifact_provenance
from stock_agent.engine.stage3b_diagnostics import build_stage3b_diagnostics
from stock_agent.engine.stages import ALL_ARTIFACTS, STAGE_ORDER, STAGES
from stock_agent.tools.toolkit import StageToolkit


def _write_sample_run(run_dir: Path) -> None:
    (run_dir / "01_data.md").write_text(
        "STATUS: PARTIAL\n\n## 7. 历史估值、同业及折现率输入\n"
        "|[第三方]同业|远期PE|P/FCF|EV/EBIT|\n"
        "|---|---:|---:|---:|\n"
        "|AAPL|31.91|46.40|31.25|\n"
        "|GOOGL|18.16|缺失|21.41|\n"
        "|ORCL|10.22|缺失|18.48|\n"
        "|ADBE|6.57|7.43|8.36|\n"
        "|CRM|9.47|7.08|16.06|\n"
        "|中位数|10.22|7.43|18.48|\n",
        encoding="utf-8",
    )
    (run_dir / "01_market.md").write_text(
        "STATUS: OK\n当前股价：$457.31（2026-12-31）\n",
        encoding="utf-8",
    )
    (run_dir / "02_assumptions.md").write_text(
        "STATUS: PARTIAL\n## B. 参数表\n",
        encoding="utf-8",
    )
    (run_dir / "03_valuation.md").write_text(
        "STATUS: PARTIAL\n估值路线：A 标准\n基准每股价值：503.51\n",
        encoding="utf-8",
    )
    facts = {
        "route": "A",
        "company": "Microsoft",
        "ticker": "MSFT",
        "currency": "USD",
        "current_price": 457.31,
        "shares0": 7446.0,
        "ebit0": 163191.0,
        "ni0": 134375.0,
        "pretax0": 167341.0,
        "aaa_bond_yield": 0.0565,
        "base_scenario_key": "基准",
        "scenarios": {
            "悲观": {"per_share": 352.05},
            "基准": {
                "per_share": 503.51,
                "current_mos": 0.0918,
                "tv_share": 0.7093,
                "irr": 0.1545,
                "wacc": 0.096,
                "ke": 0.0984,
                "g_term": 0.0375,
                "exit_pe": 25.0,
                "ri1": 0.48,
                "ri2": 0.30,
                "sbc_dilution_rate": 0.0,
                "net_share_shrink_end": 0.0186,
            },
            "乐观": {"per_share": 703.28},
        },
        "buy_prices": {
            "target_return_pct": 10.0,
            "margin_of_safety_pct": 30.0,
            "return_prices": {"10%": 718.86},
            "mos_prices": {"30%": 352.46},
            "buy_cap": 352.46,
        },
        "relative": [
            {"label": "同业远期PE中位数", "multiple": 10.22, "metric": 20.0, "implied_ps": 204.41, "vs_price_pct": -0.553},
            {"label": "历史P/FCF中位数", "multiple": 26.5, "metric": 8.05, "implied_ps": 213.38, "vs_price_pct": -0.533},
            {"label": "同业P/FCF中位数", "multiple": 7.43, "metric": 8.05, "implied_ps": 59.83, "vs_price_pct": -0.869},
            {"label": "同业EV/EBIT中位数", "multiple": 18.48, "metric": 163191.0, "implied_ps": 399.39, "vs_price_pct": -0.127},
        ],
        "all_passed": True,
        "checks": [],
    }
    (run_dir / "03_facts.json").write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")


def test_stage3b_registered_in_order() -> None:
    assert "3b" in STAGES
    assert STAGE_ORDER.index("3") < STAGE_ORDER.index("3b") < STAGE_ORDER.index("4")
    assert "03b_critique.md" in ALL_ARTIFACTS
    assert "03b_critique.md" in STAGES["4"].optional_input_files


def test_stage3b_diagnostics_flags(tmp_path: Path) -> None:
    _write_sample_run(tmp_path)
    diag = build_stage3b_diagnostics(tmp_path)
    joined = "\n".join(diag.flags)
    assert "HIGH_TV_SHARE" in joined
    assert "WIDE_SCENARIO_SPREAD" in joined
    assert "DCF_VS_IRR_CONFLICT" in joined
    assert "ZERO_SBC_DILUTION_OPTIMISM" in joined
    assert "EQUITY_BOND_BELOW_AAA" in joined
    assert "CAPEX_PEAK_FCF_DISTORTION" in joined
    assert "PEER_PE_VS_EVEBIT_DIVERGENCE" in joined
    assert "PEER_PFCF_SURVIVORSHIP_BIAS" in joined
    assert "PEER_DISPERSION_HIGH" in joined
    assert "SYSTEM_STAGE3B_DIAGNOSTIC_BRIEF" in diag.prompt_banner


def test_stage3b_rejects_blocked_and_stage4_optional_input(tmp_path: Path) -> None:
    _write_sample_run(tmp_path)
    settings = Settings()

    # Stage 4 works even without 03b_critique.md (backward compatibility)
    s4_legacy = IsolatedStageSession("4", "Microsoft", "MSFT", tmp_path, settings)
    msgs_legacy = s4_legacy.build_initial_messages()
    assert "INPUT FILE: 03b_critique.md" not in msgs_legacy[1]["content"]

    # Stage 3B toolkit must reject STATUS: BLOCKED
    tk = StageToolkit("3b", "MSFT", tmp_path, settings)
    res_blocked = json.loads(
        asyncio.run(tk.execute("write_stage_artifact", {"filename": "03b_critique.md", "content": "STATUS: BLOCKED\nno"}))
    )
    assert "error" in res_blocked
    assert not (tmp_path / "03b_critique.md").exists()

    # Valid 03b_critique.md succeeds
    res_ok = json.loads(
        asyncio.run(
            tk.execute(
                "write_stage_artifact",
                {"filename": "03b_critique.md", "content": "STATUS: PARTIAL\n## 1. 估值方法与子倍数采信总览表\n"},
            )
        )
    )
    assert res_ok.get("ok") is True
    assert (tmp_path / "03b_critique.md").exists()

    # Stage 4 now attaches 03b_critique.md automatically and pre_stage4_audit notes it
    s4_new = IsolatedStageSession("4", "Microsoft", "MSFT", tmp_path, settings)
    msgs_new = s4_new.build_initial_messages()
    assert "INPUT FILE: 03b_critique.md" in msgs_new[1]["content"]

    audit = run_pre_stage4_audit(tmp_path)
    assert audit.passed
    assert any("03b_critique.md" in n for n in audit.notes)

    prov = build_artifact_provenance(tmp_path, "03b_critique.md")
    assert prov["filename"] == "03b_critique.md"
    assert len(prov["auto_entries"]) > 0
