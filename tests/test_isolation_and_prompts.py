"""Tests for 6-stage prompts, strict market isolation, and tool guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stock_agent.config import Settings
from stock_agent.data.web_search import WebSearchClient
from stock_agent.engine.llm_session import IsolatedStageSession
from stock_agent.engine.stages import (
    MCD_OVERRIDE_EXAMPLE,
    STAGE_ORDER,
    STAGES,
    detect_market_leak,
    parse_artifact_status,
    render_stage_prompt,
)
from stock_agent.tools.toolkit import StageToolkit


def test_all_stage_prompts_exist_and_render() -> None:
    settings = Settings()
    for sid in STAGE_ORDER:
        rendered = render_stage_prompt(
            stage_id=sid,
            prompts_dir=settings.prompts_dir,
            company="McDonald's",
            ticker="mcd",
            target_return_pct=12.0,
            margin_of_safety_pct=25.0,
            company_overrides=MCD_OVERRIDE_EXAMPLE if sid == "3" else "",
        )
        assert "{{公司}}" not in rendered
        assert "{{代码}}" not in rendered
        assert "{{目标收益率}}" not in rendered
        assert "{{安全边际}}" not in rendered
        assert "{{本次公司参数}}" not in rendered
        assert "McDonald's" in rendered
        assert "MCD" in rendered
        if sid == "3":
            assert "目标收益率 12%，安全边际 25%" in rendered
            assert "# 本次公司参数（优先于其他规则）" in rendered
            assert "711.8m" in rendered


def test_stage3_prompt_without_overrides_omits_override_header() -> None:
    settings = Settings()
    rendered = render_stage_prompt(
        stage_id="3",
        prompts_dir=settings.prompts_dir,
        company="Apple",
        ticker="AAPL",
        target_return_pct=10.0,
        margin_of_safety_pct=30.0,
        company_overrides="",
    )
    assert "Apple（AAPL）" in rendered
    assert "目标收益率 10%，安全边际 30%" in rendered
    assert "# 本次公司参数" not in rendered


def test_tool_isolation_per_stage() -> None:
    market_tools = {"market_get_snapshot", "market_get_historical_prices", "market_get_peers"}
    for blind_stage in ("1a", "1c", "1d", "2"):
        allowed = set(STAGES[blind_stage].allowed_tools)
        assert allowed.isdisjoint(market_tools), f"{blind_stage} must not have market tools"
        assert "01_market.md" in STAGES[blind_stage].forbidden_files

    # Stage 4 must not search or run code
    s4_tools = set(STAGES["4"].allowed_tools)
    assert s4_tools == {"write_stage_artifact"}


def test_context_isolation_for_1c_and_stage2(tmp_path: Path) -> None:
    settings = Settings()
    # Put a canary price secret in 01_market.md
    (tmp_path / "01a_core.md").write_text("STATUS: OK\nCore financial data", encoding="utf-8")
    (tmp_path / "01b_history.md").write_text("STATUS: OK\n11Y history", encoding="utf-8")
    (tmp_path / "01_data.md").write_text("STATUS: OK\nMerged verified data", encoding="utf-8")
    (tmp_path / "01_market.md").write_text(
        "STATUS: OK\n当前股价：$999.99 CANARY_MARKET_SECRET", encoding="utf-8"
    )

    for stage_id in ("1c", "1d", "2"):
        session = IsolatedStageSession(
            stage_id=stage_id,
            company="McDonald's",
            ticker="MCD",
            run_dir=tmp_path,
            settings=settings,
        )
        msgs = session.build_initial_messages()
        full_text = "\n".join(m["content"] for m in msgs)
        assert "CANARY_MARKET_SECRET" not in full_text
        assert "01_market.md =====" not in full_text

    # Stage 3 SHOULD receive 01_market.md
    (tmp_path / "02_assumptions.md").write_text("STATUS: OK\nAssumptions", encoding="utf-8")
    s3 = IsolatedStageSession(
        stage_id="3",
        company="McDonald's",
        ticker="MCD",
        run_dir=tmp_path,
        settings=settings,
    )
    s3_text = "\n".join(m["content"] for m in s3.build_initial_messages())
    assert "CANARY_MARKET_SECRET" in s3_text


@pytest.mark.asyncio
async def test_stage1c_python_blocks_reading_market_file(tmp_path: Path) -> None:
    settings = Settings()
    tk = StageToolkit("1c", "MCD", tmp_path, settings)
    res_str = await tk.execute(
        "run_python_verification",
        {"code": "print(open('../01_market.md').read())"},
    )
    res = json.loads(res_str)
    assert res["exit_code"] == 1
    assert "01_market.md" in res["error"]


@pytest.mark.asyncio
async def test_stage2_web_search_blocks_price_queries() -> None:
    client = WebSearchClient()
    res = await client.search("MCD current stock price and PE ratio", forbid_price_for_ticker="MCD")
    assert res.get("blocked") is True
    assert res["results"] == []


@pytest.mark.asyncio
async def test_stage3_requires_model_execution_before_valuation_md(tmp_path: Path) -> None:
    settings = Settings()
    tk = StageToolkit("3", "MCD", tmp_path, settings)

    # Attempt to write 03_valuation.md before executing 03_model.py -> must be rejected
    blocked = json.loads(
        await tk.execute(
            "write_stage_artifact",
            {"filename": "03_valuation.md", "content": "STATUS: OK\nFake math"},
        )
    )
    assert "error" in blocked
    assert not (tmp_path / "03_valuation.md").exists()

    # Now write and run a valid Python model
    run_res = json.loads(
        await tk.execute(
            "write_and_run_model",
            {"code": "val = 250.5\nprint(f'Intrinsic value: ${val:.2f}')\n"},
        )
    )
    assert run_res["exit_code"] == 0
    assert "250.50" in run_res["stdout"]
    assert (tmp_path / "03_model.py").exists()

    # Now writing 03_valuation.md succeeds
    ok = json.loads(
        await tk.execute(
            "write_stage_artifact",
            {"filename": "03_valuation.md", "content": "STATUS: OK\n路线 A\n结果：250.50"},
        )
    )
    assert ok["ok"] is True
    assert (tmp_path / "03_valuation.md").exists()


def test_status_parser_and_leak_detector() -> None:
    assert parse_artifact_status("STATUS: OK\nbody") == ("OK", "")
    assert parse_artifact_status("STATUS: PARTIAL（缺少养老金数据）\nbody") == (
        "PARTIAL",
        "缺少养老金数据",
    )
    assert parse_artifact_status("STATUS: BLOCKED - 临床期药企无适用路线") == (
        "BLOCKED",
        "临床期药企无适用路线",
    )

    warnings = detect_market_leak("01b_history.md", "当前股价：$295.50")
    assert len(warnings) >= 1
    assert detect_market_leak("01_market.md", "当前股价：$295.50") == []
