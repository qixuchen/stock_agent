"""End-to-end tests for FastAPI endpoints, checkpoints, BLOCKED gating, and simulated 6-stage MCD pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from stock_agent.config import Settings
from stock_agent.engine.orchestrator import PipelineOrchestrator
from stock_agent.web.app import create_app


def _make_test_app(tmp_path: Path) -> tuple[TestClient, PipelineOrchestrator]:
    settings = Settings()
    settings.llm_api_key = "test-key"
    settings.llm_base_url = "https://example.invalid/v1"
    settings.llm_model = "test-model"
    # Point runs & cache to tmp_path via subclass
    class _TestSettings(Settings):
        @property
        def runs_dir(self) -> Path:
            p = tmp_path / "runs"
            p.mkdir(parents=True, exist_ok=True)
            return p

        @property
        def cache_dir(self) -> Path:
            p = tmp_path / ".cache"
            p.mkdir(parents=True, exist_ok=True)
            return p

    ts = _TestSettings(llm_api_key="test-key", llm_base_url="https://example.invalid/v1", llm_model="test-model")
    orch = PipelineOrchestrator(settings=ts)
    # Prevent reload_settings from reading repo .env during test
    orch.reload_settings = lambda: ts  # type: ignore[method-assign]
    app = create_app(orchestrator=orch)
    return TestClient(app), orch


def test_api_run_lifecycle_and_stage3_overrides(tmp_path: Path) -> None:
    client, _ = _make_test_app(tmp_path)

    # Index and health
    assert client.get("/").status_code == 200
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["llm_configured"] is True

    # Create MCD run
    created = client.post(
        "/api/runs",
        json={"company": "McDonald's", "ticker": "MCD", "target_return_pct": 10.0, "margin_of_safety_pct": 30.0},
    )
    assert created.status_code == 200
    run_id = created.json()["run"]["run_id"]

    # Edit 01_data.md via Checkpoint 1 API
    save = client.put(
        f"/api/runs/{run_id}/artifacts/01_data.md",
        json={"content": "STATUS: OK\n## 1. 公司画像\nMcDonald's (MCD)\n"},
    )
    assert save.status_code == 200
    assert save.json()["saved"]["status"] == "OK"

    # Update Stage 3 config (Checkpoint 2)
    cfg = client.put(
        f"/api/runs/{run_id}/stage3-config",
        json={
            "target_return_pct": 12.0,
            "margin_of_safety_pct": 25.0,
            "company_overrides": "- 期初有息负债 39,820；现金 1,193",
        },
    )
    assert cfg.status_code == 200
    assert cfg.json()["stage3_config"]["target_return_pct"] == 12.0

    # Save and execute a real 03_model.py via API
    client.put(
        f"/api/runs/{run_id}/artifacts/03_model.py",
        json={"content": "print('MCD_BASE_VALUE=285.40')\n"},
    )
    run_model = client.post(f"/api/runs/{run_id}/run-model")
    assert run_model.status_code == 200
    assert run_model.json()["exit_code"] == 0
    assert "MCD_BASE_VALUE=285.40" in run_model.json()["stdout"]

    # Delete run
    assert client.delete(f"/api/runs/{run_id}").status_code == 200
    assert client.get(f"/api/runs/{run_id}").status_code == 404


@pytest.mark.asyncio
async def test_blocked_upstream_stops_next_stage(tmp_path: Path) -> None:
    _, orch = _make_test_app(tmp_path)
    run = orch.store.create_run("Biotech Co", "BIOX")
    run_id = run["run_id"]
    orch.store.write_artifact(run_id, "01a_core.md", "STATUS: BLOCKED（临床期药企无适用路线）\n")

    with pytest.raises(RuntimeError, match="BLOCKED"):
        await orch.run_stage_sync(run_id, "1b")


@pytest.mark.asyncio
async def test_full_six_stage_mcd_pipeline_with_mock_llm(tmp_path: Path) -> None:
    """Verify end-to-end 1A -> 1B -> 1C -> CP1 -> 2 -> CP2 -> 3 (real python) -> 4."""
    _, orch = _make_test_app(tmp_path)
    run = orch.store.create_run("McDonald's", "MCD")
    run_id = run["run_id"]

    def _tc(call_id: str, name: str, args: dict) -> SimpleNamespace:
        return SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        )

    def _resp(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
                )
            ],
        )

    class FakeCompletions:
        async def create(self, **kwargs):
            msgs = kwargs["messages"]
            user_prompt = msgs[1]["content"]
            has_tool_results = any(m["role"] == "tool" for m in msgs)

            if "# 产物：01a_core.md" in user_prompt:
                if not has_tool_results:
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c1",
                                "write_stage_artifact",
                                {
                                    "filename": "01a_core.md",
                                    "content": "STATUS: OK\n## 1. 公司画像\n路线 A 标准\n",
                                },
                            )
                        ]
                    )
                return _resp("1A complete")

            if "# 产物 1：01b_history.md" in user_prompt:
                if not has_tool_results:
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c1",
                                "write_stage_artifact",
                                {"filename": "01b_history.md", "content": "STATUS: OK\n11Y history\n"},
                            ),
                            _tc(
                                "c2",
                                "write_stage_artifact",
                                {"filename": "01_market.md", "content": "STATUS: OK\n当前股价：$290.00\n"},
                            ),
                        ]
                    )
                return _resp("1B complete")

            if "# 产物：01_data.md" in user_prompt:
                # Confirm 01_market.md is NOT in prompt!
                assert "290.00" not in user_prompt
                tool_count = sum(1 for m in msgs if m["role"] == "tool")
                if tool_count == 0:
                    return _resp(
                        tool_calls=[
                            _tc("c1", "run_python_verification", {"code": "print('FCF_OK=6700')"})
                        ]
                    )
                if tool_count == 1:
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c2",
                                "write_stage_artifact",
                                {"filename": "01_data.md", "content": "STATUS: OK\nVerified MCD data\n"},
                            )
                        ]
                    )
                return _resp("1C complete")

            if "# 产物：02_assumptions.md" in user_prompt:
                assert "290.00" not in user_prompt
                if not has_tool_results:
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c1",
                                "write_stage_artifact",
                                {
                                    "filename": "02_assumptions.md",
                                    "content": "STATUS: OK\n估值路线：A 标准\n",
                                },
                            )
                        ]
                    )
                return _resp("Stage 2 complete")

            if "# 产物：03_valuation.md" in user_prompt:
                assert "290.00" in user_prompt
                tool_count = sum(1 for m in msgs if m["role"] == "tool")
                if tool_count == 0:
                    model_code = (
                        "from datetime import date\n"
                        "from stock_agent.engine.valuation_core import (\n"
                        "    BridgeItems, RouteAConfig, ScenarioParamsA, format_route_a_markdown, run_route_a\n"
                        ")\n"
                        "base = ScenarioParamsA(\n"
                        "    name='基准', g1=0.05, g2=0.03, ri1=0.12, ri2=0.10, roiic1=0.25, roiic2=0.20, roiic_term=0.22,\n"
                        "    tax_rate=0.22, payout_ratio=0.60, sbc_dilution_rate=0.002, existing_debt_rate=0.04,\n"
                        "    marginal_debt_rate=0.055, target_debt_to_ebit=2.8, ke=0.08, wacc=0.074, g_term=0.025, exit_pe=22.0,\n"
                        ")\n"
                        "bear = ScenarioParamsA(**{**base.__dict__, 'name': '悲观', 'g1': 0.03, 'g2': 0.02, 'exit_pe': 18.0})\n"
                        "bull = ScenarioParamsA(**{**base.__dict__, 'name': '乐观', 'g1': 0.07, 'g2': 0.04, 'exit_pe': 25.0})\n"
                        "cfg = RouteAConfig(\n"
                        "    company=\"McDonald's\", ticker='MCD', currency='USD',\n"
                        "    start_date=date(2026, 9, 30), price_date=date(2026, 12, 24),\n"
                        "    current_price=290.00, ebit0=13279.0, ni0=9178.0, pretax0=11423.0, shares0=711.8,\n"
                        "    bridge=BridgeItems(cash_and_marketable=1193.0, total_debt=39820.0),\n"
                        "    scenarios={'悲观': bear, '基准': base, '乐观': bull},\n"
                        ")\n"
                        "res = run_route_a(cfg)\n"
                        "ps = res['scenarios']['基准']['dcf']['per_share']\n"
                        "print(f'BASE_PER_SHARE={ps:.2f}')\n"
                        "print(format_route_a_markdown(res))\n"
                    )
                    return _resp(tool_calls=[_tc("c1", "write_and_run_model", {"code": model_code})])
                if tool_count == 1:
                    # Echo the real calculated base per-share from stdout into 03_valuation.md so Pre-Stage-4 audit matches
                    tool_out = json.loads([m["content"] for m in msgs if m["role"] == "tool"][-1])
                    stdout_txt = tool_out.get("stdout", "")
                    ps_val = stdout_txt.split("BASE_PER_SHARE=")[1].splitlines()[0].strip()
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c2",
                                "write_stage_artifact",
                                {
                                    "filename": "03_valuation.md",
                                    "content": f"STATUS: OK\n估值路线：A 标准\n基准每股价值：${ps_val}\n",
                                },
                            )
                        ]
                    )
                return _resp("Stage 3 complete")

            if "# 输出结构：03b_critique.md" in user_prompt:
                if not has_tool_results:
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c1",
                                "write_stage_artifact",
                                {
                                    "filename": "03b_critique.md",
                                    "content": (
                                        "STATUS: OK\n"
                                        "## 1. 估值方法与子倍数采信总览表\n"
                                        "| 估值方法 / 子倍数 | 基准结果 | 决策角色 | 偏差方向 | 一句话核心判定 |\n"
                                        "|---|---:|---|---|---|\n"
                                        "| 现金流折现法（DCF） | $250 | 主定价锚 | 双向高敏感 | 适用 |\n"
                                    ),
                                },
                            )
                        ]
                    )
                return _resp("Stage 3B complete")

            if "# 报告结构：04_report.md" in user_prompt:
                if not has_tool_results:
                    return _resp(
                        tool_calls=[
                            _tc(
                                "c1",
                                "write_stage_artifact",
                                {
                                    "filename": "04_report.md",
                                    "content": "## 1. 核心结论\nMcDonald's (MCD) 估值报告\n",
                                },
                            )
                        ]
                    )
                return _resp("Stage 4 complete")

            raise AssertionError(f"Unexpected prompt: {user_prompt[:120]}")

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    with patch("stock_agent.engine.llm_session.AsyncOpenAI", FakeAsyncOpenAI):
        # Phase 1: 1A -> 1B -> 1C -> pause at Checkpoint 1
        await orch._run_sequence(run_id, ["1a", "1b", "1c"], "awaiting_checkpoint_1")
        st1 = orch.store.get_state(run_id)
        assert st1["pipeline_status"] == "awaiting_checkpoint_1"
        assert st1["stages"]["1c"]["artifact_status"] == "OK"

        # Phase 2: 2 -> pause at Checkpoint 2
        await orch._run_sequence(run_id, ["2"], "awaiting_checkpoint_2")
        st2 = orch.store.get_state(run_id)
        assert st2["pipeline_status"] == "awaiting_checkpoint_2"

        # Phase 3: 3 (real Python 03_model.py) -> 3b -> 4 -> completed
        await orch._run_sequence(run_id, ["3", "3b", "4"], "completed")
        st3 = orch.store.get_state(run_id)
        assert st3["pipeline_status"] == "completed"
        assert st3["stages"]["3b"]["artifact_status"] == "OK"
        assert "主定价锚" in orch.store.read_artifact(run_id, "03b_critique.md")
        assert "BASE_PER_SHARE=" in orch.store.read_model_output(run_id)
        assert "McDonald's (MCD)" in orch.store.read_artifact(run_id, "04_report.md")
