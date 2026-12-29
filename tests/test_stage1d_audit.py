"""Tests for Stage 1D QA Audit Agent: coverage dossier, market-blind isolation,
verdict parsing, 1-round automatic rework loop cap, and legacy run backfill.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from stock_agent.config import Settings
from stock_agent.engine.orchestrator import PipelineOrchestrator
from stock_agent.engine.run_store import RunStore
from stock_agent.engine.stage1_audit import build_stage1_coverage_dossier, parse_stage1d_verdict


def test_parse_stage1d_verdict_pass_and_rework() -> None:
    pass_md = (
        "STATUS: OK\n"
        "VERDICT: PASS\n"
        "REWORK_TARGETS: NONE\n"
        "## 1. 审计结论\n全部齐全。\n"
    )
    vp = parse_stage1d_verdict(pass_md)
    assert vp.verdict == "PASS"
    assert vp.targets == []

    rework_md = (
        "STATUS: PARTIAL\n"
        "VERDICT: REWORK\n"
        "REWORK_TARGETS: 1a, 1b\n"
        "## 4. 定向返工指令\n"
        "### REWORK_1A\n补查 FY2024 10-K（0001652044-25-000014）补全搜索点击率。\n"
        "### REWORK_1B\n补查 Q3 业绩 8-K（0001652044-26-000080）EX-99.1 补全 $0.22 股息支付日。\n"
    )
    vr = parse_stage1d_verdict(rework_md)
    assert vr.verdict == "REWORK"
    assert vr.targets == ["1a", "1b"]
    assert "FY2024 10-K" in vr.instructions_by_stage["1a"]
    assert "EX-99.1" in vr.instructions_by_stage["1b"]


def test_stage1_coverage_dossier_is_market_blind_and_flags_unopened_filings(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    edgar_dir = cache_dir / "edgar"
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
                        "form": ["8-K", "10-Q", "10-K", "10-K"],
                        "filingDate": ["2026-10-29", "2026-10-29", "2026-02-05", "2025-02-05"],
                        "reportDate": ["2026-09-30", "2026-09-30", "2025-12-31", "2024-12-31"],
                        "accessionNumber": [
                            "0001652044-26-000080",
                            "0001652044-26-000084",
                            "0001652044-26-000018",
                            "0001652044-25-000014",
                        ],
                        "items": [["2.02"], [], [], []],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "run"
    (run_dir / "logs").mkdir(parents=True)
    # 1A only opened latest 10-K and 10-Q (skipped prior 10-K and Item 2.02 8-K)
    (run_dir / "logs" / "stage_1a.jsonl").write_text(
        json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001652044-26-000018"}}) + "\n"
        + json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001652044-26-000084"}}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "01_data.md").write_text(
        "STATUS: PARTIAL\n标签：多元业务\n|Search clicks|未在本K三年表披露|+6%|\n",
        encoding="utf-8",
    )
    (run_dir / "01_market.md").write_text(
        "STATUS: PARTIAL\n当前股价：$285.76 CANARY_SECRET_PRICE\n|除息日|2026-12-07|实际支付日|缺失|\n",
        encoding="utf-8",
    )

    dossier = build_stage1_coverage_dossier(run_dir, "GOOG", cache_dir, rework_round=0)
    # Strictly market-blind: NEVER leaks stock price or canary secret
    assert "CANARY_SECRET_PRICE" not in dossier
    assert "285.76" not in dossier
    # Flags unopened prior-year 10-K, unopened Item 2.02 8-K, and missing dividend pay date
    assert "0001652044-25-000014" in dossier
    assert "0001652044-26-000080" in dossier
    assert "实际支付日" in dossier


@pytest.mark.asyncio
async def test_stage1d_rework_loop_runs_at_most_once_and_passes_feedback(tmp_path: Path) -> None:
    settings = Settings(llm_api_key="test-key", llm_base_url="https://mock.local/v1", llm_model="mock-gpt")
    orch = PipelineOrchestrator(settings=settings)
    orch.store = RunStore(tmp_path / "runs")
    run = orch.store.create_run("Alphabet", "GOOG")
    run_id = run["run_id"]

    call_counts = {"1a": 0, "1b": 0, "1c": 0, "1d": 0}
    seen_rework_in_1a = False
    seen_rework_in_1b = False

    def _tc(call_id: str, name: str, args: dict) -> SimpleNamespace:
        return SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        )

    def _resp(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls or []))],
        )

    class FakeCompletions:
        async def create(self, **kwargs):
            nonlocal seen_rework_in_1a, seen_rework_in_1b
            msgs = kwargs["messages"]
            user_prompt = msgs[1]["content"]
            has_tool_results = any(m["role"] == "tool" for m in msgs)

            if "# 产物：01a_core.md" in user_prompt:
                if not has_tool_results:
                    call_counts["1a"] += 1
                    if "PATCH_FY24_KPI" in user_prompt:
                        seen_rework_in_1a = True
                        content = "STATUS: OK\n补充后完整的01a_core（含FY23/FY24搜索点击）\n"
                    else:
                        content = "STATUS: PARTIAL\n初版01a_core（缺FY23/FY24搜索点击）\n"
                    return _resp(tool_calls=[_tc("c1", "write_stage_artifact", {"filename": "01a_core.md", "content": content})])
                return _resp("1a done")

            if "# 产物 1：01b_history.md" in user_prompt:
                if not has_tool_results:
                    call_counts["1b"] += 1
                    if "PATCH_DIV_PAYDATE" in user_prompt:
                        seen_rework_in_1b = True
                        mkt = "STATUS: OK\n当前股价：$285.76 CANARY_PRICE\n实际支付日：2026-12-14\n"
                    else:
                        mkt = "STATUS: PARTIAL\n当前股价：$285.76 CANARY_PRICE\n除息日：2026-12-07，实际支付日：缺失\n"
                    return _resp(
                        tool_calls=[
                            _tc("c1", "write_stage_artifact", {"filename": "01b_history.md", "content": "STATUS: OK\n11年历史\n"}),
                            _tc("c2", "write_stage_artifact", {"filename": "01_market.md", "content": mkt}),
                        ]
                    )
                return _resp("1b done")

            if "# 产物：01_data.md" in user_prompt:
                assert "CANARY_PRICE" not in user_prompt
                tool_count = sum(1 for m in msgs if m["role"] == "tool")
                if tool_count == 0:
                    call_counts["1c"] += 1
                    return _resp(tool_calls=[_tc("c1", "run_python_verification", {"code": "print('OK')"})])
                if tool_count == 1:
                    ver = "V2_REWORKED" if call_counts["1c"] >= 2 else "V1_INITIAL"
                    return _resp(
                        tool_calls=[
                            _tc("c2", "write_stage_artifact", {"filename": "01_data.md", "content": f"STATUS: OK\n{ver}\n"})
                        ]
                    )
                return _resp("1c done")

            if "# 产物：01d_audit.md" in user_prompt:
                # Strict market-blind isolation for 1D!
                assert "CANARY_PRICE" not in user_prompt
                if not has_tool_results:
                    call_counts["1d"] += 1
                    # Even if 1D outputs REWORK on both rounds, orchestrator MUST cap at 1 rework round!
                    if call_counts["1d"] == 1:
                        audit_md = (
                            "STATUS: PARTIAL\nVERDICT: REWORK\nREWORK_TARGETS: 1a, 1b\n"
                            "## 4. 定向返工指令\n"
                            "### REWORK_1A\nPATCH_FY24_KPI\n"
                            "### REWORK_1B\nPATCH_DIV_PAYDATE\n"
                        )
                    else:
                        assert "第 2 轮" in user_prompt
                        audit_md = "STATUS: OK\nVERDICT: REWORK\nREWORK_TARGETS: 1a\n"
                    return _resp(
                        tool_calls=[_tc("c1", "write_stage_artifact", {"filename": "01d_audit.md", "content": audit_md})]
                    )
                return _resp("1d done")

            raise AssertionError(f"Unexpected prompt: {user_prompt[:120]}")

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    with patch("stock_agent.engine.llm_session.AsyncOpenAI", FakeAsyncOpenAI):
        await orch._run_sequence(run_id, ["1a", "1b", "1c", "1d"], "awaiting_checkpoint_1", allow_stage1_rework=True)

    st = orch.store.get_state(run_id)
    assert st["pipeline_status"] == "awaiting_checkpoint_1"
    assert st["stage1_rework_rounds"] == 1
    assert call_counts == {"1a": 2, "1b": 2, "1c": 2, "1d": 2}
    assert seen_rework_in_1a is True
    assert seen_rework_in_1b is True
    assert "V2_REWORKED" in orch.store.read_artifact(run_id, "01_data.md")
    assert "2026-12-14" in orch.store.read_artifact(run_id, "01_market.md")
    # Round 1 audit report is archived under logs/01d_audit_round1.md
    r1_archive = orch.store.run_dir(run_id) / "logs" / "01d_audit_round1.md"
    assert r1_archive.exists()
    assert "PATCH_FY24_KPI" in r1_archive.read_text(encoding="utf-8")


def test_run_store_backfills_1d_for_legacy_runs(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run = store.create_run("McDonald's", "MCD")
    run_id = run["run_id"]
    # Simulate a legacy state.json created before 1d existed
    sp = store.state_path(run_id)
    raw = json.loads(sp.read_text(encoding="utf-8"))
    raw["stages"].pop("1d", None)
    raw.pop("stage1_rework_rounds", None)
    sp.write_text(json.dumps(raw), encoding="utf-8")

    loaded = store.get_state(run_id)
    assert "1d" in loaded["stages"]
    assert loaded["stages"]["1d"]["status"] == "pending"
    assert loaded["stage1_rework_rounds"] == 0
