"""Tests for Stage 1D QA Audit Agent: coverage dossier, market-blind isolation,
verdict parsing, conditional 2-round automatic rework loop, and legacy run backfill.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from stock_agent.config import Settings
from stock_agent.engine.company_library import CompanyLibrary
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
    orch.library = CompanyLibrary(tmp_path / "library", tmp_path / ".cache")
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


@pytest.mark.asyncio
async def test_stage1d_conditional_round2_unlocks_only_on_hard_flags(tmp_path: Path) -> None:
    """When deterministic hard flags remain after Round 1, Round 2 unlocks and hard-caps at 2 rounds."""
    settings = Settings(llm_api_key="test-key", llm_base_url="https://mock.local/v1", llm_model="mock-gpt")
    orch = PipelineOrchestrator(settings=settings)
    orch.store = RunStore(tmp_path / "runs")
    orch.library = CompanyLibrary(tmp_path / "library", tmp_path / ".cache")
    run = orch.store.create_run("Alphabet", "GOOG")
    run_id = run["run_id"]

    call_counts = {"1a": 0, "1b": 0, "1c": 0, "1d": 0}
    seen_round2_prompt = False
    seen_round3_prompt = False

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
            nonlocal seen_round2_prompt, seen_round3_prompt
            msgs = kwargs["messages"]
            user_prompt = msgs[1]["content"]
            has_tool_results = any(m["role"] == "tool" for m in msgs)

            if "# 产物：01a_core.md" in user_prompt:
                if not has_tool_results:
                    call_counts["1a"] += 1
                    content = f"STATUS: OK\n标签：多元业务\n第 {call_counts['1a']} 版 01a_core\n"
                    return _resp(tool_calls=[_tc("c1", "write_stage_artifact", {"filename": "01a_core.md", "content": content})])
                return _resp("1a done")

            if "# 产物 1：01b_history.md" in user_prompt:
                if not has_tool_results:
                    call_counts["1b"] += 1
                    return _resp(
                        tool_calls=[
                            _tc("c1", "write_stage_artifact", {"filename": "01b_history.md", "content": "STATUS: OK\n11年历史\n"}),
                            _tc("c2", "write_stage_artifact", {"filename": "01_market.md", "content": "STATUS: OK\n当前股价：$285.76\n"}),
                        ]
                    )
                return _resp("1b done")

            if "# 产物：01_data.md" in user_prompt:
                tool_count = sum(1 for m in msgs if m["role"] == "tool")
                if tool_count == 0:
                    call_counts["1c"] += 1
                    return _resp(tool_calls=[_tc("c1", "run_python_verification", {"code": "print('OK')"})])
                if tool_count == 1:
                    # Rounds 1 & 2 leave the hard flag unresolved (多元业务 without segment table);
                    # Round 3 (2nd rework) finally adds the segment table.
                    if call_counts["1c"] <= 2:
                        data_md = f"STATUS: PARTIAL\n标签：多元业务\nV{call_counts['1c']} 缺分部表\n"
                    else:
                        data_md = (
                            "STATUS: OK\n标签：多元业务\nV3 已补全\n"
                            "|分部|收入占比|营业利润率|\n|---|---|---|\n|Cloud|15%|18%|\n"
                        )
                    return _resp(
                        tool_calls=[_tc("c2", "write_stage_artifact", {"filename": "01_data.md", "content": data_md})]
                    )
                return _resp("1c done")

            if "# 产物：01d_audit.md" in user_prompt:
                if not has_tool_results:
                    call_counts["1d"] += 1
                    if call_counts["1d"] == 1:
                        audit_md = (
                            "STATUS: PARTIAL\nVERDICT: REWORK\nREWORK_TARGETS: 1a\n"
                            "## 4. 定向返工指令\n### REWORK_1A\n补全分部表（第1轮）\n"
                        )
                    elif call_counts["1d"] == 2:
                        # Hard flag still present -> banner unlocks Round 2
                        assert "已解锁最终第 2 轮返工权限" in user_prompt
                        seen_round2_prompt = True
                        audit_md = (
                            "STATUS: PARTIAL\nVERDICT: REWORK\nREWORK_TARGETS: 1a\n"
                            "## 4. 定向返工指令\n### REWORK_1A\n仍缺分部表（第2轮）\n"
                        )
                    else:
                        # Round 3 (after 2 rework rounds): hard cap enforced even if LLM outputs REWORK
                        assert "已达最大 2 轮返工上限" in user_prompt
                        seen_round3_prompt = True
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
    assert st["stage1_rework_rounds"] == 2
    assert call_counts == {"1a": 3, "1b": 1, "1c": 3, "1d": 3}
    assert seen_round2_prompt is True
    assert seen_round3_prompt is True
    assert "V3 已补全" in orch.store.read_artifact(run_id, "01_data.md")
    logs_dir = orch.store.run_dir(run_id) / "logs"
    assert (logs_dir / "01d_audit_round1.md").exists()
    assert (logs_dir / "01d_audit_round2.md").exists()


def test_sec_items_string_parsing_8k_exhibit_and_dividend_only_detection(tmp_path: Path) -> None:
    """Real SEC JSON uses comma-separated strings for `items`; audit & library must detect
    unopened post-BS 8-Ks, dividend-only probes on bond 8-Ks, unchecked substantive EX-99.1,
    cumulative rework logs, and compact MSFT-style table headers without false positives.
    """
    from stock_agent.data.sec_edgar import parse_sec_items
    from stock_agent.engine.company_library import _latest_sec_filings_from_submissions
    from stock_agent.engine.stage1_audit import evaluate_stage1_hard_flags

    assert parse_sec_items("1.01,7.01,9.01") == ["1.01", "7.01", "9.01"]
    assert parse_sec_items(["2.02", "9.01"]) == ["2.02", "9.01"]
    assert parse_sec_items("") == []

    subs = {
        "filings": {
            "recent": {
                "form": ["8-K", "8-K", "8-K", "10-Q", "10-K"],
                "filingDate": ["2026-12-16", "2026-11-04", "2026-10-28", "2026-10-28", "2026-07-29"],
                "reportDate": ["2026-12-16", "2026-10-29", "2026-10-28", "2026-09-30", "2026-06-30"],
                "accessionNumber": [
                    "0001193125-26-498548",
                    "0001193125-26-447173",
                    "0001193125-26-436149",
                    "0001193125-26-436133",
                    "0001193125-26-323660",
                ],
                # Real SEC string format!
                "items": ["1.01,7.01,9.01", "8.01,9.01", "8.01,9.01", "", ""],
            }
        }
    }

    latest = _latest_sec_filings_from_submissions(subs)
    assert latest["8-K-material"]["accession"] == "0001193125-26-498548"
    assert "1.01" in latest["8-K-material"]["items"]
    assert latest["8-K-801"]["accession"] == "0001193125-26-498548"

    lib_dir = tmp_path / "library"
    (lib_dir / "_global").mkdir(parents=True)
    sec_dir = lib_dir / "MSFT" / "sec"
    sec_dir.mkdir(parents=True)
    (lib_dir / "_global" / "company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"}}),
        encoding="utf-8",
    )
    (sec_dir / "submissions_0000789019.json").write_text(json.dumps(subs), encoding="utf-8")
    # Cached 8-K cover for 436149 mentioning recast segment financials in Exhibit 99.1
    (sec_dir / "text_0000789019_000119312526436149_msft-20261028.htm.txt").write_text(
        "FORM 8-K\nItem 8.01. Other Events\nThe Company is filing this Form 8-K to recast our segment reporting "
        "for each of the three years in Exhibit 99.1.\n",
        encoding="utf-8",
    )
    # Cached 8-K cover for 447173 mentioning $25B senior notes issuance
    (sec_dir / "text_0000789019_000119312526447173_d178557d8k.htm.txt").write_text(
        "FORM 8-K\nItem 8.01. Other Events\nOn October 29, 2026, the Company entered into an Underwriting Agreement "
        "for the issuance of $25,000,000,000 aggregate principal amount of Senior Notes due 2028-2066.\n",
        encoding="utf-8",
    )

    run_dir = tmp_path / "run"
    (run_dir / "logs").mkdir(parents=True)
    # Round 0 archived log searched leases & taxes and read 436149 cover (but NOT EX-99.1)
    (run_dir / "logs" / "stage_1a_prev_1.jsonl").write_text(
        json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001193125-26-436149", "query": "Item 8.01"}}) + "\n"
        + json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001193125-26-323660", "query": "operating leases"}}) + "\n"
        + json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001193125-26-323660", "query": "income tax"}}) + "\n",
        encoding="utf-8",
    )
    # Current log for 1B ONLY searched "dividend" on the $25B bond 8-K (447173)
    (run_dir / "logs" / "stage_1b.jsonl").write_text(
        json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001193125-26-447173", "query": "dividend"}}) + "\n",
        encoding="utf-8",
    )
    # Compact MSFT-style headers (must NOT trigger false-positive segment or debt hard flags)
    (run_dir / "01_data.md").write_text(
        "STATUS: OK\n标签：多元业务\n"
        "|分部名称|FY24 收入/占比/同比/营业利润/率|FY25|\n|---|---|---|\n|Cloud|100/50%/10%/40/40%|120/55%/20%/50/42%|\n"
        "|债务(去重)|53,461|85,145|76,240|72,178|63,327|58,146|49,781|47,237|44,937|43,151|40,294|\n",
        encoding="utf-8",
    )

    dossier = build_stage1_coverage_dossier(run_dir, "MSFT", tmp_path / ".cache", rework_round=0, library_dir=lib_dir)
    hard_flags = evaluate_stage1_hard_flags(run_dir, "MSFT", tmp_path / ".cache", library_dir=lib_dir)

    # 1. Unopened post-BS Item 1.01 (498548) -> hard flag
    assert any("0001193125-26-498548" in f and "未打开" in f for f in hard_flags)
    # 2. Dividend-only search on post-BS bond 8-K (447173) -> hard flag + bond advisory
    assert any("0001193125-26-447173" in f and "仅做过分红关键词检索" in f for f in hard_flags)
    assert "资产负债表日后新发债提醒" in dossier
    # 3. 436149 cover mentions recast segment Exhibit 99.1 without exhibit check -> hard flag
    assert any("0001193125-26-436149" in f and "EX-99.1 未核查" in f for f in hard_flags)
    # 4. Compact segment header must NOT trigger false positive
    assert not any("缺少多期分部业绩表" in f for f in hard_flags)
    # 5. Cumulative archived log preserves Round 0 lease & tax topic searches
    assert "|融资/经营租赁 (Leases/ROU)|✅ 已检索|" in dossier
    assert "|税务与一次性税项 (Income Taxes)|✅ 已检索|" in dossier

    # Once Stage 1 checks EX-99.1 on 436149 and substantively reads 447173 & 498548, all hard flags clear!
    (run_dir / "logs" / "stage_1a.jsonl").write_text(
        json.dumps({"tool": "sec_list_filing_documents", "args": {"accession_number": "0001193125-26-436149"}}) + "\n"
        + json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001193125-26-447173", "query": "Item 8.01"}}) + "\n"
        + json.dumps({"tool": "sec_search_filing", "args": {"accession_number": "0001193125-26-498548", "query": "Item 1.01"}}) + "\n",
        encoding="utf-8",
    )
    assert evaluate_stage1_hard_flags(run_dir, "MSFT", tmp_path / ".cache", library_dir=lib_dir) == []


@pytest.mark.asyncio
async def test_sec_search_filing_8k_returns_exhibit_hint_and_summary_preview(tmp_path: Path) -> None:
    """When searching an 8-K cover with 0 hits (e.g. 'dividend' on a bond 8-K) or referencing EX-99.1,
    SECEdgarClient.search_filing returns `exhibit_hint` and `filing_summary_preview`.
    """
    from stock_agent.data.sec_edgar import CompanyInfo, SECEdgarClient

    lib_dir = tmp_path / "library"
    sec_dir = lib_dir / "MSFT" / "sec"
    sec_dir.mkdir(parents=True)
    (sec_dir / "text_0000789019_000119312526447173_d178557d8k.htm.txt").write_text(
        "UNITED STATES SEC\nFORM 8-K\nItem 8.01 Other Events\nIssuance of $25B Senior Notes.\n"
        "Item 9.01 Exhibits: Exhibit 99.1 Press Release.\n",
        encoding="utf-8",
    )

    client = SECEdgarClient("TestAgent test@example.com", tmp_path / ".cache", library_dir=lib_dir, ticker="MSFT")
    fake_info = CompanyInfo(cik="0000789019", cik_int=789019, ticker="MSFT", name="Microsoft Corp")
    with patch.object(client, "lookup_company", return_value=fake_info):
        res = await client.search_filing(
            "MSFT",
            "0001193125-26-447173",
            "dividend",
            document="d178557d8k.htm",
        )
    assert res["match_count"] == 0
    assert "exhibit_hint" in res and "Exhibit 99.1" in res["exhibit_hint"]
    assert "filing_summary_preview" in res and "$25B Senior Notes" in res["filing_summary_preview"]


@pytest.mark.asyncio
async def test_llm_stream_idle_timeout_retries_and_recovers(tmp_path: Path) -> None:
    """Mid-stream proxy stall must abort promptly via idle_timeout_s, close stream, emit warning, and recover."""
    import asyncio
    from stock_agent.engine.llm_session import IsolatedStageSession

    events: list[dict] = []

    async def _on_event(ev: dict) -> None:
        events.append(ev)

    settings = Settings(llm_api_key="test-key", llm_base_url="https://mock.local/v1", llm_model="mock-gpt")
    sess = IsolatedStageSession(
        stage_id="1b",
        company="McDonald's",
        ticker="MCD",
        run_dir=tmp_path,
        settings=settings,
        on_event=_on_event,
    )

    closed_streams = 0
    attempts = 0

    class StalledStream:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self._step += 1
            if self._step == 1:
                return SimpleNamespace(
                    usage=None,
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="partial...", tool_calls=None))],
                )
            await asyncio.Event().wait()  # Simulate hung CDN/proxy stream
            raise StopAsyncIteration

        async def close(self) -> None:
            nonlocal closed_streams
            closed_streams += 1

    class HealthyStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
                choices=[SimpleNamespace(delta=SimpleNamespace(content="recovered ok", tool_calls=None))],
            )

        async def close(self) -> None:
            nonlocal closed_streams
            closed_streams += 1

    class FakeCompletions:
        async def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            return StalledStream() if attempts == 1 else HealthyStream()

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    with patch("stock_agent.engine.llm_session.asyncio.sleep", return_value=None):
        content, tcs, usage = await sess._call_completion_with_retry(
            fake_client,
            {"model": "mock-gpt", "messages": [], "stream": True},
            max_attempts=3,
            first_byte_timeout_s=0.2,
            idle_timeout_s=0.05,
            turn_timeout_s=1.0,
        )

    assert attempts == 2
    assert closed_streams == 2
    assert content == "recovered ok"
    assert tcs == []
    assert usage == (11, 7, 18)
    assert any(e.get("type") == "warning" and "流式响应空闲超时" in e.get("message", "") for e in events)


def test_stage3_peg_pegy_forward_pe_autofill_and_input_audit(tmp_path: Path) -> None:
    """Verify Route A automatically computes PEG/PEGY, auto-fills Forward PE with Y1 EPS,
    and audit_stage3_inputs_vs_upstream catches all 6 omission/mismatch classes.
    """
    from datetime import date
    from stock_agent.engine.valuation_core import (
        BridgeItems,
        PaidDividend,
        RouteAConfig,
        ScenarioParamsA,
        audit_stage3_inputs_vs_upstream,
        export_route_a_facts,
        format_route_a_markdown,
        run_route_a,
    )

    bridge = BridgeItems(cash_and_marketable=5000.0, total_debt=10000.0)
    scens = {
        "悲观": ScenarioParamsA("悲观", 0.06, 0.04, 0.25, 0.20, 0.24, 0.20, 0.20, 0.20, 0.30, 0.004, 0.055, 1.0, 0.095, 0.09, 0.025, 18.0, existing_debt_rate=0.0125),
        "基准": ScenarioParamsA("基准", 0.12, 0.08, 0.30, 0.22, 0.30, 0.27, 0.25, 0.20, 0.30, 0.003, 0.055, 1.0, 0.095, 0.09, 0.035, 24.0, existing_debt_rate=0.0125),
        "乐观": ScenarioParamsA("乐观", 0.16, 0.10, 0.35, 0.25, 0.33, 0.30, 0.28, 0.19, 0.30, 0.002, 0.052, 1.0, 0.095, 0.09, 0.040, 28.0, existing_debt_rate=0.0125),
    }

    # Intentionally omit EV multiples, P/FCF, pretax0, paid_dividends, aaa_bond_yield, exog_growth, cash_interest_rate
    cfg_bad = RouteAConfig(
        company="DemoCorp",
        ticker="DEMO",
        currency="USD",
        start_date=date(2026, 9, 30),
        price_date=date(2026, 12, 30),
        current_price=180.0,
        ebit0=10000.0,
        ni0=7500.0,
        pretax0=None,
        shares0=1000.0,
        bridge=bridge,
        scenarios=scens,
        paid_dividends=[],
        aaa_bond_yield=None,
        relative_multiples={
            "历史PE中位数": (25.0, 7.5),
            "同业远期PE中位数": (20.0, None),  # auto-fills with base Y1 EPS!
        },
        ev_relative_multiples={},
    )
    res_bad = run_route_a(cfg_bad)
    md_bad = format_route_a_markdown(res_bad)

    # 1. Forward PE auto-filled with Y1 EPS (not N/A!)
    fwd_row = next(r for r in res_bad["relative"] if r["label"] == "同业远期PE中位数")
    y1_eps = res_bad["scenarios"]["基准"]["sh"]["rows"][0]["eps"]
    assert fwd_row["implied_ps"] == pytest.approx(20.0 * y1_eps, rel=1e-6)

    # 2. PEG 1.0x and PEGY 1.0x automatically computed and rendered
    assert res_bad["peg"]["current_peg"] is not None and res_bad["peg"]["current_peg"] > 0
    assert res_bad["peg"]["current_pegy"] is not None and res_bad["peg"]["current_pegy"] > 0
    assert "PEG 1.0x 基准" in md_bad
    assert "PEGY 1.0x 基准" in md_bad

    # 3. Audit catches all upstream omissions
    (tmp_path / "01_data.md").write_text(
        "# 3. 核心历史\n|项目|TTM|\n|---|---:|\n|税前利润|9,400|\n融资租赁占总债务 >20%\n"
        "# 7. 历史估值、同业及折现率输入\n"
        "|倍数|FY25|中位数|\n|---|---:|---:|\n|PE|24.0|25.0|\n|P/FCF|26.0|27.0|\n"
        "|公司|远期PE|P/FCF|EV/EBIT|EV/收入|\n|---|---:|---:|---:|---:|\n"
        "|PEER1|20.0|22.0|18.0|5.0|\n|中位数|20.0|22.0|18.0|5.0|\n"
        "长期优质公司债 AAA 5.65%\n",
        encoding="utf-8",
    )
    (tmp_path / "01_market.md").write_text(
        "最新资产负债表日后已付分红：$1.00，实际支付日：2026-12-15\n",
        encoding="utf-8",
    )
    (tmp_path / "02_assumptions.md").write_text(
        "|参数|历史参考|悲观|基准|乐观|推导依据|\n|---|---|---|---|---|---|\n"
        "|前/后5年非再投资增长率|—|0%/0%|2.0%/1.0%|3%/2%|提价|\n"
        "|现金及有价证券收益率|—|3.5%|4.0%|4.2%|利息|\n"
        "|存量债实际利率：债券/融资租赁|1.25% / 3.8%|同左|同左|同左|分列|\n",
        encoding="utf-8",
    )
    export_route_a_facts(res_bad, tmp_path / "03_facts.json")
    warns = audit_stage3_inputs_vs_upstream(tmp_path)
    joined = "\n".join(warns)
    assert "EV/EBIT" in joined
    assert "EV/收入" in joined
    assert "P/FCF" in joined
    assert "pretax0" in joined
    assert "paid_dividends" in joined
    assert "aaa_bond_yield" in joined
    assert "exog_growth1/2" in joined
    assert "cash_interest_rate" in joined
    assert "existing_debt_rate 疑似未加权" in joined

    # 4. Once all fields are properly passed, audit returns 0 warnings!
    scens_ok = {
        k: ScenarioParamsA(
            v.name, v.g1, v.g2, v.ri1, v.ri2, v.roiic1, v.roiic2, v.roiic_term,
            v.tax_rate, v.payout_ratio, v.sbc_dilution_rate, v.marginal_debt_rate,
            v.target_debt_to_ebit, v.ke, v.wacc, v.g_term, v.exit_pe,
            existing_debt_rate=0.0295, exog_growth1=0.02, exog_growth2=0.01, cash_interest_rate=0.04,
        )
        for k, v in scens.items()
    }
    cfg_ok = RouteAConfig(
        company="DemoCorp",
        ticker="DEMO",
        currency="USD",
        start_date=date(2026, 9, 30),
        price_date=date(2026, 12, 30),
        current_price=180.0,
        ebit0=10000.0,
        ni0=7500.0,
        pretax0=9400.0,
        shares0=1000.0,
        bridge=bridge,
        scenarios=scens_ok,
        paid_dividends=[PaidDividend(1.0, date(2026, 12, 15))],
        aaa_bond_yield=0.0565,
        relative_multiples={
            "历史PE中位数": (25.0, 7.5),
            "同业远期PE中位数": (20.0, None),
            "历史P/FCF中位数": (27.0, 7.0),
            "同业P/FCF中位数": (22.0, 7.0),
        },
        ev_relative_multiples={
            "同业EV/EBIT中位数": (18.0, 10000.0),
            "同业EV/收入中位数": (5.0, 25000.0),
        },
    )
    res_ok = run_route_a(cfg_ok)
    export_route_a_facts(res_ok, tmp_path / "03_facts.json")
    assert audit_stage3_inputs_vs_upstream(tmp_path) == []
