"""Stage-scoped OpenAI tool schemas and isolated executors."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from stock_agent.config import Settings
from stock_agent.data.fred import FREDClient
from stock_agent.data.market import MarketDataClient
from stock_agent.data.sec_edgar import SECEdgarClient
from stock_agent.data.web_search import WebSearchClient
from stock_agent.engine.company_library import CompanyLibrary
from stock_agent.engine.stages import STAGES, detect_market_leak


MAX_TOOL_OUTPUT_CHARS = 36000

_ROUTE_PATTERNS = (
    re.compile(r"估值路线\s*[：:]\s*([ABCD])\b"),
    re.compile(r"路线\s*([ABCD])\s*[（(]?\s*(?:标准|金融|不动产|高增长)"),
    re.compile(r"\b([ABCD])\s*[（(]?\s*(?:标准|金融|不动产|高增长)"),
)

_RETENTION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("期末股本", ("期末股本", "期末流通股")),
    ("回购金额", ("回购额", "回购金额", "股票回购", "股份回购")),
    ("现金分红", ("现金分红", "股息支付", "分红总额", "支付分红")),
    ("每股分红/DPS", ("每股分红", "DPS")),
    ("年均净股本缩减率", ("净股本缩减", "净缩股", "股本缩减率")),
)


def _detect_assumptions_route(run_dir: Path) -> str | None:
    """Detect the chosen valuation route (A/B/C/D) from 02_assumptions.md."""
    fp = run_dir / "02_assumptions.md"
    if not fp.exists():
        return None
    head = "\n".join(fp.read_text(encoding="utf-8", errors="replace").splitlines()[:15])
    for pat in _ROUTE_PATTERNS:
        m = pat.search(head)
        if m:
            return m.group(1)
    return None


def _code_calls_any_function(code: str, func_names: set[str]) -> bool | None:
    """Return True if valid Python code contains an executable Call to any name in func_names; None on SyntaxError."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in func_names:
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr in func_names:
                return True
    return False


def _check_1c_retention(run_dir: Path, merged_md: str) -> list[str]:
    """Check whether Stage 1C dropped 1B shareholder-return columns or 1A segment breakdown tables."""
    merged_table_lines = [ln for ln in merged_md.splitlines() if ln.lstrip().startswith("|")]
    merged_table_text = "\n".join(merged_table_lines)
    dropped: list[str] = []

    hist_path = run_dir / "01b_history.md"
    if hist_path.exists():
        hist_md = hist_path.read_text(encoding="utf-8", errors="replace")
        hist_table_lines = [ln for ln in hist_md.splitlines() if ln.lstrip().startswith("|")]
        if hist_table_lines:
            hist_table_text = "\n".join(hist_table_lines)
            for label, aliases in _RETENTION_GROUPS:
                present_in_1b = any(a in hist_table_text for a in aliases)
                present_in_1c = any(a in merged_table_text for a in aliases)
                if present_in_1b and not present_in_1c:
                    dropped.append(label)

    # Also ensure 1C does not collapse 1A's multi-year segment / disaggregated revenue tables
    core_path = run_dir / "01a_core.md"
    if core_path.exists():
        core_md = core_path.read_text(encoding="utf-8", errors="replace")
        core_table_lines = [ln for ln in core_md.splitlines() if ln.lstrip().startswith("|")]
        if core_table_lines:
            core_table_text = "\n".join(core_table_lines)
            has_seg_1a = ("分部" in core_table_text) and (
                ("营业利润率" in core_table_text) or ("收入占比" in core_table_text)
            )
            has_seg_1c = ("分部" in merged_table_text) and (
                ("营业利润率" in merged_table_text) or ("收入占比" in merged_table_text)
            )
            if has_seg_1a and not has_seg_1c:
                dropped.append("分部业绩表(收入占比/营业利润率)")

            has_prod_1a = any(k in core_table_text for k in ("产品/服务", "细分收入", "产品线", "业务线"))
            has_prod_1c = any(k in merged_table_text for k in ("产品/服务", "细分收入", "产品线", "业务线"))
            if has_prod_1a and not has_prod_1c:
                dropped.append("细分产品/服务收入表")

    return dropped


def _check_stage2_segment_rollup(run_dir: Path, assumptions_md: str) -> str | None:
    """Require a bottom-up segment EBIT roll-up table in Stage 2 when 01_data.md is tagged 多元业务 with segments."""
    data_path = run_dir / "01_data.md"
    if not data_path.exists():
        return None
    data_md = data_path.read_text(encoding="utf-8", errors="replace")
    if "多元业务" not in data_md:
        return None
    data_tables = "\n".join(ln for ln in data_md.splitlines() if ln.lstrip().startswith("|"))
    has_seg_data = ("分部" in data_tables) and (
        ("营业利润率" in data_tables) or ("收入占比" in data_tables)
    )
    if not has_seg_data:
        return None

    assump_tables = "\n".join(ln for ln in assumptions_md.splitlines() if ln.lstrip().startswith("|"))
    has_rollup = ("分部" in assump_tables) and any(
        kw in assump_tables for kw in ("第5年", "第 5 年", "CAGR", "预测收入", "预测EBIT", "预测营业利润", "汇总")
    )
    if not has_rollup:
        return (
            "REJECTED: 01_data.md 标有「多元业务」且包含多期分部业绩表，但 02_assumptions.md 缺少"
            "「## B0. 分部增长与营业利润汇总」表格。请先按分部推导第 5 年收入与营业利润并汇总反算"
            "基准前 5 年整体 EBIT 增速（战略亏损分部不按永续扩大亏损），再调用 write_stage_artifact 重新写入。"
        )
    return None


def _truncate_json(payload: Any, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(text) <= max_chars:
        return text
    return (
        text[: max_chars - 200]
        + f"\n... [TRUNCATED: total {len(text)} chars. Narrow your query or request specific metrics.]"
    )


TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "sec_lookup_company": {
        "type": "function",
        "function": {
            "name": "sec_lookup_company",
            "description": "Look up a US public company on SEC EDGAR by stock ticker to get CIK, legal name, SIC industry, and fiscal year end.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "US stock ticker symbol, e.g. MCD, AAPL"},
                },
                "required": ["ticker"],
            },
        },
    },
    "sec_list_filings": {
        "type": "function",
        "function": {
            "name": "sec_list_filings",
            "description": "List recent SEC EDGAR statutory filings (10-K, 10-Q, 8-K, DEF 14A) with filing dates, report dates, accession numbers, and direct SEC URLs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "US stock ticker symbol"},
                    "forms": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filing types to include, e.g. ['10-K', '10-Q', '8-K']",
                    },
                    "limit": {"type": "integer", "description": "Max number of filings to return (default 25)"},
                },
                "required": ["ticker"],
            },
        },
    },
    "sec_list_filing_documents": {
        "type": "function",
        "function": {
            "name": "sec_list_filing_documents",
            "description": "List all HTML/text documents and exhibits inside a specific SEC filing (use this to locate 8-K earnings release exhibits like EX-99.1).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "accession_number": {"type": "string", "description": "SEC accession number, e.g. 0000063908-25-000012"},
                },
                "required": ["ticker", "accession_number"],
            },
        },
    },
    "sec_get_financial_facts": {
        "type": "function",
        "function": {
            "name": "sec_get_financial_facts",
            "description": "Extract structured multi-year annual (up to 11+ years) and quarterly/YTD US-GAAP financial facts directly from SEC EDGAR XBRL companyfacts with exact form, filing date, and accession number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "years": {"type": "integer", "description": "Number of annual fiscal years to extract (default 11)"},
                    "include_quarterly": {"type": "boolean", "description": "Include 10-Q quarterly and YTD numbers for TTM calculation (default true)"},
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of metrics (e.g. ['revenue', 'operating_income', 'net_income', 'diluted_eps', 'diluted_shares', 'operating_cash_flow', 'capex', 'cash_and_equivalents', 'long_term_debt', 'short_term_debt']). Omit to fetch all core metrics.",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    "sec_search_filing": {
        "type": "function",
        "function": {
            "name": "sec_search_filing",
            "description": "Search inside a specific SEC filing (10-K, 10-Q, or 8-K exhibit) for a phrase (e.g. 'segment', 'non-GAAP', 'operating lease', 'pension', 'equity method', 'restructuring', 'guidance', 'repurchase') and return excerpts with preserved tables.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "accession_number": {"type": "string"},
                    "query": {"type": "string", "description": "Case-insensitive keyword or phrase to locate in the filing"},
                    "document": {"type": "string", "description": "Optional specific filename/exhibit from sec_list_filing_documents (defaults to primary document)"},
                    "max_matches": {"type": "integer", "description": "Maximum excerpts to return (default 5)"},
                },
                "required": ["ticker", "accession_number", "query"],
            },
        },
    },
    "sec_read_filing_excerpt": {
        "type": "function",
        "function": {
            "name": "sec_read_filing_excerpt",
            "description": "Read a contiguous text window of an SEC filing or exhibit starting at a character offset (use offsets returned by sec_search_filing to read surrounding tables in full).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "accession_number": {"type": "string"},
                    "offset": {"type": "integer", "description": "Start character offset (default 0)"},
                    "length": {"type": "integer", "description": "Number of characters to read (500-20000, default 10000)"},
                    "document": {"type": "string", "description": "Optional exhibit filename"},
                },
                "required": ["ticker", "accession_number"],
            },
        },
    },
    "sec_fulltext_search": {
        "type": "function",
        "function": {
            "name": "sec_fulltext_search",
            "description": "Search across all of a company's SEC filings (10-K, 10-Q, 8-K) using SEC EDGAR full-text search index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "query": {"type": "string"},
                    "forms": {"type": "array", "items": {"type": "string"}},
                    "limit": {"type": "integer"},
                },
                "required": ["ticker", "query"],
            },
        },
    },
    "fred_get_yields": {
        "type": "function",
        "function": {
            "name": "fred_get_yields",
            "description": "Fetch latest US 10-Year Treasury yield (DGS10), Moody's Seasoned Aaa/Baa Corporate Bond Yields (AAA, BAA), ICE BofA AAA Effective Yield from FRED, PLUS Prof. Damodaran's latest US Implied Equity Risk Premium (ERP) from NYU Stern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "extra_series": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional additional FRED series IDs",
                    },
                },
            },
        },
    },
    "market_get_snapshot": {
        "type": "function",
        "function": {
            "name": "market_get_snapshot",
            "description": "Fetch current stock price, market cap, Beta, valuation multiples, dividend yield, and recent dividends paid (including dividends after the latest balance sheet date) from Yahoo Finance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "since_date": {
                        "type": "string",
                        "description": "Latest balance sheet date YYYY-MM-DD to filter subsequent dividends paid",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    "market_get_historical_prices": {
        "type": "function",
        "function": {
            "name": "market_get_historical_prices",
            "description": "Fetch historical fiscal year-end stock prices (up to 12 years) for calculating historical year-end valuation multiples (PE, P/FCF, P/B, EV/Sales).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "years": {"type": "integer", "description": "Number of years (default 12)"},
                    "fiscal_year_end_month": {"type": "integer", "description": "Fiscal year-end calendar month 1-12 (default 12)"},
                },
                "required": ["ticker"],
            },
        },
    },
    "market_get_peers": {
        "type": "function",
        "function": {
            "name": "market_get_peers",
            "description": "Fetch consistent same-date valuation multiples, margins, ROE, growth, and Beta for 3-5 peer companies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tickers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 3-5 peer stock tickers",
                    },
                },
                "required": ["tickers"],
            },
        },
    },
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for industry TAM, competitive landscape, credit ratings, ERP benchmarks, or management guidance. In Stage 2, queries about target stock price/market cap/multiples are strictly blocked.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "description": "Max results (default 6)"},
                },
                "required": ["query"],
            },
        },
    },
    "run_python_verification": {
        "type": "function",
        "function": {
            "name": "run_python_verification",
            "description": "Execute a Python script in an isolated verification directory to recalculate TTM, FCF, margins, effective tax rates, 3/5/10Y CAGRs, normalized profit, EPS*shares checks, and net debt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete self-contained Python 3 script to run"},
                },
                "required": ["code"],
            },
        },
    },
    "write_and_run_model": {
        "type": "function",
        "function": {
            "name": "write_and_run_model",
            "description": "Save the COMPLETE, self-contained valuation model to 03_model.py and immediately execute it using Python 3 (with stock_agent.engine.valuation_core, numpy, scipy, pandas available). Never overwrite 03_model.py with a stub or sanity-check snippet — use run_python_scratch for quick side checks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete reproducible Python 3 source code for 03_model.py"},
                },
                "required": ["code"],
            },
        },
    },
    "run_python_scratch": {
        "type": "function",
        "function": {
            "name": "run_python_scratch",
            "description": "Run an ad-hoc Python diagnostic or cross-check snippet in Stage 3 WITHOUT overwriting 03_model.py.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Scratch Python 3 snippet to run"},
                },
                "required": ["code"],
            },
        },
    },
    "write_stage_artifact": {
        "type": "function",
        "function": {
            "name": "write_stage_artifact",
            "description": "Write a required output Markdown artifact for the current stage. Only filenames owned by the current stage are accepted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Exact artifact filename for this stage"},
                    "content": {"type": "string", "description": "Full Markdown content of the artifact"},
                },
                "required": ["filename", "content"],
            },
        },
    },
}


class StageToolkit:
    """Enforces stage-level tool permissions, isolation boundaries, and execution tracking."""

    def __init__(
        self,
        stage_id: str,
        ticker: str,
        run_dir: Path,
        settings: Settings,
        *,
        data_mode: str = "local_raw",
        library: CompanyLibrary | None = None,
    ) -> None:
        self.stage_id = stage_id
        self.spec = STAGES[stage_id]
        self.ticker = ticker.upper()
        self.run_dir = run_dir
        self.settings = settings
        self.data_mode = data_mode
        self.library = library or CompanyLibrary(settings.library_dir, settings.cache_dir)

        ttl_sec = max(1, int(getattr(settings, "data_ttl_days", 7))) * 86400
        force = data_mode == "force_online"

        self.sec = SECEdgarClient(
            settings.sec_user_agent,
            settings.cache_dir,
            library_dir=self.library.library_dir,
            ticker=self.ticker,
            metadata_ttl_seconds=ttl_sec,
            force_refresh=force,
        )
        self.fred = FREDClient(
            settings.cache_dir,
            api_key=settings.fred_api_key,
            library_dir=self.library.library_dir,
            default_ttl_seconds=ttl_sec,
            force_refresh=force,
        )
        self.market = MarketDataClient(
            cache_dir=self.library.market_raw_dir(self.ticker),
            ttl_seconds=ttl_sec,
            force_refresh=force,
        )
        self.web = WebSearchClient(
            settings.tavily_api_key,
            cache_dir=self.library.web_raw_dir(self.ticker),
            ttl_seconds=ttl_sec,
            force_refresh=force,
        )

        self.written_artifacts: dict[str, str] = {}
        self.warnings: list[str] = []
        self.python_executed_ok: bool = False
        self.last_model_output: str = ""
        self.pre_stage4_audit_passed: bool = False

    def openai_tools(self) -> list[dict[str, Any]]:
        return [TOOL_DEFINITIONS[name] for name in self.spec.allowed_tools]

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name not in self.spec.allowed_tools:
            return _truncate_json(
                {
                    "error": (
                        f"Tool '{tool_name}' is strictly forbidden in stage {self.stage_id}. "
                        f"Allowed tools: {list(self.spec.allowed_tools)}"
                    )
                }
            )

        try:
            if tool_name == "sec_lookup_company":
                info = await self.sec.lookup_company(arguments["ticker"])
                return _truncate_json(info.__dict__)

            if tool_name == "sec_list_filings":
                res = await self.sec.list_filings(
                    ticker=arguments["ticker"],
                    forms=arguments.get("forms"),
                    limit=int(arguments.get("limit", 25)),
                )
                return _truncate_json(res)

            if tool_name == "sec_list_filing_documents":
                res = await self.sec.list_filing_documents(
                    ticker=arguments["ticker"],
                    accession_number=arguments["accession_number"],
                )
                return _truncate_json(res)

            if tool_name == "sec_get_financial_facts":
                res = await self.sec.get_financial_facts(
                    ticker=arguments["ticker"],
                    years=int(arguments.get("years", 11)),
                    include_quarterly=bool(arguments.get("include_quarterly", True)),
                    metrics=arguments.get("metrics"),
                    compact=True,
                )
                return _truncate_json(res)

            if tool_name == "sec_search_filing":
                res = await self.sec.search_filing(
                    ticker=arguments["ticker"],
                    accession_number=arguments["accession_number"],
                    query=arguments["query"],
                    document=arguments.get("document"),
                    max_matches=int(arguments.get("max_matches", 5)),
                )
                return _truncate_json(res)

            if tool_name == "sec_read_filing_excerpt":
                res = await self.sec.read_filing_excerpt(
                    ticker=arguments["ticker"],
                    accession_number=arguments["accession_number"],
                    offset=int(arguments.get("offset", 0)),
                    length=int(arguments.get("length", 10000)),
                    document=arguments.get("document"),
                )
                return _truncate_json(res)

            if tool_name == "sec_fulltext_search":
                res = await self.sec.fulltext_search(
                    ticker=arguments["ticker"],
                    query=arguments["query"],
                    forms=arguments.get("forms"),
                    limit=int(arguments.get("limit", 8)),
                )
                return _truncate_json(res)

            if tool_name == "fred_get_yields":
                res = await self.fred.get_discount_rate_benchmarks(
                    extra_series=arguments.get("extra_series"),
                )
                return _truncate_json(res)

            if tool_name == "market_get_snapshot":
                res = await self.market.get_market_snapshot(
                    ticker=arguments["ticker"],
                    since_date=arguments.get("since_date"),
                )
                return _truncate_json(res)

            if tool_name == "market_get_historical_prices":
                res = await self.market.get_historical_year_end_prices(
                    ticker=arguments["ticker"],
                    years=int(arguments.get("years", 12)),
                    fiscal_year_end_month=int(arguments.get("fiscal_year_end_month", 12)),
                )
                return _truncate_json(res)

            if tool_name == "market_get_peers":
                res = await self.market.get_peer_metrics(arguments["tickers"])
                return _truncate_json(res)

            if tool_name == "web_search":
                forbid = self.ticker if self.spec.blind_to_market else None
                res = await self.web.search(
                    query=arguments["query"],
                    max_results=int(arguments.get("max_results", 6)),
                    forbid_price_for_ticker=forbid,
                )
                return _truncate_json(res)

            if tool_name == "run_python_verification":
                return await self._run_python(
                    code=arguments["code"],
                    save_as=self.run_dir / "logs" / "1c_verify.py",
                    cwd=self.run_dir / "logs",
                    forbid_market_access=True,
                )

            if tool_name == "run_python_scratch":
                return await self._run_python(
                    code=arguments["code"],
                    save_as=self.run_dir / "logs" / "scratch_3.py",
                    cwd=self.run_dir,
                    forbid_market_access=False,
                    mark_model_ok=False,
                )

            if tool_name == "write_and_run_model":
                model_path = self.run_dir / "03_model.py"
                new_code = arguments["code"]
                # Prevent overwriting a working complete valuation model with a tiny stub/assert snippet
                if (
                    self.python_executed_ok
                    and model_path.exists()
                    and len(model_path.read_text(encoding="utf-8", errors="replace")) >= 1200
                    and len(new_code) < 650
                    and "valuation_core" not in new_code
                ):
                    return _truncate_json(
                        {
                            "exit_code": 1,
                            "error": (
                                "Refused to overwrite an already-working full 03_model.py with a tiny snippet. "
                                "Keep 03_model.py complete and reproducible, or use run_python_scratch for quick side checks."
                            ),
                        }
                    )

                # Enforce calling stock_agent.engine.valuation_core for Route A (prevents hand-coded formula/unit bugs)
                detected_route = _detect_assumptions_route(self.run_dir)
                if detected_route == "A":
                    calls_core = _code_calls_any_function(new_code, {"run_route_a"})
                    if calls_core is False:
                        return _truncate_json(
                            {
                                "exit_code": 1,
                                "error": (
                                    "POLICY_VIOLATION: Route A models MUST actually call "
                                    "stock_agent.engine.valuation_core.run_route_a(...) (merely importing it "
                                    "or hand-coding custom DCF/shareholder functions is prohibited to prevent "
                                    "unit/sensitivity bugs). Rewrite 03_model.py using RouteAConfig, "
                                    "ScenarioParamsA, BridgeItems, PaidDividend, run_route_a, and format_route_a_markdown."
                                ),
                            }
                        )

                result_str = await self._run_python(
                    code=new_code,
                    save_as=model_path,
                    cwd=self.run_dir,
                    forbid_market_access=False,
                    mark_model_ok=True,
                )
                # Ensure Route A run actually executed run_route_a and emitted 03_facts.json
                if detected_route == "A":
                    parsed_res = json.loads(result_str)
                    if parsed_res.get("exit_code") == 0 and not (self.run_dir / "03_facts.json").exists():
                        self.python_executed_ok = False
                        return _truncate_json(
                            {
                                "exit_code": 1,
                                "error": (
                                    "POLICY_VIOLATION: 03_model.py exited 0 but did not emit 03_facts.json. "
                                    "Ensure run_route_a(cfg) is actually executed in main()."
                                ),
                            }
                        )
                    if parsed_res.get("exit_code") == 0:
                        from stock_agent.engine.valuation_core import audit_stage3_inputs_vs_upstream

                        audit_warns = audit_stage3_inputs_vs_upstream(self.run_dir)
                        if audit_warns:
                            parsed_res["input_audit_warnings"] = audit_warns
                            parsed_res["action_required"] = (
                                "检测到以上阶段 3 参数漏传或口径问题，请立刻修正 03_model.py 并重新调用 "
                                "write_and_run_model，待 input_audit_warnings 清零后再写入 03_valuation.md！"
                            )
                            result_str = _truncate_json(parsed_res)
                self.written_artifacts["03_model.py"] = new_code
                return result_str

            if tool_name == "write_stage_artifact":
                return self._write_artifact(
                    filename=arguments["filename"],
                    content=arguments["content"],
                )

            return _truncate_json({"error": f"Unknown tool: {tool_name}"})
        except Exception as exc:
            return _truncate_json({"error": f"{type(exc).__name__}: {exc}"})

    async def _run_python(
        self,
        code: str,
        save_as: Path,
        cwd: Path,
        forbid_market_access: bool,
        mark_model_ok: bool = True,
    ) -> str:
        if forbid_market_access and "01_market" in code:
            return _truncate_json(
                {
                    "exit_code": 1,
                    "error": "Stage 1C isolation policy forbids reading 01_market.md in verification code.",
                }
            )

        save_as.parent.mkdir(parents=True, exist_ok=True)
        save_as.write_text(code, encoding="utf-8")

        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(save_as),
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=60.0)
        except asyncio.TimeoutError:
            proc.kill()
            return _truncate_json({"exit_code": -1, "error": "Python execution timed out after 60s."})

        elapsed = round(time.monotonic() - t0, 3)
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        exit_code = proc.returncode if proc.returncode is not None else -1

        if exit_code == 0 and mark_model_ok:
            self.python_executed_ok = True
        if save_as.name == "03_model.py":
            self.last_model_output = stdout
            logs_dir = self.run_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            (logs_dir / "03_model_stdout.txt").write_text(
                stdout + ("\n--- STDERR ---\n" + stderr if stderr else ""),
                encoding="utf-8",
            )

        return _truncate_json(
            {
                "script": str(save_as.name),
                "exit_code": exit_code,
                "elapsed_seconds": elapsed,
                "stdout": stdout[:16000],
                "stderr": stderr[:6000],
            }
        )

    def _write_artifact(self, filename: str, content: str) -> str:
        clean_name = Path(filename).name
        allowed_md = [f for f in self.spec.output_files if f != "03_model.py"]
        if clean_name not in allowed_md:
            return _truncate_json(
                {
                    "error": (
                        f"Stage {self.stage_id} cannot write '{clean_name}'. "
                        f"Allowed artifacts: {allowed_md}"
                    )
                }
            )

        if self.stage_id == "3" and clean_name == "03_valuation.md" and not self.python_executed_ok:
            return _truncate_json(
                {
                    "error": (
                        "Must call write_and_run_model and obtain exit_code == 0 before writing 03_valuation.md. "
                        "Mental math or unexecuted estimates are prohibited."
                    )
                }
            )

        if self.stage_id == "1c" and clean_name == "01_data.md":
            from stock_agent.engine.stages import parse_artifact_status

            st_1c, _ = parse_artifact_status(content)
            if st_1c != "BLOCKED":
                dropped = _check_1c_retention(self.run_dir, content)
                if dropped:
                    return _truncate_json(
                        {
                            "error": (
                                f"REJECTED: 01_data.md dropped shareholder-return table fields that ALREADY exist in "
                                f"01b_history.md: {', '.join(dropped)}. Stage 1C MUST preserve all valid 1B columns "
                                f"(期末股本、回购金额、现金分红、每股分红/DPS、年均净股本缩减率、ROIC等) inside Section 3 "
                                f"tables instead of discarding them as non-core. Add the missing table columns/rows "
                                f"and call write_stage_artifact again."
                            )
                        }
                    )

        if self.stage_id == "2" and clean_name == "02_assumptions.md":
            from stock_agent.engine.stages import parse_artifact_status

            st_2, _ = parse_artifact_status(content)
            if st_2 != "BLOCKED":
                seg_err = _check_stage2_segment_rollup(self.run_dir, content)
                if seg_err:
                    return _truncate_json({"error": seg_err})

        if self.stage_id == "3b" and clean_name == "03b_critique.md":
            from stock_agent.engine.stages import parse_artifact_status

            st_3b, _ = parse_artifact_status(content)
            if st_3b == "BLOCKED":
                return _truncate_json(
                    {
                        "error": (
                            "REJECTED: Stage 3B is a methodology critique stage and is NOT permitted "
                            "to output STATUS: BLOCKED. Use STATUS: OK or STATUS: PARTIAL and explain "
                            "which valuation methods are distorted or excluded."
                        )
                    }
                )

        if self.stage_id == "4" and clean_name == "04_report.md" and self.pre_stage4_audit_passed:
            from stock_agent.engine.stages import parse_artifact_status

            st, _ = parse_artifact_status(content)
            if st == "BLOCKED":
                return _truncate_json(
                    {
                        "error": (
                            "REJECTED: Pre-Stage-4 deterministic Python audit ALREADY PASSED "
                            "(all arithmetic & cross-file checks verified). Stage 4 is NOT permitted to "
                            "output STATUS: BLOCKED or refuse to write the report based on mental math "
                            "or wording suspicions. Rewrite and call write_stage_artifact with the "
                            "complete 9-section 04_report.md (use STATUS: OK or STATUS: PARTIAL, and "
                            "place any wording/methodology caveats in Section 9)."
                        )
                    }
                )

        target = self.run_dir / clean_name
        target.write_text(content, encoding="utf-8")
        self.written_artifacts[clean_name] = content

        leak_warnings = detect_market_leak(clean_name, content)
        self.warnings.extend(leak_warnings)

        return _truncate_json(
            {
                "ok": True,
                "written": clean_name,
                "bytes": len(content.encode("utf-8")),
                "warnings": leak_warnings,
            }
        )
