"""Stage-scoped OpenAI tool schemas and isolated executors."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from stock_agent.config import Settings
from stock_agent.data.fred import FREDClient
from stock_agent.data.market import MarketDataClient
from stock_agent.data.sec_edgar import SECEdgarClient
from stock_agent.data.web_search import WebSearchClient
from stock_agent.engine.stages import STAGES, detect_market_leak


MAX_TOOL_OUTPUT_CHARS = 36000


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
    ) -> None:
        self.stage_id = stage_id
        self.spec = STAGES[stage_id]
        self.ticker = ticker.upper()
        self.run_dir = run_dir
        self.settings = settings

        self.sec = SECEdgarClient(settings.sec_user_agent, settings.cache_dir)
        self.fred = FREDClient(settings.cache_dir, api_key=settings.fred_api_key)
        self.market = MarketDataClient()
        self.web = WebSearchClient(settings.tavily_api_key)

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
                result_str = await self._run_python(
                    code=new_code,
                    save_as=model_path,
                    cwd=self.run_dir,
                    forbid_market_access=False,
                    mark_model_ok=True,
                )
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
