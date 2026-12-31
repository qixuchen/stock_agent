"""Command-line interface for launching Web UI or running stages directly."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from stock_agent.config import load_settings
from stock_agent.data.fred import FREDClient
from stock_agent.data.market import MarketDataClient
from stock_agent.data.sec_edgar import SECEdgarClient
from stock_agent.engine.orchestrator import PipelineOrchestrator
from stock_agent.engine.stages import STAGE_ORDER


async def _probe_ticker(ticker: str) -> None:
    settings = load_settings()
    sec = SECEdgarClient(
        settings.sec_user_agent,
        settings.cache_dir,
        library_dir=settings.library_dir,
        ticker=ticker,
    )
    fred = FREDClient(
        settings.cache_dir,
        api_key=settings.fred_api_key,
        library_dir=settings.library_dir,
    )
    market = MarketDataClient()

    info = await sec.lookup_company(ticker)
    filings = await sec.list_filings(ticker, forms=["10-K", "10-Q"], limit=4)
    yields = await fred.get_discount_rate_benchmarks()
    snap = await market.get_market_snapshot(ticker)

    out = {
        "sec_company": info.__dict__,
        "latest_filings": filings["filings"][:4],
        "fred_yields": {k: v.get("latest") for k, v in yields["series"].items()},
        "market_snapshot": {
            "current_price": snap.get("current_price"),
            "last_trading_date": snap.get("last_trading_date"),
            "market_cap": snap.get("market_cap"),
            "beta": snap.get("beta"),
            "currency": snap.get("currency"),
        },
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


async def _run_cli_stage(run_id: str, stage_id: str) -> None:
    orch = PipelineOrchestrator()
    state = await orch.run_stage_sync(run_id, stage_id)
    print(json.dumps(state["stages"][stage_id], indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="stock-agent", description="6-stage isolated stock valuation agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_web = sub.add_parser("web", help="Launch the FastAPI Web UI workbench")
    p_web.add_argument("--host", default=None)
    p_web.add_argument("--port", type=int, default=None)
    p_web.add_argument("--reload", action="store_true")

    p_new = sub.add_parser("new", help="Create a new analysis run")
    p_new.add_argument("ticker", help="US ticker symbol, e.g. MCD")
    p_new.add_argument("--company", default="", help="Company display name")

    p_stage = sub.add_parser("run-stage", help="Run a single isolated stage")
    p_stage.add_argument("run_id", help="Run ID under runs/")
    p_stage.add_argument("stage", choices=list(STAGE_ORDER), help="Stage ID")

    p_probe = sub.add_parser("probe", help="Test live SEC EDGAR, FRED, and yfinance data for a ticker")
    p_probe.add_argument("ticker", help="US ticker symbol, e.g. MCD")

    args = parser.parse_args()
    settings = load_settings()

    if args.command == "web":
        uvicorn.run(
            "stock_agent.web.app:app",
            host=args.host or settings.host,
            port=args.port or settings.port,
            reload=args.reload,
        )
    elif args.command == "new":
        orch = PipelineOrchestrator(settings)
        state = orch.store.create_run(company=args.company or args.ticker.upper(), ticker=args.ticker)
        print(json.dumps(state, indent=2, ensure_ascii=False))
    elif args.command == "run-stage":
        asyncio.run(_run_cli_stage(args.run_id, args.stage))
    elif args.command == "probe":
        asyncio.run(_probe_ticker(args.ticker))


if __name__ == "__main__":
    main()
