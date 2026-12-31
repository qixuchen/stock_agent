"""Market data, historical prices, dividends, and peer metrics via yfinance."""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yfinance as yf


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if f != f:  # NaN
            return None
        return f
    except (TypeError, ValueError):
        return None


def _get_market_snapshot_sync(ticker: str, since_date: str | None = None) -> dict[str, Any]:
    sym = ticker.strip().upper()
    tk = yf.Ticker(sym)
    info = tk.info or {}

    hist_5d = tk.history(period="5d", auto_adjust=False)
    last_price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    price_date = ""
    if not hist_5d.empty:
        last_row = hist_5d.iloc[-1]
        if last_price is None:
            last_price = _safe_float(last_row.get("Close"))
        price_date = hist_5d.index[-1].strftime("%Y-%m-%d")

    # Recent dividends (last 2 years, or filtered after since_date)
    dividends_series = tk.dividends
    recent_divs: list[dict[str, Any]] = []
    divs_since_bs: list[dict[str, Any]] = []
    if dividends_series is not None and not dividends_series.empty:
        for dt_idx, amt in dividends_series.tail(12).items():
            d_str = dt_idx.strftime("%Y-%m-%d")
            entry = {"ex_dividend_date": d_str, "amount_per_share": round(float(amt), 6)}
            recent_divs.append(entry)
            if since_date and d_str > since_date:
                divs_since_bs.append(entry)

    dividend_hint = None
    if divs_since_bs:
        dividend_hint = (
            "Post-balance-sheet ex-dividend(s) detected. You MUST verify the actual payment date "
            "using sec_fulltext_search(query='payable', forms=['8-K','10-Q']) or sec_list_filings(forms=['8-K','10-Q']) "
            "covering the 4 months before the ex-dividend date (dividend declarations are often filed in standalone Item 8.01 8-Ks)."
        )

    return {
        "ticker": sym,
        "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": f"Yahoo Finance (yfinance) https://finance.yahoo.com/quote/{sym}",
        "company_name": info.get("longName") or info.get("shortName") or sym,
        "currency": info.get("currency", "USD"),
        "exchange": info.get("exchange", ""),
        "current_price": last_price,
        "last_trading_date": price_date,
        "market_cap": _safe_float(info.get("marketCap")),
        "enterprise_value": _safe_float(info.get("enterpriseValue")),
        "shares_outstanding": _safe_float(info.get("sharesOutstanding")),
        "beta": _safe_float(info.get("beta")),
        "trailing_pe": _safe_float(info.get("trailingPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "price_to_book": _safe_float(info.get("priceToBook")),
        "price_to_sales": _safe_float(info.get("priceToSalesTrailing12Months")),
        "ev_to_revenue": _safe_float(info.get("enterpriseToRevenue")),
        "ev_to_ebitda": _safe_float(info.get("enterpriseToEbitda")),
        "dividend_rate": _safe_float(info.get("dividendRate")),
        "dividend_yield": _safe_float(info.get("dividendYield")),
        "trailing_eps": _safe_float(info.get("trailingEps")),
        "forward_eps": _safe_float(info.get("forwardEps")),
        "fifty_two_week_high": _safe_float(info.get("fiftyTwoWeekHigh")),
        "fifty_two_week_low": _safe_float(info.get("fiftyTwoWeekLow")),
        "recent_dividends": recent_divs,
        "dividends_after_since_date": divs_since_bs if since_date else None,
        "dividend_verification_hint": dividend_hint,
        "since_date": since_date,
    }


def _get_historical_year_end_prices_sync(
    ticker: str,
    years: int = 12,
    fiscal_year_end_month: int = 12,
) -> dict[str, Any]:
    sym = ticker.strip().upper()
    tk = yf.Ticker(sym)
    hist = tk.history(period="15y", interval="1mo", auto_adjust=False)

    year_end_prices: list[dict[str, Any]] = []
    if not hist.empty:
        # Pick the last available monthly close in each year for the fiscal year-end month
        by_year: dict[int, dict[str, Any]] = {}
        for dt_idx, row in hist.iterrows():
            if dt_idx.month == fiscal_year_end_month:
                close_val = _safe_float(row.get("Close"))
                if close_val is not None:
                    by_year[dt_idx.year] = {
                        "year": dt_idx.year,
                        "date": dt_idx.strftime("%Y-%m-%d"),
                        "close": round(close_val, 4),
                    }
        for yr in sorted(by_year.keys(), reverse=True)[:years]:
            year_end_prices.append(by_year[yr])

    return {
        "ticker": sym,
        "fiscal_year_end_month": fiscal_year_end_month,
        "source": f"Yahoo Finance (yfinance) https://finance.yahoo.com/quote/{sym}",
        "note": "Close prices are split-adjusted (unadjusted for dividends), matching GAAP split-adjusted EPS/FCF per share.",
        "year_end_prices": year_end_prices,
    }


def _extract_peer_fcf(tk: Any, info: dict[str, Any]) -> tuple[float | None, str]:
    """Extract peer Free Cash Flow with robust fallback to cashflow statements when info['freeCashflow'] is missing."""
    fcf = _safe_float(info.get("freeCashflow"))
    if fcf is not None:
        return fcf, "info.freeCashflow"

    # Try quarterly TTM cash flow statement first, then annual cash flow statement
    for attr_name, is_quarterly in (("quarterly_cashflow", True), ("cashflow", False)):
        try:
            cf_df = getattr(tk, attr_name, None)
            if cf_df is None or cf_df.empty:
                continue
            cols = list(cf_df.columns[:4]) if is_quarterly else list(cf_df.columns[:1])
            if is_quarterly and len(cols) < 4:
                continue

            def _row_sum(names: tuple[str, ...]) -> float | None:
                for idx_name in cf_df.index:
                    low = str(idx_name).strip().lower()
                    if low in names:
                        vals = [_safe_float(cf_df.loc[idx_name, c]) for c in cols]
                        if all(v is not None for v in vals):
                            return float(sum(vals))
                return None

            direct_fcf = _row_sum(("free cash flow", "freecashflow"))
            if direct_fcf is not None:
                return direct_fcf, f"{attr_name}.FreeCashFlow"

            ocf = _row_sum(("operating cash flow", "cash flow from continuing operating activities", "total cash from operating activities"))
            capex = _row_sum(("capital expenditure", "capital expenditures", "purchase of ppe"))
            if ocf is not None and capex is not None:
                # yfinance reports capex as negative cash outflow; subtract abs(capex) safely
                return ocf - abs(capex), f"{attr_name}.OCF-CapEx"
        except Exception:
            continue

    return None, "missing"


def compute_peer_medians(peers: list[dict[str, Any]], min_reliable_samples: int = 3) -> dict[str, dict[str, Any]]:
    """Compute peer medians with sample-size reliability flags so 1-2 sample outliers aren't treated as valid medians."""
    metrics = (
        "trailing_pe",
        "forward_pe",
        "p_fcf",
        "price_to_book",
        "ev_to_revenue",
        "ev_to_ebitda",
        "ev_to_ebit",
        "operating_margin",
        "beta",
    )
    total = sum(1 for p in peers if "error" not in p)
    summary: dict[str, dict[str, Any]] = {}
    for m in metrics:
        vals = [
            float(p[m])
            for p in peers
            if "error" not in p and p.get(m) is not None and isinstance(p.get(m), (int, float))
        ]
        # Exclude nonsensical negative multiples for valuation ratios
        if m in ("trailing_pe", "forward_pe", "p_fcf", "price_to_book", "ev_to_revenue", "ev_to_ebitda", "ev_to_ebit"):
            vals = [v for v in vals if v > 0]
        count = len(vals)
        med = round(float(statistics.median(vals)), 3) if count > 0 else None
        reliable = count >= min_reliable_samples
        entry: dict[str, Any] = {
            "median": med,
            "valid_count": count,
            "total_peers": total,
            "reliable": reliable,
        }
        if count > 0 and not reliable:
            entry["warning"] = (
                f"Only {count}/{total} peers have valid {m} (<{min_reliable_samples}); "
                "do NOT use as a reliable relative valuation benchmark (mark N/A or low-sample warning)."
            )
        summary[m] = entry
    return summary


def _get_peer_metrics_sync(tickers: list[str]) -> dict[str, Any]:
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    peers: list[dict[str, Any]] = []
    for raw in tickers[:8]:
        sym = raw.strip().upper()
        if not sym:
            continue
        try:
            tk = yf.Ticker(sym)
            info = tk.info or {}
            fcf, fcf_src = _extract_peer_fcf(tk, info)
            mcap = _safe_float(info.get("marketCap"))
            ev = _safe_float(info.get("enterpriseValue"))
            rev = _safe_float(info.get("totalRevenue"))
            op_margin = _safe_float(info.get("operatingMargins"))
            p_fcf = round(mcap / fcf, 2) if (mcap and fcf and fcf > 0) else None
            ebit_est = (rev * op_margin) if (rev and op_margin and op_margin > 0) else None
            ev_to_ebit = round(ev / ebit_est, 2) if (ev and ebit_est and ebit_est > 0) else None
            peers.append(
                {
                    "ticker": sym,
                    "name": info.get("longName") or info.get("shortName") or sym,
                    "currency": info.get("currency", "USD"),
                    "market_cap": mcap,
                    "trailing_pe": _safe_float(info.get("trailingPE")),
                    "forward_pe": _safe_float(info.get("forwardPE")),
                    "p_fcf": p_fcf,
                    "p_fcf_source": fcf_src,
                    "price_to_book": _safe_float(info.get("priceToBook")),
                    "ev_to_revenue": _safe_float(info.get("enterpriseToRevenue")),
                    "ev_to_ebitda": _safe_float(info.get("enterpriseToEbitda")),
                    "ev_to_ebit": ev_to_ebit,
                    "gross_margin": _safe_float(info.get("grossMargins")),
                    "operating_margin": op_margin,
                    "profit_margin": _safe_float(info.get("profitMargins")),
                    "roe": _safe_float(info.get("returnOnEquity")),
                    "roa": _safe_float(info.get("returnOnAssets")),
                    "revenue_growth": _safe_float(info.get("revenueGrowth")),
                    "earnings_growth": _safe_float(info.get("earningsGrowth")),
                    "beta": _safe_float(info.get("beta")),
                    "dividend_yield": _safe_float(info.get("dividendYield")),
                }
            )
        except Exception as exc:
            peers.append({"ticker": sym, "error": str(exc)})

    return {
        "as_of_date": as_of,
        "source": "Yahoo Finance (yfinance)",
        "peers": peers,
        "summary_medians": compute_peer_medians(peers),
    }


class MarketDataClient:
    """Async wrapper around yfinance data fetchers with optional 7-day disk cache for slow-changing data."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        ttl_seconds: int = 86400 * 7,
        force_refresh: bool = False,
    ) -> None:
        self.cache_dir = cache_dir
        self.ttl_seconds = max(60, int(ttl_seconds))
        self.force_refresh = bool(force_refresh)

    def _read_cache(self, filename: str) -> dict[str, Any] | None:
        if self.cache_dir is None or self.force_refresh:
            return None
        path = self.cache_dir / filename
        if not path.exists():
            return None
        try:
            if (time.time() - path.stat().st_mtime) < self.ttl_seconds:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data["cache_hit"] = True
                    return data
        except Exception:
            return None
        return None

    def _write_cache(self, filename: str, payload: dict[str, Any]) -> None:
        if self.cache_dir is None:
            return
        try:
            path = self.cache_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            to_save = dict(payload)
            to_save.pop("cache_hit", None)
            path.write_text(json.dumps(to_save, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    async def get_market_snapshot(self, ticker: str, since_date: str | None = None) -> dict[str, Any]:
        # Current price snapshot is always fetched live (never served from multi-day cache)
        return await asyncio.to_thread(_get_market_snapshot_sync, ticker, since_date)

    async def get_historical_year_end_prices(
        self,
        ticker: str,
        years: int = 12,
        fiscal_year_end_month: int = 12,
    ) -> dict[str, Any]:
        sym = ticker.strip().upper()
        cache_name = f"year_end_prices_{sym}_{years}y_m{fiscal_year_end_month}.json"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached
        res = await asyncio.to_thread(
            _get_historical_year_end_prices_sync,
            ticker,
            years,
            fiscal_year_end_month,
        )
        if res.get("year_end_prices"):
            self._write_cache(cache_name, res)
        return res

    async def get_peer_metrics(self, tickers: list[str]) -> dict[str, Any]:
        norm = sorted({t.strip().upper() for t in tickers if t.strip()})
        key = hashlib.sha256(",".join(norm).encode("utf-8")).hexdigest()[:12]
        cache_name = f"peers_{key}.json"
        cached = self._read_cache(cache_name)
        if cached is not None:
            return cached
        res = await asyncio.to_thread(_get_peer_metrics_sync, tickers)
        if res.get("peers"):
            self._write_cache(cache_name, res)
        return res
