"""Market data, historical prices, dividends, and peer metrics via yfinance."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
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
            fcf = _safe_float(info.get("freeCashflow"))
            mcap = _safe_float(info.get("marketCap"))
            ev = _safe_float(info.get("enterpriseValue"))
            ebitda = _safe_float(info.get("ebitda"))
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
    }


class MarketDataClient:
    """Async wrapper around yfinance data fetchers."""

    async def get_market_snapshot(self, ticker: str, since_date: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(_get_market_snapshot_sync, ticker, since_date)

    async def get_historical_year_end_prices(
        self,
        ticker: str,
        years: int = 12,
        fiscal_year_end_month: int = 12,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            _get_historical_year_end_prices_sync,
            ticker,
            years,
            fiscal_year_end_month,
        )

    async def get_peer_metrics(self, tickers: list[str]) -> dict[str, Any]:
        return await asyncio.to_thread(_get_peer_metrics_sync, tickers)
