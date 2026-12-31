"""FRED public interest rate & corporate bond yield fetcher (no API key required)."""

from __future__ import annotations

import csv
import io
import re
import time
from pathlib import Path
from typing import Any

import httpx


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRED_SERIES_PAGE = "https://fred.stlouisfed.org/series/{series_id}"
DAMODARAN_HOME_URL = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm"
DAMODARAN_HIST_ERP_URL = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histimpl.html"

DEFAULT_SERIES = {
    "DGS10": "Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity (%)",
    "AAA": "Moody's Seasoned Aaa Corporate Bond Yield (%)",
    "BAA": "Moody's Seasoned Baa Corporate Bond Yield (%)",
    "BAMLC0A1CAAAEY": "ICE BofA AAA US Corporate Index Effective Yield (%)",
}


class FREDClient:
    """Fetches public FRED interest rate series via direct CSV endpoint with configurable TTL cache."""

    def __init__(
        self,
        cache_dir: Path,
        api_key: str = "",
        *,
        library_dir: Path | None = None,
        default_ttl_seconds: int = 86400 * 7,
        force_refresh: bool = False,
    ) -> None:
        self.cache_dir = (library_dir / "_global" / "fred") if library_dir is not None else (cache_dir / "fred")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key
        self.default_ttl_seconds = max(60, int(default_ttl_seconds))
        self.force_refresh = bool(force_refresh)

    async def get_series_latest(
        self,
        series_id: str,
        tail: int = 5,
        ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        sid = series_id.strip().upper()
        cache_path = self.cache_dir / f"{sid}.csv"
        eff_ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds

        csv_text = ""
        if not self.force_refresh and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < eff_ttl:
            csv_text = cache_path.read_text(encoding="utf-8")
        else:
            url = FRED_CSV_URL.format(series_id=sid)
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(20.0), follow_redirects=True) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    csv_text = resp.text
                cache_path.write_text(csv_text, encoding="utf-8")
            except httpx.HTTPError:
                if cache_path.exists():
                    csv_text = cache_path.read_text(encoding="utf-8")
                else:
                    raise

        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        observations: list[dict[str, Any]] = []
        for row in rows[1:]:
            if len(row) < 2:
                continue
            date_str, val_str = row[0].strip(), row[1].strip()
            if not val_str or val_str == ".":
                continue
            try:
                observations.append({"date": date_str, "value_pct": float(val_str)})
            except ValueError:
                continue

        recent = observations[-tail:] if observations else []
        latest = recent[-1] if recent else None
        return {
            "series_id": sid,
            "description": DEFAULT_SERIES.get(sid, sid),
            "latest": latest,
            "recent": recent,
            "source_url": FRED_SERIES_PAGE.format(series_id=sid),
        }

    async def get_implied_erp(self, ttl_seconds: int | None = None) -> dict[str, Any]:
        """Fetch Prof. Aswath Damodaran's monthly US Implied Equity Risk Premium (NYU Stern)."""
        cache_path = self.cache_dir / "damodaran_erp.html"
        eff_ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        html = ""
        source_url = DAMODARAN_HOME_URL
        if not self.force_refresh and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < eff_ttl:
            html = cache_path.read_text(encoding="utf-8", errors="replace")
        else:
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(15.0),
                    follow_redirects=True,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; StockAgentResearch/0.1)"},
                ) as client:
                    resp = await client.get(DAMODARAN_HOME_URL)
                    resp.raise_for_status()
                    html = resp.text
                cache_path.write_text(html, encoding="utf-8")
            except Exception as exc:
                if cache_path.exists():
                    html = cache_path.read_text(encoding="utf-8", errors="replace")
                else:
                    return {
                        "available": False,
                        "source": "NYU Stern (Damodaran)",
                        "source_url": source_url,
                        "error": str(exc),
                    }

        return parse_damodaran_erp_html(html, source_url=source_url)

    async def get_discount_rate_benchmarks(
        self,
        extra_series: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch standard US risk-free, corporate bond yields, and Damodaran US Implied ERP."""
        series_ids = list(DEFAULT_SERIES.keys())
        for s in extra_series or []:
            su = s.strip().upper()
            if su and su not in series_ids:
                series_ids.append(su)

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for sid in series_ids:
            try:
                results[sid] = await self.get_series_latest(sid)
            except Exception as exc:
                errors[sid] = str(exc)

        implied_erp = await self.get_implied_erp()

        return {
            "provider": "FRED (Federal Reserve Bank of St. Louis) + NYU Stern (Damodaran)",
            "series": results,
            "implied_erp": implied_erp,
            "errors": errors,
        }


def parse_damodaran_erp_html(html: str, source_url: str = DAMODARAN_HOME_URL) -> dict[str, Any]:
    """Parse current US Implied ERP (FCFE / Trailing 12m) from Damodaran's NYU Stern homepage."""
    # Strip tags cleanly to handle bold/font tags around percentages & dates
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)

    # Pattern on Damodaran home page: "Implied ERP on <Month Day, Year>= X.XX% (Trailing 12 month...)"
    m = re.search(
        r"Implied\s+ERP\s+(?:on|as\s+of)\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4})\s*[:=]?\s*(\d+\.\d+)\s*%",
        text,
        re.IGNORECASE,
    )
    if m:
        return {
            "available": True,
            "as_of_date": m.group(1).strip(),
            "value_pct": float(m.group(2)),
            "method": "Damodaran US Implied Equity Risk Premium (S&P 500)",
            "source_url": source_url,
        }

    # Secondary pattern: "Implied Equity Risk Premium ... X.XX%"
    m2 = re.search(
        r"Implied\s+(?:Equity\s+Risk\s+Premium|ERP)[^%]{0,80}?(\d+\.\d+)\s*%",
        text,
        re.IGNORECASE,
    )
    if m2:
        return {
            "available": True,
            "as_of_date": "latest on page",
            "value_pct": float(m2.group(1)),
            "method": "Damodaran US Implied Equity Risk Premium (S&P 500)",
            "source_url": source_url,
        }

    return {
        "available": False,
        "source": "NYU Stern (Damodaran)",
        "source_url": source_url,
        "error": "Could not parse Implied ERP percentage from Damodaran page HTML.",
    }
