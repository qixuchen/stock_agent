"""Lightweight web search client (Tavily API if configured, else DuckDuckGo HTML)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup


PRICE_LEAK_KEYWORDS = (
    "stock price",
    "share price",
    "market cap",
    "pe ratio",
    "p/e ratio",
    "valuation multiple",
    "target price",
    "price target",
    "股价",
    "市值",
    "市盈率",
    "当前倍数",
    "目标价",
)

_STOP_WORDS = frozenset(
    {
        "the", "a", "an", "of", "for", "and", "or", "in", "on", "to", "with",
        "from", "by", "about", "what", "is", "are", "how", "latest", "recent",
    }
)

_RESULT_PRICE_RE = re.compile(
    r"(?:price\s+target|target\s+price|stock\s+price|share\s+price|market\s+cap|"
    r"p/e\s+ratio|trading\s+at\s+\$\d|trades\s+at\s+\$\d|股价|市值|目标价|市盈率)",
    re.IGNORECASE,
)


def simplify_search_query(query: str, max_terms: int = 8) -> str:
    """Compact overly verbose natural-language queries into focused keywords for better free-search recall."""
    cleaned = re.sub(r'["\'“”‘’()\[\],;:!?/]+', " ", query)
    tokens = [t for t in cleaned.split() if t]
    if len(tokens) <= max_terms:
        return " ".join(tokens)
    kept = [t for t in tokens if t.lower() not in _STOP_WORDS]
    return " ".join(kept[:max_terms]) if kept else " ".join(tokens[:max_terms])


def filter_blind_search_results(
    results: list[dict[str, str]],
    forbid_price_for_ticker: str | None,
) -> list[dict[str, str]]:
    """Drop results that leak target stock price / market cap / price target when Stage 2 blind mode is active."""
    if not forbid_price_for_ticker or not results:
        return results
    safe: list[dict[str, str]] = []
    for item in results:
        blob = f"{item.get('title', '')} {item.get('snippet', '')}"
        if _RESULT_PRICE_RE.search(blob):
            continue
        safe.append(item)
    return safe


class WebSearchClient:
    """Web search with optional Stage-2 target-price query guard and 7-day local disk cache."""

    def __init__(
        self,
        tavily_api_key: str = "",
        *,
        cache_dir: Path | None = None,
        ttl_seconds: int = 86400 * 7,
        force_refresh: bool = False,
    ) -> None:
        self.tavily_api_key = tavily_api_key.strip()
        self.cache_dir = cache_dir
        self.ttl_seconds = max(60, int(ttl_seconds))
        self.force_refresh = bool(force_refresh)

    def _cache_path(self, q_clean: str, max_results: int) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(f"{q_clean.lower()}|{max_results}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"search_{key}.json"

    def _read_cache(self, q_clean: str, max_results: int) -> dict[str, Any] | None:
        cp = self._cache_path(q_clean, max_results)
        if cp is None or self.force_refresh or not cp.exists():
            return None
        try:
            if (time.time() - cp.stat().st_mtime) < self.ttl_seconds:
                data = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("results"):
                    data["cache_hit"] = True
                    return data
        except Exception:
            return None
        return None

    def _write_cache(self, q_clean: str, max_results: int, payload: dict[str, Any]) -> None:
        cp = self._cache_path(q_clean, max_results)
        if cp is None or not payload.get("results"):
            return
        try:
            cp.parent.mkdir(parents=True, exist_ok=True)
            to_save = dict(payload)
            to_save.pop("cache_hit", None)
            cp.write_text(json.dumps(to_save, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    async def search(
        self,
        query: str,
        max_results: int = 6,
        forbid_price_for_ticker: str | None = None,
    ) -> dict[str, Any]:
        q_clean = query.strip()
        if not q_clean:
            return {"query": q_clean, "results": [], "error": "Empty query"}

        if forbid_price_for_ticker:
            q_lower = q_clean.lower()
            ticker_lower = forbid_price_for_ticker.lower()
            if any(kw in q_lower for kw in PRICE_LEAK_KEYWORDS):
                return {
                    "query": q_clean,
                    "blocked": True,
                    "error": (
                        f"Stage 2 isolation policy blocked this search because it appears to query "
                        f"stock price/market cap/multiples ({ticker_lower}). Only search industry TAM, "
                        f"market share, competition, or management operational guidance."
                    ),
                    "results": [],
                }

        cached = self._read_cache(q_clean, max_results)
        if cached is not None:
            cached["results"] = filter_blind_search_results(cached.get("results", []), forbid_price_for_ticker)
            if cached["results"]:
                return cached

        if self.tavily_api_key:
            res = await self._search_tavily(q_clean, max_results=max_results)
            self._write_cache(q_clean, max_results, res)
            res["results"] = filter_blind_search_results(res.get("results", []), forbid_price_for_ticker)
            return res

        # Try free providers with automatic query simplification for verbose prompts
        simplified = simplify_search_query(q_clean)
        queries_to_try = [q_clean] if simplified == q_clean else [simplified, q_clean]

        for q_try in queries_to_try:
            gnews = await self._search_google_news_rss(q_try, max_results=max_results)
            if gnews.get("results"):
                self._write_cache(q_clean, max_results, gnews)
            safe_g = filter_blind_search_results(gnews.get("results", []), forbid_price_for_ticker)
            if safe_g:
                gnews["results"] = safe_g
                return gnews

            ddg = await self._search_duckduckgo_lite(q_try, max_results=max_results)
            if ddg.get("results"):
                self._write_cache(q_clean, max_results, ddg)
            safe_d = filter_blind_search_results(ddg.get("results", []), forbid_price_for_ticker)
            if safe_d:
                ddg["results"] = safe_d
                return ddg

            bing = await self._search_bing_rss(q_try, max_results=max_results)
            if bing.get("results"):
                self._write_cache(q_clean, max_results, bing)
            safe_b = filter_blind_search_results(bing.get("results", []), forbid_price_for_ticker)
            if safe_b:
                bing["results"] = safe_b
                return bing

        return {
            "provider": "fallback_unavailable",
            "query": q_clean,
            "results": [],
            "status": "unavailable",
            "note": (
                "Free web search backends returned 0 usable results (likely rate-limited/bot-blocked). "
                "Configure TAVILY_API_KEY in .env or Settings for reliable external web search, "
                "or rely on sec_fulltext_search / sec_search_filing for statutory disclosures."
            ),
        }

    async def _search_tavily(self, query: str, max_results: int) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20.0)) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.tavily_api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
            )
            resp.raise_for_status()
            data = resp.json()
        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("content", "")[:600],
            }
            for r in data.get("results", [])[:max_results]
        ]
        return {"provider": "tavily", "query": query, "results": results}

    async def _search_duckduckgo_lite(self, query: str, max_results: int) -> dict[str, Any]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
        try:
            async with httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(15.0),
                follow_redirects=True,
            ) as client:
                resp = await client.get(
                    "https://lite.duckduckgo.com/lite/",
                    params={"q": query},
                )
                resp.raise_for_status()
                html = resp.text
        except Exception as exc:
            return {"provider": "duckduckgo_lite", "query": query, "results": [], "error": str(exc)}

        soup = BeautifulSoup(html, "lxml")
        results: list[dict[str, str]] = []
        links = soup.select("a.result-link")
        snippets = soup.select("td.result-snippet")
        for idx, a in enumerate(links):
            href = str(a.get("href", ""))
            if "uddg=" in href:
                parsed = urlparse(href)
                qs = parse_qs(parsed.query)
                if "uddg" in qs and qs["uddg"]:
                    href = unquote(qs["uddg"][0])
            title = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
            snippet = (
                re.sub(r"\s+", " ", snippets[idx].get_text(" ", strip=True))
                if idx < len(snippets)
                else ""
            )
            if title and href.startswith("http"):
                results.append({"title": title, "url": href, "snippet": snippet[:500]})
            if len(results) >= max_results:
                break

        return {"provider": "duckduckgo_lite", "query": query, "results": results}

    async def _search_bing_rss(self, query: str, max_results: int) -> dict[str, Any]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
        }
        try:
            async with httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(15.0),
                follow_redirects=True,
            ) as client:
                resp = await client.get(
                    "https://www.bing.com/search",
                    params={"q": query, "format": "rss"},
                )
                resp.raise_for_status()
                xml = resp.text
        except Exception as exc:
            return {"provider": "bing_rss", "query": query, "results": [], "error": str(exc)}

        soup = BeautifulSoup(xml, "xml")
        results: list[dict[str, str]] = []
        for item in soup.find_all("item")[:max_results]:
            title = item.title.get_text(strip=True) if item.title else ""
            link = item.link.get_text(strip=True) if item.link else ""
            desc = item.description.get_text(strip=True) if item.description else ""
            if title and link:
                results.append({"title": title, "url": link, "snippet": desc[:500]})
        return {"provider": "bing_rss", "query": query, "results": results}

    async def _search_google_news_rss(self, query: str, max_results: int) -> dict[str, Any]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
        try:
            async with httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(15.0),
                follow_redirects=True,
            ) as client:
                resp = await client.get(
                    "https://news.google.com/rss/search",
                    params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                )
                resp.raise_for_status()
                xml = resp.text
        except Exception as exc:
            return {"provider": "google_news_rss", "query": query, "results": [], "error": str(exc)}

        soup = BeautifulSoup(xml, "xml")
        results: list[dict[str, str]] = []
        for item in soup.find_all("item")[:max_results]:
            title = item.title.get_text(strip=True) if item.title else ""
            link = item.link.get_text(strip=True) if item.link else ""
            pub_date = item.pubDate.get_text(strip=True) if item.pubDate else ""
            raw_desc = item.description.get_text(strip=True) if item.description else ""
            desc_clean = re.sub(r"\s+", " ", BeautifulSoup(raw_desc, "lxml").get_text(" ", strip=True))
            if title and link:
                snippet = f"[{pub_date}] {desc_clean}" if pub_date else desc_clean
                results.append({"title": title, "url": link, "snippet": snippet[:500]})
        return {"provider": "google_news_rss", "query": query, "results": results}
