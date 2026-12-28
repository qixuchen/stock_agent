"""Lightweight web search client (Tavily API if configured, else DuckDuckGo HTML)."""

from __future__ import annotations

import re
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


class WebSearchClient:
    """Web search with optional Stage-2 target-price query guard."""

    def __init__(self, tavily_api_key: str = "") -> None:
        self.tavily_api_key = tavily_api_key.strip()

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

        if self.tavily_api_key:
            return await self._search_tavily(q_clean, max_results=max_results)
        # Try DuckDuckGo Lite, then Bing RSS fallback, returning explicit status if blocked
        ddg = await self._search_duckduckgo_lite(q_clean, max_results=max_results)
        if ddg.get("results"):
            return ddg
        bing = await self._search_bing_rss(q_clean, max_results=max_results)
        if bing.get("results"):
            return bing
        return {
            "provider": "fallback_unavailable",
            "query": q_clean,
            "results": [],
            "status": "unavailable",
            "note": (
                "Free web search backends returned 0 results (likely rate-limited/bot-blocked). "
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
