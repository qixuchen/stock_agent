"""Official SEC EDGAR data provider with polite rate limiting and disk caching."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup, Tag


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data"
SEC_EFTS_URL = "https://efts.sec.gov/LATEST/search-index"


def parse_sec_items(raw: Any) -> list[str]:
    """Normalize SEC submissions `items` field (real API returns comma-separated str or list[str])."""
    if not raw:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for entry in raw:
            if isinstance(entry, str):
                out.extend(part.strip() for part in entry.split(",") if part.strip())
            elif entry is not None:
                s = str(entry).strip()
                if s:
                    out.append(s)
        return out
    s = str(raw).strip()
    return [s] if s else []


# Prioritized US-GAAP / DEI XBRL tag aliases for core valuation metrics
METRIC_TAGS: dict[str, tuple[str, list[str], str]] = {
    # (taxonomy, candidate_tags, kind: "duration" | "instant" | "per_share" | "shares")
    "revenue": (
        "us-gaap",
        [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueGoodsNet",
            "SalesRevenueServicesNet",
            "InterestAndDividendIncomeOperating",
            "RealEstateRevenueNet",
        ],
        "duration",
    ),
    "cost_of_revenue": (
        "us-gaap",
        [
            "CostOfGoodsAndServicesSold",
            "CostOfRevenue",
            "CostOfGoodsSold",
            "CostOfServices",
        ],
        "duration",
    ),
    "gross_profit": (
        "us-gaap",
        [
            "GrossProfit",
        ],
        "duration",
    ),
    "sga_expense": (
        "us-gaap",
        [
            "SellingGeneralAndAdministrativeExpense",
            "GeneralAndAdministrativeExpense",
        ],
        "duration",
    ),
    "rd_expense": (
        "us-gaap",
        [
            "ResearchAndDevelopmentExpense",
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
        ],
        "duration",
    ),
    "operating_income": (
        "us-gaap",
        [
            "OperatingIncomeLoss",
        ],
        "duration",
    ),
    "pretax_income": (
        "us-gaap",
        [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxes",
        ],
        "duration",
    ),
    "income_tax_expense": (
        "us-gaap",
        [
            "IncomeTaxExpenseBenefit",
        ],
        "duration",
    ),
    "net_income": (
        "us-gaap",
        [
            "NetIncomeLoss",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
            "ProfitLoss",
        ],
        "duration",
    ),
    "diluted_eps": (
        "us-gaap",
        [
            "EarningsPerShareDiluted",
        ],
        "per_share",
    ),
    "basic_eps": (
        "us-gaap",
        [
            "EarningsPerShareBasic",
        ],
        "per_share",
    ),
    "diluted_shares": (
        "us-gaap",
        [
            "WeightedAverageNumberOfDilutedSharesOutstanding",
        ],
        "shares",
    ),
    "basic_shares": (
        "us-gaap",
        [
            "WeightedAverageNumberOfSharesOutstandingBasic",
        ],
        "shares",
    ),
    "ending_shares": (
        "us-gaap",
        [
            "CommonStockSharesOutstanding",
        ],
        "shares_instant",
    ),
    "shares_issued": (
        "us-gaap",
        [
            "CommonStockSharesIssued",
        ],
        "shares_instant",
    ),
    "treasury_shares": (
        "us-gaap",
        [
            "TreasuryStockCommonShares",
            "TreasuryStockShares",
        ],
        "shares_instant",
    ),
    "operating_cash_flow": (
        "us-gaap",
        [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
        "duration",
    ),
    "capex": (
        "us-gaap",
        [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
            "CapitalExpendituresIncurredButNotYetPaid",
        ],
        "duration",
    ),
    "depreciation_amortization": (
        "us-gaap",
        [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "Depreciation",
        ],
        "duration",
    ),
    "interest_expense": (
        "us-gaap",
        [
            "InterestExpense",
            "InterestExpenseDebt",
            "InterestAndDebtExpense",
        ],
        "duration",
    ),
    "stock_based_compensation": (
        "us-gaap",
        [
            "ShareBasedCompensation",
            "AllocatedShareBasedCompensationExpense",
        ],
        "duration",
    ),
    "dividends_paid": (
        "us-gaap",
        [
            "PaymentsOfDividendsCommonStock",
            "PaymentsOfDividends",
            "PaymentsOfOrdinaryDividends",
        ],
        "duration",
    ),
    "dividends_per_share": (
        "us-gaap",
        [
            "CommonStockDividendsPerShareDeclared",
            "CommonStockDividendsPerShareCashPaid",
        ],
        "per_share",
    ),
    "share_repurchases": (
        "us-gaap",
        [
            "PaymentsForRepurchaseOfCommonStock",
            "PaymentsForRepurchaseOfEquity",
            "StockRepurchasedDuringPeriodValue",
        ],
        "duration",
    ),
    "cash_and_equivalents": (
        "us-gaap",
        [
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsAndShortTermInvestments",
            "Cash",
        ],
        "instant",
    ),
    "short_term_investments": (
        "us-gaap",
        [
            "ShortTermInvestments",
            "MarketableSecuritiesCurrent",
            "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
        ],
        "instant",
    ),
    "short_term_debt": (
        "us-gaap",
        [
            "ShortTermBorrowings",
            "LongTermDebtCurrent",
            "DebtCurrent",
            "CommercialPaper",
        ],
        "instant",
    ),
    "long_term_debt": (
        "us-gaap",
        [
            "LongTermDebtNoncurrent",
            "LongTermDebt",
            "LongTermDebtAndCapitalLeaseObligations",
        ],
        "instant",
    ),
    "operating_lease_liability_noncurrent": (
        "us-gaap",
        [
            "OperatingLeaseLiabilityNoncurrent",
            "OperatingLeaseLiability",
        ],
        "instant",
    ),
    "operating_lease_liability_current": (
        "us-gaap",
        [
            "OperatingLeaseLiabilityCurrent",
        ],
        "instant",
    ),
    "finance_lease_liability_noncurrent": (
        "us-gaap",
        [
            "FinanceLeaseLiabilityNoncurrent",
            "FinanceLeaseLiability",
        ],
        "instant",
    ),
    "finance_lease_liability_current": (
        "us-gaap",
        [
            "FinanceLeaseLiabilityCurrent",
        ],
        "instant",
    ),
    "stockholders_equity": (
        "us-gaap",
        [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ],
        "instant",
    ),
    "retained_earnings": (
        "us-gaap",
        [
            "RetainedEarningsAccumulatedDeficit",
        ],
        "instant",
    ),
    "treasury_stock_value": (
        "us-gaap",
        [
            "TreasuryStockValue",
            "TreasuryStockCommonValue",
        ],
        "instant",
    ),
    "minority_interest": (
        "us-gaap",
        [
            "MinorityInterest",
        ],
        "instant",
    ),
    "preferred_stock": (
        "us-gaap",
        [
            "PreferredStockValue",
            "TemporaryEquityCarryingAmountAttributableToParent",
        ],
        "instant",
    ),
    "equity_method_investments": (
        "us-gaap",
        [
            "EquityMethodInvestments",
            "InvestmentsInAffiliatesSubsidiariesAssociatesAndJointVentures",
        ],
        "instant",
    ),
    "goodwill": (
        "us-gaap",
        [
            "Goodwill",
        ],
        "instant",
    ),
    "intangible_assets": (
        "us-gaap",
        [
            "IntangibleAssetsNetExcludingGoodwill",
            "FiniteLivedIntangibleAssetsNet",
        ],
        "instant",
    ),
    "total_assets": (
        "us-gaap",
        [
            "Assets",
        ],
        "instant",
    ),
    "total_liabilities": (
        "us-gaap",
        [
            "Liabilities",
        ],
        "instant",
    ),
    # Financial / Banking extras
    "net_interest_income": (
        "us-gaap",
        [
            "InterestIncomeExpenseNet",
            "InterestIncomeExpenseAfterProvisionForLoanLoss",
        ],
        "duration",
    ),
    "provision_for_credit_losses": (
        "us-gaap",
        [
            "ProvisionForLoanLossesExpensed",
            "ProvisionForLoanLeaseAndOtherLosses",
            "ProvisionForCreditLosses",
        ],
        "duration",
    ),
}


def _html_to_structured_text(html: str) -> str:
    """Convert SEC HTML filing to readable text while preserving financial tables."""
    soup = BeautifulSoup(html, "lxml")

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "head"]):
        tag.decompose()

    # Convert HTML tables into compact pipe-delimited markdown-style blocks
    for table in soup.find_all("table"):
        rows_out: list[str] = []
        for tr in table.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", td.get_text(" ", strip=True))
                for td in tr.find_all(["th", "td"])
            ]
            # Collapse empty spacer cells commonly used in SEC filings
            non_empty = [c for c in cells if c and c != "$"]
            if not non_empty:
                continue
            # Merge standalone currency signs cleanly
            cleaned: list[str] = []
            i = 0
            while i < len(cells):
                c = cells[i]
                if not c:
                    i += 1
                    continue
                if c in ("$", "(", "%") and i + 1 < len(cells) and cells[i + 1]:
                    cleaned.append(c + cells[i + 1])
                    i += 2
                    continue
                if c == ")" and cleaned:
                    cleaned[-1] = cleaned[-1] + ")"
                    i += 1
                    continue
                cleaned.append(c)
                i += 1
            if cleaned:
                rows_out.append(" | ".join(cleaned))
        if rows_out:
            replacement = "\n" + "\n".join(rows_out) + "\n"
            table.replace_with(replacement)
        else:
            table.decompose()

    text = soup.get_text("\n")
    # Clean excess blank lines and non-breaking spaces
    text = text.replace("\xa0", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    compact: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                compact.append("")
        else:
            blank_count = 0
            compact.append(line)
    return "\n".join(compact).strip()


@dataclass
class CompanyInfo:
    ticker: str
    cik: str  # 10-digit zero-padded string
    cik_int: int
    name: str
    sic: str = ""
    sic_description: str = ""
    fiscal_year_end: str = ""
    exchanges: list[str] | None = None


class SECEdgarClient:
    """Async client for SEC EDGAR APIs with caching and rate-limiting."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        *,
        library_dir: Path | None = None,
        ticker: str | None = None,
        metadata_ttl_seconds: int = 21600,
        force_refresh: bool = False,
    ) -> None:
        self.user_agent = user_agent or "StockAgentResearch/0.1 contact@example.com"
        self.cache_dir = cache_dir / "edgar"
        self.library_dir = library_dir
        self.default_ticker = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper()) if ticker else ""
        self._cik_to_ticker: dict[str, str] = {}
        if self.library_dir is None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            (self.library_dir / "_global").mkdir(parents=True, exist_ok=True)
        self.metadata_ttl_seconds = max(60, int(metadata_ttl_seconds))
        self.force_refresh = bool(force_refresh)
        self._lock = asyncio.Lock()
        self._last_request_ts = 0.0
        self._min_interval = 0.16  # <= ~6 req/sec (SEC limit is 10 req/sec)

    def _resolve_ticker_for_cik(self, cik: str) -> str:
        if cik in self._cik_to_ticker:
            return self._cik_to_ticker[cik]
        if self.library_dir is not None:
            # Prefer existing company folders whose manifest matches this CIK
            for d in self.library_dir.iterdir():
                if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
                    continue
                mp = d / "manifest.json"
                if mp.exists():
                    try:
                        if json.loads(mp.read_text(encoding="utf-8")).get("cik") == cik:
                            self._cik_to_ticker[cik] = d.name
                            return d.name
                    except Exception:
                        pass
            # Fallback to global company_tickers.json
            for tf in (
                self.library_dir / "_global" / "company_tickers.json",
                self.cache_dir / "company_tickers.json",
            ):
                if tf.exists():
                    try:
                        for entry in json.loads(tf.read_text(encoding="utf-8")).values():
                            if f"{int(entry['cik_str']):010d}" == cik:
                                sym = re.sub(r"[^A-Za-z0-9._-]", "", str(entry.get("ticker", "")).upper())
                                if sym:
                                    self._cik_to_ticker[cik] = sym
                                    return sym
                    except Exception:
                        pass
        return self.default_ticker

    def _resolve_cache_path(self, cache_key: str, ticker_hint: str | None = None) -> Path:
        if self.library_dir is None:
            return self.cache_dir / cache_key
        if cache_key == "company_tickers.json":
            return self.library_dir / "_global" / "company_tickers.json"
        sym = re.sub(r"[^A-Za-z0-9._-]", "", ticker_hint.strip().upper()) if ticker_hint else ""
        if not sym:
            m = re.search(r"_(\d{10})(?:[._]|$)", cache_key)
            if m:
                sym = self._resolve_ticker_for_cik(m.group(1))
        preferred = (self.library_dir / sym / "sec" / cache_key) if sym else (self.cache_dir / cache_key)
        if preferred.exists():
            return preferred
        # Dual-class CIK fallback: if another ticker folder (e.g. GOOGL vs GOOG) already has this exact SEC file, reuse it!
        if self.library_dir.exists():
            for d in self.library_dir.iterdir():
                if d.is_dir() and not d.name.startswith("_") and not d.name.startswith("."):
                    alt = d / "sec" / cache_key
                    if alt.exists():
                        return alt
        return preferred

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
        }

    async def _get_bytes(
        self,
        url: str,
        cache_key: str,
        ttl_seconds: int | None = None,
        *,
        force_refresh: bool = False,
        ticker_hint: str | None = None,
    ) -> bytes:
        cache_path = self._resolve_cache_path(cache_key, ticker_hint=ticker_hint)
        legacy_path = self.cache_dir / cache_key
        read_path = cache_path if cache_path.exists() else (legacy_path if legacy_path.exists() else None)

        bypass = self.force_refresh or force_refresh
        if read_path is not None and not bypass:
            if ttl_seconds is None:
                return read_path.read_bytes()
            age = time.time() - read_path.stat().st_mtime
            if age < ttl_seconds:
                return read_path.read_bytes()

        async with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_request_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request_ts = time.monotonic()

            try:
                async with httpx.AsyncClient(
                    headers=self._headers(),
                    timeout=httpx.Timeout(30.0, read=60.0),
                    follow_redirects=True,
                ) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    content = resp.content
            except httpx.HTTPError:
                if read_path is not None:
                    return read_path.read_bytes()
                raise

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(content)
        return content

    async def _get_json(
        self,
        url: str,
        cache_key: str,
        ttl_seconds: int | None = 86400,
        *,
        force_refresh: bool = False,
    ) -> Any:
        raw = await self._get_bytes(url, cache_key, ttl_seconds=ttl_seconds, force_refresh=force_refresh)
        return json.loads(raw.decode("utf-8"))

    async def lookup_company(self, ticker: str) -> CompanyInfo:
        ticker_clean = ticker.strip().upper().replace(".", "-")
        tickers_data = await self._get_json(
            SEC_TICKERS_URL,
            "company_tickers.json",
            ttl_seconds=86400,
        )
        matched = None
        for entry in tickers_data.values():
            sym = str(entry.get("ticker", "")).upper()
            if sym == ticker_clean or sym == ticker.strip().upper():
                matched = entry
                break
        if not matched:
            raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR company_tickers.json")

        cik_int = int(matched["cik_str"])
        cik_padded = f"{cik_int:010d}"
        resolved_sym = str(matched["ticker"]).upper()
        # Preserve caller's ticker alias (e.g. GOOG) if it matches this CIK
        caller_clean = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper())
        self._cik_to_ticker[cik_padded] = caller_clean or resolved_sym
        submissions = await self.get_submissions(cik_padded)

        return CompanyInfo(
            ticker=str(matched["ticker"]).upper(),
            cik=cik_padded,
            cik_int=cik_int,
            name=submissions.get("name") or str(matched.get("title", "")),
            sic=str(submissions.get("sic", "")),
            sic_description=str(submissions.get("sicDescription", "")),
            fiscal_year_end=str(submissions.get("fiscalYearEnd", "")),
            exchanges=list(submissions.get("exchanges", []) or []),
        )

    async def get_submissions(self, cik_padded: str, *, force_refresh: bool = False) -> dict[str, Any]:
        return await self._get_json(
            SEC_SUBMISSIONS_URL.format(cik=cik_padded),
            f"submissions_{cik_padded}.json",
            ttl_seconds=self.metadata_ttl_seconds,
            force_refresh=force_refresh,
        )

    async def get_company_facts_raw(self, cik_padded: str, *, force_refresh: bool = False) -> dict[str, Any]:
        return await self._get_json(
            SEC_FACTS_URL.format(cik=cik_padded),
            f"facts_{cik_padded}.json",
            ttl_seconds=self.metadata_ttl_seconds,
            force_refresh=force_refresh,
        )

    async def list_filings(
        self,
        ticker: str,
        forms: list[str] | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        info = await self.lookup_company(ticker)
        subs = await self.get_submissions(info.cik)
        recent = subs.get("filings", {}).get("recent", {})

        allowed_forms = set(f.upper() for f in (forms or ["10-K", "10-Q", "8-K", "DEF 14A"]))
        accessions = recent.get("accessionNumber", [])
        form_list = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        primary_docs = recent.get("primaryDocument", [])
        descriptions = recent.get("primaryDocDescription", [])
        items_list = recent.get("items", [])

        results: list[dict[str, Any]] = []
        for idx, form in enumerate(form_list):
            if form.upper() not in allowed_forms:
                continue
            acc = accessions[idx]
            acc_no_dash = acc.replace("-", "")
            doc = primary_docs[idx] if idx < len(primary_docs) else ""
            url = f"{SEC_ARCHIVE_BASE}/{info.cik_int}/{acc_no_dash}/{doc}" if doc else ""
            results.append(
                {
                    "form": form,
                    "filing_date": filing_dates[idx] if idx < len(filing_dates) else "",
                    "report_date": report_dates[idx] if idx < len(report_dates) else "",
                    "accession_number": acc,
                    "primary_document": doc,
                    "description": descriptions[idx] if idx < len(descriptions) else "",
                    "items": parse_sec_items(items_list[idx] if idx < len(items_list) else []),
                    "url": url,
                }
            )
            if len(results) >= limit:
                break

        return {
            "company": {
                "ticker": info.ticker,
                "name": info.name,
                "cik": info.cik,
                "sic": info.sic,
                "sic_description": info.sic_description,
                "fiscal_year_end": info.fiscal_year_end,
            },
            "filings": results,
        }

    async def list_filing_documents(self, ticker: str, accession_number: str) -> dict[str, Any]:
        """List all documents/exhibits inside a specific filing (useful for 8-K EX-99.1 earnings releases)."""
        info = await self.lookup_company(ticker)
        acc_clean = accession_number.strip()
        acc_no_dash = acc_clean.replace("-", "")
        index_url = f"{SEC_ARCHIVE_BASE}/{info.cik_int}/{acc_no_dash}/index.json"
        data = await self._get_json(
            index_url,
            f"filing_index_{info.cik}_{acc_no_dash}.json",
            ttl_seconds=None,  # Filing contents are immutable
        )
        items = data.get("directory", {}).get("item", [])
        docs = []
        for item in items:
            name = str(item.get("name", ""))
            if name.lower().endswith((".htm", ".html", ".txt", ".xml")):
                docs.append(
                    {
                        "name": name,
                        "size": item.get("size"),
                        "type": item.get("type"),
                        "url": f"{SEC_ARCHIVE_BASE}/{info.cik_int}/{acc_no_dash}/{name}",
                    }
                )
        return {
            "ticker": info.ticker,
            "accession_number": acc_clean,
            "documents": docs[:50],
        }

    async def _get_filing_text(
        self,
        info: CompanyInfo,
        accession_number: str,
        document: str | None = None,
    ) -> tuple[str, str]:
        acc_clean = accession_number.strip()
        acc_no_dash = acc_clean.replace("-", "")

        if not document:
            subs = await self.get_submissions(info.cik)
            recent = subs.get("filings", {}).get("recent", {})
            accessions = recent.get("accessionNumber", [])
            primary_docs = recent.get("primaryDocument", [])
            for idx, acc in enumerate(accessions):
                if acc == acc_clean:
                    document = primary_docs[idx]
                    break
        if not document:
            raise ValueError(
                f"Could not resolve primary document for accession {acc_clean}. "
                "Call sec_list_filing_documents and specify document name."
            )

        url = f"{SEC_ARCHIVE_BASE}/{info.cik_int}/{acc_no_dash}/{document}"
        safe_doc = re.sub(r"[^A-Za-z0-9._-]", "_", document)
        text_key = f"text_{info.cik}_{acc_no_dash}_{safe_doc}.txt"
        text_cache_path = self._resolve_cache_path(text_key, ticker_hint=info.ticker)
        legacy_text_path = self.cache_dir / text_key

        if text_cache_path.exists():
            return text_cache_path.read_text(encoding="utf-8", errors="replace"), url
        if legacy_text_path.exists():
            return legacy_text_path.read_text(encoding="utf-8", errors="replace"), url

        raw_bytes = await self._get_bytes(
            url,
            f"raw_{info.cik}_{acc_no_dash}_{safe_doc}",
            ttl_seconds=None,
            ticker_hint=info.ticker,
        )
        raw_str = raw_bytes.decode("utf-8", errors="replace")
        if document.lower().endswith((".htm", ".html")):
            parsed = _html_to_structured_text(raw_str)
        else:
            parsed = raw_str
        text_cache_path.parent.mkdir(parents=True, exist_ok=True)
        text_cache_path.write_text(parsed, encoding="utf-8")
        return parsed, url

    async def search_filing(
        self,
        ticker: str,
        accession_number: str,
        query: str,
        document: str | None = None,
        context_chars: int = 1800,
        max_matches: int = 6,
    ) -> dict[str, Any]:
        """Search inside a statutory filing HTML/text and return excerpts with tables preserved."""
        info = await self.lookup_company(ticker)
        text, url = await self._get_filing_text(info, accession_number, document=document)

        pattern = re.compile(re.escape(query), re.IGNORECASE)
        matches = []
        last_end = -1
        for m in pattern.finditer(text):
            if m.start() < last_end:
                continue
            start = max(0, m.start() - context_chars // 3)
            end = min(len(text), m.end() + (context_chars * 2) // 3)
            matches.append(
                {
                    "offset": m.start(),
                    "excerpt": text[start:end],
                }
            )
            last_end = end
            if len(matches) >= max_matches:
                break

        res: dict[str, Any] = {
            "ticker": info.ticker,
            "accession_number": accession_number,
            "url": url,
            "query": query,
            "total_length": len(text),
            "match_count": len(matches),
            "matches": matches,
        }

        # Helpful automatic hints for 8-K cover pages so agents never miss EX-99.1 or non-matching Items
        is_8k_cover = len(text) < 120_000 and bool(re.search(r"FORM\s+8-K", text, re.IGNORECASE))
        doc_lower = (document or "").lower()
        is_already_exhibit = ("99" in doc_lower) or ("exhibit" in doc_lower) or ("ex-" in doc_lower)
        if is_8k_cover and not is_already_exhibit:
            if re.search(r"Exhibit\s*99\.1|\b99\.1\b", text, re.IGNORECASE):
                res["exhibit_hint"] = (
                    "该 8-K 封面引用了 Exhibit 99.1 附件（可能含重编分部财报、长期战略/利润率目标、业绩公告或重大交易详情）；"
                    "请调用 sec_list_filing_documents 查看附件清单并用 sec_search_filing(document=...) 核查 EX-99.1。"
                )
            if len(matches) == 0:
                m_item = re.search(r"\bItem\s+\d+\.\d+", text, re.IGNORECASE)
                start_idx = m_item.start() if m_item else 0
                res["filing_summary_preview"] = text[start_idx : start_idx + 1200]

        return res

    async def read_filing_excerpt(
        self,
        ticker: str,
        accession_number: str,
        offset: int = 0,
        length: int = 12000,
        document: str | None = None,
    ) -> dict[str, Any]:
        info = await self.lookup_company(ticker)
        text, url = await self._get_filing_text(info, accession_number, document=document)
        length = min(max(length, 500), 25000)
        offset = max(0, offset)
        return {
            "ticker": info.ticker,
            "accession_number": accession_number,
            "url": url,
            "total_length": len(text),
            "offset": offset,
            "end_offset": min(len(text), offset + length),
            "text": text[offset : offset + length],
        }

    async def get_financial_facts(
        self,
        ticker: str,
        years: int = 11,
        include_quarterly: bool = True,
        metrics: list[str] | None = None,
        compact: bool = False,
    ) -> dict[str, Any]:
        """Extract structured annual and quarterly XBRL GAAP facts with full provenance.

        When compact=True, formats annual/quarterly data into compact Markdown tables
        (preventing JSON truncation while preserving full 11-year coverage across all metrics,
        synthesizing ending_shares from issued-treasury/DEI, and adding derived financial &
        Buffett moat ratios).
        """
        info = await self.lookup_company(ticker)
        facts_json = await self.get_company_facts_raw(info.cik)
        facts_root = facts_json.get("facts", {})

        selected_metrics = list(metrics) if metrics else list(METRIC_TAGS.keys())
        # Ensure helper tags for ending_shares synthesis are loaded if ending_shares is requested
        fetch_metrics = list(selected_metrics)
        if "ending_shares" in fetch_metrics:
            for aux in ("shares_issued", "treasury_shares"):
                if aux not in fetch_metrics:
                    fetch_metrics.append(aux)
        if "gross_profit" in fetch_metrics:
            for aux in ("revenue", "cost_of_revenue"):
                if aux not in fetch_metrics:
                    fetch_metrics.append(aux)

        annual_out: dict[str, list[dict[str, Any]]] = {}
        quarterly_out: dict[str, list[dict[str, Any]]] = {}
        tag_used: dict[str, str] = {}

        def _days_between(start: str | None, end: str | None) -> int | None:
            if not start or not end:
                return None
            try:
                y1, m1, d1 = (int(x) for x in start.split("-"))
                y2, m2, d2 = (int(x) for x in end.split("-"))
                return (y2 - y1) * 365 + (m2 - m1) * 30 + (d2 - d1)
            except Exception:
                return None

        def _extract_entries(taxonomy: str, tag: str) -> tuple[str, list[dict[str, Any]]]:
            concept = facts_root.get(taxonomy, {}).get(tag, {})
            units = concept.get("units", {})
            if not units:
                return "", []
            # Prefer USD, USD/shares, shares
            for preferred in ("USD", "USD/shares", "shares"):
                if preferred in units:
                    return preferred, units[preferred]
            first_unit = next(iter(units.keys()))
            return first_unit, units[first_unit]

        for metric_name in fetch_metrics:
            if metric_name not in METRIC_TAGS:
                continue
            taxonomy, candidates, kind = METRIC_TAGS[metric_name]

            # Gather entries across all candidate tags, preferring earlier tags on tie
            annual_by_end: dict[str, dict[str, Any]] = {}
            quarterly_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            used_tags: list[str] = []

            for priority, tag in enumerate(candidates):
                unit, entries = _extract_entries(taxonomy, tag)
                if not entries:
                    continue
                used_tags.append(f"{taxonomy}:{tag} ({unit})")

                for e in entries:
                    form = str(e.get("form", "")).upper()
                    if form not in ("10-K", "10-K/A", "10-Q", "10-Q/A"):
                        continue
                    end = str(e.get("end", ""))
                    start = e.get("start")
                    filed = str(e.get("filed", ""))
                    val = e.get("val")
                    fp = str(e.get("fp", ""))
                    fy = e.get("fy")
                    accn = str(e.get("accn", ""))
                    if val is None or not end:
                        continue

                    duration_days = _days_between(start, end)
                    is_annual = False
                    period_label = fp

                    if kind in ("instant", "shares_instant"):
                        if form.startswith("10-K") and fp == "FY":
                            is_annual = True
                        elif form.startswith("10-Q"):
                            is_annual = False
                        else:
                            # Some instant items on 10-K have fp == FY or empty
                            is_annual = form.startswith("10-K")
                    else:
                        # Duration / per-share / weighted average shares
                        if duration_days is not None and 330 <= duration_days <= 385:
                            is_annual = True
                            period_label = "FY"
                        elif form.startswith("10-Q") and duration_days is not None:
                            is_annual = False
                            if 70 <= duration_days <= 110:
                                period_label = f"{fp}_3M"
                            elif 160 <= duration_days <= 200:
                                period_label = f"{fp}_6M_YTD"
                            elif 250 <= duration_days <= 295:
                                period_label = f"{fp}_9M_YTD"
                            else:
                                period_label = f"{fp}_{duration_days}d"
                        else:
                            continue

                    record = {
                        "end": end,
                        "start": start,
                        "val": val,
                        "unit": unit,
                        "form": form,
                        "fy": fy,
                        "fp": period_label,
                        "filed": filed,
                        "accession_number": accn,
                        "tag": tag,
                        "_priority": priority,
                    }

                    if is_annual:
                        # Group by fiscal year-end date (YYYY-MM); keep latest filed (handles restatements!)
                        # and highest priority tag
                        key = end[:7]
                        prev = annual_by_end.get(key)
                        if prev is None or (
                            (record["filed"], -record["_priority"])
                            > (prev["filed"], -prev["_priority"])
                        ):
                            annual_by_end[key] = record
                    elif include_quarterly:
                        qkey = (end, period_label)
                        prev = quarterly_by_key.get(qkey)
                        if prev is None or (
                            (record["filed"], -record["_priority"])
                            > (prev["filed"], -prev["_priority"])
                        ):
                            quarterly_by_key[qkey] = record

            # Sort descending by end date and trim
            annual_sorted = sorted(
                annual_by_end.values(),
                key=lambda x: x["end"],
                reverse=True,
            )[:years]
            for r in annual_sorted:
                r.pop("_priority", None)

            if annual_sorted:
                annual_out[metric_name] = annual_sorted
                tag_used[metric_name] = ", ".join(used_tags[:3])

            if include_quarterly:
                q_sorted = sorted(
                    quarterly_by_key.values(),
                    key=lambda x: (x["end"], x["fp"]),
                    reverse=True,
                )[:12]
                for r in q_sorted:
                    r.pop("_priority", None)
                if q_sorted:
                    quarterly_out[metric_name] = q_sorted

        # Extract full DEI EntityCommonStockSharesOutstanding (cover page shares)
        dei_shares = []
        dei_concept = facts_root.get("dei", {}).get("EntityCommonStockSharesOutstanding", {})
        for unit, entries in dei_concept.get("units", {}).items():
            for e in entries:
                if str(e.get("form", "")).upper() in ("10-K", "10-Q", "10-K/A", "10-Q/A"):
                    dei_shares.append(
                        {
                            "end": e.get("end"),
                            "val": e.get("val"),
                            "unit": unit,
                            "form": e.get("form"),
                            "fy": e.get("fy"),
                            "filed": e.get("filed"),
                            "accession_number": e.get("accn"),
                        }
                    )
        dei_shares.sort(key=lambda x: (str(x.get("filed", "")), str(x.get("end", ""))), reverse=True)

        # Synthesize ending_shares from (shares_issued - treasury_shares) and 10-K DEI cover page
        if "ending_shares" in selected_metrics:
            existing_end = {r["end"][:7]: r for r in annual_out.get("ending_shares", [])}
            issued_map = {r["end"][:7]: r for r in annual_out.get("shares_issued", [])}
            treas_map = {r["end"][:7]: r for r in annual_out.get("treasury_shares", [])}
            for ym, iss in issued_map.items():
                if ym not in existing_end and ym in treas_map:
                    net_sh = iss["val"] - treas_map[ym]["val"]
                    if net_sh > 0:
                        existing_end[ym] = {
                            "end": iss["end"],
                            "start": None,
                            "val": net_sh,
                            "unit": "shares",
                            "form": iss["form"],
                            "fy": iss.get("fy"),
                            "fp": "FY",
                            "filed": iss["filed"],
                            "accession_number": iss["accession_number"],
                            "tag": "computed:CommonStockSharesIssued-TreasuryStockShares",
                        }
            # Fallback to 10-K cover-page DEI shares by fiscal year
            existing_years = {k[:4] for k in existing_end}
            for ds in dei_shares:
                if str(ds.get("form", "")).upper().startswith("10-K") and ds.get("val"):
                    # 10-K cover page date is typically Jan/Feb of year+1 for FY ending Dec
                    fy_num = ds.get("fy")
                    end_str = str(ds.get("end", ""))
                    yr_key = str(fy_num) if fy_num else end_str[:4]
                    if yr_key and yr_key not in existing_years:
                        existing_years.add(yr_key)
                        existing_end[f"{yr_key}-12"] = {
                            "end": f"{yr_key}-12-31",
                            "start": None,
                            "val": ds["val"],
                            "unit": ds.get("unit", "shares"),
                            "form": ds["form"],
                            "fy": fy_num,
                            "fp": "FY_cover",
                            "filed": ds.get("filed", ""),
                            "accession_number": ds.get("accession_number", ""),
                            "tag": "dei:EntityCommonStockSharesOutstanding(10-K_cover)",
                        }
            if existing_end:
                annual_out["ending_shares"] = sorted(
                    existing_end.values(), key=lambda x: x["end"], reverse=True
                )[:years]
                if "ending_shares" not in tag_used:
                    tag_used["ending_shares"] = "synthesized:issued-treasury / dei:EntityCommonStockSharesOutstanding"

        # Synthesize consolidated pretax_income from Domestic + Foreign when consolidated tag is absent
        if "pretax_income" in selected_metrics:
            existing_pt = {r["end"][:7]: r for r in annual_out.get("pretax_income", [])}
            _, dom_entries = _extract_entries(
                "us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"
            )
            _, for_entries = _extract_entries(
                "us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesForeign"
            )
            if dom_entries and for_entries:
                def _annual_map(entries_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
                    out_m: dict[str, dict[str, Any]] = {}
                    for e in entries_list:
                        form = str(e.get("form", "")).upper()
                        if form not in ("10-K", "10-K/A"):
                            continue
                        end = str(e.get("end", ""))
                        start = e.get("start")
                        val = e.get("val")
                        if val is None or not end:
                            continue
                        dd = _days_between(start, end)
                        if dd is None or not (330 <= dd <= 385):
                            continue
                        key = end[:7]
                        prev = out_m.get(key)
                        if prev is None or str(e.get("filed", "")) > str(prev.get("filed", "")):
                            out_m[key] = e
                    return out_m

                dom_map = _annual_map(dom_entries)
                for_map = _annual_map(for_entries)
                for ym, de in dom_map.items():
                    if ym not in existing_pt and ym in for_map:
                        fe = for_map[ym]
                        existing_pt[ym] = {
                            "end": de["end"],
                            "start": de.get("start"),
                            "val": float(de["val"]) + float(fe["val"]),
                            "unit": "USD",
                            "form": str(de.get("form", "10-K")),
                            "fy": de.get("fy"),
                            "fp": "FY",
                            "filed": str(de.get("filed", "")),
                            "accession_number": str(de.get("accn", "")),
                            "tag": "computed:Domestic+ForeignPretaxIncome",
                        }
                if existing_pt:
                    annual_out["pretax_income"] = sorted(
                        existing_pt.values(), key=lambda x: x["end"], reverse=True
                    )[:years]
                    if "pretax_income" not in tag_used:
                        tag_used["pretax_income"] = "computed:Domestic+ForeignPretaxIncome"

        # Synthesize gross_profit if missing but revenue and cost_of_revenue exist
        if "gross_profit" in selected_metrics and "gross_profit" not in annual_out:
            rev_map = {r["end"][:7]: r for r in annual_out.get("revenue", [])}
            cor_map = {r["end"][:7]: r for r in annual_out.get("cost_of_revenue", [])}
            gp_rows = []
            for ym, rv in rev_map.items():
                if ym in cor_map:
                    gp_rows.append(
                        {
                            "end": rv["end"],
                            "start": rv.get("start"),
                            "val": rv["val"] - cor_map[ym]["val"],
                            "unit": rv["unit"],
                            "form": rv["form"],
                            "fy": rv.get("fy"),
                            "fp": "FY",
                            "filed": rv["filed"],
                            "accession_number": rv["accession_number"],
                            "tag": "computed:revenue-cost_of_revenue",
                        }
                    )
            if gp_rows:
                annual_out["gross_profit"] = sorted(gp_rows, key=lambda x: x["end"], reverse=True)[:years]
                tag_used["gross_profit"] = "computed:revenue-cost_of_revenue"

        if not compact:
            return {
                "company": {
                    "ticker": info.ticker,
                    "name": info.name,
                    "cik": info.cik,
                    "fiscal_year_end": info.fiscal_year_end,
                },
                "source_url": SEC_FACTS_URL.format(cik=info.cik),
                "annual": {k: v for k, v in annual_out.items() if k in selected_metrics},
                "quarterly_and_ytd": (
                    {k: v for k, v in quarterly_out.items() if k in selected_metrics}
                    if include_quarterly
                    else {}
                ),
                "latest_cover_page_shares": dei_shares[:6],
                "xbrl_tags_matched": tag_used,
                "notes": (
                    "Values are raw statutory XBRL figures directly from SEC EDGAR 10-K/10-Q filings "
                    "(most recently filed version per period to capture restatements). "
                    "Verify segment tables, footnotes, non-GAAP reconciliations, leases, and one-time items "
                    "in the actual filing text using sec_search_filing."
                ),
            }

        return self._format_compact_facts(
            info=info,
            selected_metrics=selected_metrics,
            annual_out=annual_out,
            quarterly_out=quarterly_out if include_quarterly else {},
            dei_shares=dei_shares,
            tag_used=tag_used,
            years=years,
        )

    def _format_compact_facts(
        self,
        info: CompanyInfo,
        selected_metrics: list[str],
        annual_out: dict[str, list[dict[str, Any]]],
        quarterly_out: dict[str, list[dict[str, Any]]],
        dei_shares: list[dict[str, Any]],
        tag_used: dict[str, str],
        years: int,
    ) -> dict[str, Any]:
        """Build zero-truncation compact Markdown tables + derived ratios from XBRL facts."""
        # Collect sorted fiscal year keys (YYYY) from annual_out
        all_ends: set[str] = set()
        val_by_metric_yr: dict[str, dict[str, float]] = {}
        tag_by_metric_yr: dict[str, dict[str, str]] = {}
        provenance_by_yr: dict[str, dict[str, str]] = {}

        for m, rows in annual_out.items():
            m_map: dict[str, float] = {}
            t_map: dict[str, str] = {}
            for r in rows:
                yr = str(r["end"])[:4]
                if yr not in m_map:
                    m_map[yr] = float(r["val"])
                    t_map[yr] = str(r.get("tag", ""))
                    all_ends.add(yr)
                    if yr not in provenance_by_yr and r.get("accession_number"):
                        provenance_by_yr[yr] = {
                            "end": str(r["end"]),
                            "form": str(r["form"]),
                            "filed": str(r["filed"]),
                            "accn": str(r["accession_number"]),
                        }
            val_by_metric_yr[m] = m_map
            tag_by_metric_yr[m] = t_map

        sorted_years = sorted(all_ends, reverse=True)[:years]

        def _fmt_val(metric: str, v: float | None) -> str:
            if v is None:
                return "-"
            kind = METRIC_TAGS.get(metric, ("", [], "duration"))[2]
            if kind == "per_share":
                return f"{v:.2f}"
            if kind in ("shares", "shares_instant"):
                return f"{v / 1e6:.2f}"
            return f"{v / 1e6:,.1f}"

        # 1. Annual Markdown Table (USD millions / shares millions / USD per share)
        ann_header = "| metric (USDm / sh_m / $/sh) | " + " | ".join(sorted_years) + " |"
        ann_sep = "|---|" + "|".join(["---:"] * len(sorted_years)) + "|"
        ann_lines = [ann_header, ann_sep]
        for m in selected_metrics:
            if m not in val_by_metric_yr:
                continue
            row_cells = [_fmt_val(m, val_by_metric_yr[m].get(yr)) for yr in sorted_years]
            ann_lines.append(f"| {m} | " + " | ".join(row_cells) + " |")

        # 2. Quarterly / YTD Markdown Table (latest 6 distinct (end, fp) columns for TTM calculation)
        q_cols_set: set[tuple[str, str]] = set()
        q_map: dict[str, dict[tuple[str, str], float]] = {}
        for m in selected_metrics:
            rows = quarterly_out.get(m, [])
            if not rows:
                continue
            mm: dict[tuple[str, str], float] = {}
            for r in rows:
                col = (str(r["end"]), str(r["fp"]))
                if col not in mm:
                    mm[col] = float(r["val"])
                    q_cols_set.add(col)
            q_map[m] = mm

        # Prioritize YTD columns (9M_YTD, 6M_YTD) and latest instant columns
        q_cols = sorted(q_cols_set, key=lambda x: (x[0], x[1]), reverse=True)[:8]
        q_lines: list[str] = []
        if q_cols:
            col_labels = [f"{c[0]}({c[1]})" for c in q_cols]
            q_lines.append("| metric | " + " | ".join(col_labels) + " |")
            q_lines.append("|---|" + "|".join(["---:"] * len(q_cols)) + "|")
            for m in selected_metrics:
                if m not in q_map:
                    continue
                cells = [_fmt_val(m, q_map[m].get(c)) for c in q_cols]
                if any(c != "-" for c in cells):
                    q_lines.append(f"| {m} | " + " | ".join(cells) + " |")

        # 3. Derived Financial & Buffett Moat Ratios Table
        ratio_rows: list[tuple[str, list[str]]] = []

        def _get(m: str, yr: str) -> float | None:
            return val_by_metric_yr.get(m, {}).get(yr)

        def _ratio_series(label: str, fn) -> None:
            vals = []
            has_any = False
            for yr in sorted_years:
                r = fn(yr)
                if r is not None:
                    has_any = True
                    vals.append(r)
                else:
                    vals.append("-")
            if has_any:
                ratio_rows.append((label, vals))

        def _pct(num: float | None, den: float | None) -> str | None:
            if num is None or den is None or den <= 0:
                return None
            return f"{num / den * 100:.1f}%"

        _ratio_series("gross_margin", lambda y: _pct(_get("gross_profit", y), _get("revenue", y)))
        _ratio_series("operating_margin", lambda y: _pct(_get("operating_income", y), _get("revenue", y)))
        _ratio_series("net_margin", lambda y: _pct(_get("net_income", y), _get("revenue", y)))
        _ratio_series("sga_to_gross_profit", lambda y: _pct(_get("sga_expense", y), _get("gross_profit", y)))
        _ratio_series("rd_to_gross_profit", lambda y: _pct(_get("rd_expense", y), _get("gross_profit", y)))
        _ratio_series("da_to_gross_profit", lambda y: _pct(_get("depreciation_amortization", y), _get("gross_profit", y)))
        _ratio_series("interest_to_ebit", lambda y: _pct(_get("interest_expense", y), _get("operating_income", y)))
        _ratio_series("capex_to_net_income", lambda y: _pct(_get("capex", y), _get("net_income", y)))
        _ratio_series("dividend_payout_ratio", lambda y: _pct(_get("dividends_paid", y), _get("net_income", y)))

        def _total_debt_no_double_count(y: str) -> float | None:
            """Compute total interest-bearing debt without double-counting LongTermDebtCurrent inside LongTermDebt."""
            ltd = _get("long_term_debt", y)
            std = _get("short_term_debt", y)
            if ltd is None and std is None:
                return None
            ltd_val = ltd or 0.0
            std_val = std or 0.0
            ltd_tag = tag_by_metric_yr.get("long_term_debt", {}).get(y, "")
            std_tag = tag_by_metric_yr.get("short_term_debt", {}).get(y, "")
            # LongTermDebt / LongTermDebtAndCapitalLeaseObligations ALREADY include current portion!
            if ltd is not None and ltd_tag in ("LongTermDebt", "LongTermDebtAndCapitalLeaseObligations") and std_tag == "LongTermDebtCurrent":
                return ltd_val
            return ltd_val + std_val

        def _eff_debt_rate(y: str) -> str | None:
            ie = _get("interest_expense", y)
            tot_d = _total_debt_no_double_count(y)
            if ie is None or tot_d is None or tot_d <= 0:
                return None
            return f"{ie / tot_d * 100:.2f}%"

        def _total_debt_str(y: str) -> str | None:
            tot_d = _total_debt_no_double_count(y)
            if tot_d is None:
                return None
            return f"{tot_d / 1e6:,.1f}"

        def _lt_debt_years(y: str) -> str | None:
            ltd = _get("long_term_debt", y)
            ni = _get("net_income", y)
            if ltd is None or ni is None or ni <= 0:
                return None
            return f"{ltd / ni:.1f}y"

        _ratio_series("total_debt_dedup_USDm", _total_debt_str)
        _ratio_series("effective_debt_interest_rate", _eff_debt_rate)
        _ratio_series("lt_debt_to_net_income_years", _lt_debt_years)

        ratio_lines: list[str] = []
        if ratio_rows:
            ratio_lines.append("| derived_ratio [计算] | " + " | ".join(sorted_years) + " |")
            ratio_lines.append("|---|" + "|".join(["---:"] * len(sorted_years)) + "|")
            for lbl, cells in ratio_rows:
                ratio_lines.append(f"| {lbl} | " + " | ".join(cells) + " |")

        return {
            "company": {
                "ticker": info.ticker,
                "name": info.name,
                "cik": info.cik,
                "fiscal_year_end": info.fiscal_year_end,
            },
            "source_url": SEC_FACTS_URL.format(cik=info.cik),
            "units": "Monetary values in USD millions; share counts in millions; per-share values in USD/share.",
            "annual_table_md": "\n".join(ann_lines),
            "quarterly_ytd_table_md": "\n".join(q_lines) if q_lines else "",
            "derived_ratios_table_md": "\n".join(ratio_lines) if ratio_lines else "",
            "annual_provenance": {yr: provenance_by_yr[yr] for yr in sorted_years if yr in provenance_by_yr},
            "latest_cover_page_shares": dei_shares[:6],
            "notes": (
                "Compact zero-truncation SEC EDGAR XBRL summary (latest filed version per period for restatements). "
                "ending_shares falls back to (CommonStockSharesIssued - TreasuryStockShares) and 10-K DEI cover page when needed. "
                "total_debt_dedup_USDm avoids double-counting LongTermDebtCurrent when long_term_debt uses total LongTermDebt; "
                "effective_debt_interest_rate divides interest_expense by deduped bond/note debt (excluding finance leases if reported separately). "
                "Verify segment tables, footnotes, non-GAAP reconciliations, leases, and one-time items via sec_search_filing."
            ),
        }

    async def fulltext_search(
        self,
        ticker: str,
        query: str,
        forms: list[str] | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search SEC EDGAR full-text index (EFTS) for a company's filings."""
        info = await self.lookup_company(ticker)
        params = {
            "q": f'"{query}"',
            "ciks": info.cik,
            "forms": ",".join(forms or ["10-K", "10-Q", "8-K"]),
        }
        async with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_request_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request_ts = time.monotonic()

            async with httpx.AsyncClient(
                headers=self._headers(),
                timeout=httpx.Timeout(20.0),
            ) as client:
                resp = await client.get(SEC_EFTS_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()

        hits = payload.get("hits", {}).get("hits", [])[:limit]
        results = []
        for h in hits:
            src = h.get("_source", {})
            adsh = src.get("adsh", "")
            results.append(
                {
                    "form": src.get("form"),
                    "file_date": src.get("file_date"),
                    "period_ending": src.get("period_ending"),
                    "accession_number": adsh,
                    "display_names": src.get("display_names"),
                    "file_description": src.get("file_description"),
                }
            )
        return {
            "ticker": info.ticker,
            "cik": info.cik,
            "query": query,
            "results": results,
        }
