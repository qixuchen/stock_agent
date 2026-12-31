"""Deterministic Stage 1 coverage dossier and Stage 1D verdict parser.

Builds a strictly market-blind coverage report for Stage 1D by cross-referencing:
1. SEC EDGAR submissions cache (.cache/edgar/submissions_<CIK>.json) vs filings actually opened in logs/stage_1*.jsonl
2. Local cached filing texts (.cache/edgar/text_<CIK>_*.txt)
3. Structural completeness of 01a_core.md, 01b_history.md, 01_data.md
4. Price-blind check on 01_market.md ONLY for whether a post-BS dividend payment date is missing
   (NEVER exposing stock price, market cap, or current valuation multiples to Stage 1D).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from stock_agent.data.sec_edgar import METRIC_TAGS, parse_sec_items


@dataclass
class Stage1DVerdict:
    verdict: str  # "PASS" | "REWORK"
    targets: list[str] = field(default_factory=list)  # subset of ["1a", "1b", "1c"]
    instructions_by_stage: dict[str, str] = field(default_factory=dict)
    summary: str = ""


_VERDICT_RE = re.compile(r"^\s*(?:#*\s*)?VERDICT\s*[:：]\s*(PASS|REWORK)\b", re.IGNORECASE)
_TARGETS_RE = re.compile(r"^\s*(?:#*\s*)?REWORK_TARGETS\s*[:：]\s*(.*)$", re.IGNORECASE)
_SECTION_RE = re.compile(r"^\s*#{2,4}\s*REWORK_(1A|1B|1C)\b", re.IGNORECASE)


def parse_stage1d_verdict(content: str) -> Stage1DVerdict:
    """Parse structured VERDICT, REWORK_TARGETS, and per-stage rework instructions from 01d_audit.md."""
    verdict = "PASS"
    targets: list[str] = []

    lines = content.splitlines()
    for line in lines[:25]:
        mv = _VERDICT_RE.match(line)
        if mv:
            verdict = mv.group(1).upper()
            continue
        mt = _TARGETS_RE.match(line)
        if mt:
            raw = mt.group(1).strip()
            if raw.upper() not in ("", "NONE", "N/A", "无"):
                found = re.findall(r"\b(1a|1b|1c)\b", raw, re.IGNORECASE)
                for s in found:
                    sl = s.lower()
                    if sl not in targets:
                        targets.append(sl)

    # Extract per-stage targeted rework instruction blocks (### REWORK_1A / 1B / 1C)
    instructions: dict[str, str] = {}
    cur_stage: str | None = None
    buf: list[str] = []
    for line in lines:
        ms = _SECTION_RE.match(line)
        if ms:
            if cur_stage and buf:
                instructions[cur_stage] = "\n".join(buf).strip()
            cur_stage = ms.group(1).lower()
            buf = []
            continue
        if cur_stage is not None:
            if re.match(r"^\s*##\s+", line):
                instructions[cur_stage] = "\n".join(buf).strip()
                cur_stage = None
                buf = []
            else:
                buf.append(line)
    if cur_stage and buf:
        instructions[cur_stage] = "\n".join(buf).strip()

    # Keep canonical order 1a -> 1b -> 1c; if REWORK with empty targets but instruction blocks exist, infer them
    if verdict == "REWORK" and not targets and instructions:
        targets = [s for s in ("1a", "1b", "1c") if s in instructions]
    else:
        targets = [s for s in ("1a", "1b", "1c") if s in targets]

    if verdict == "PASS":
        targets = []

    return Stage1DVerdict(
        verdict=verdict,
        targets=targets,
        instructions_by_stage=instructions,
        summary=f"VERDICT={verdict}, targets={targets or ['NONE']}",
    )


def _find_sec_cache_path(
    filename: str,
    *,
    ticker: str = "",
    library_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> Path | None:
    cands: list[Path] = []
    if library_dir is not None:
        if filename == "company_tickers.json":
            cands.append(library_dir / "_global" / filename)
        elif ticker:
            sym = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper())
            if sym:
                cands.append(library_dir / sym / "sec" / filename)
            if library_dir.exists():
                for d in library_dir.iterdir():
                    if d.is_dir() and not d.name.startswith("_") and not d.name.startswith("."):
                        p = d / "sec" / filename
                        if p not in cands:
                            cands.append(p)
    if cache_dir is not None:
        cands.append(cache_dir / "edgar" / filename)
    return next((p for p in cands if p.exists()), None)


def _lookup_cached_cik(
    ticker: str,
    cache_dir: Path,
    library_dir: Path | None = None,
) -> str | None:
    """Resolve 10-digit CIK purely from local company_tickers.json (zero network)."""
    tickers_file = _find_sec_cache_path(
        "company_tickers.json",
        ticker=ticker,
        library_dir=library_dir,
        cache_dir=cache_dir,
    )
    if tickers_file is None:
        return None
    try:
        data = json.loads(tickers_file.read_text(encoding="utf-8"))
        sym_clean = ticker.strip().upper().replace(".", "-")
        for entry in data.values():
            sym = str(entry.get("ticker", "")).upper()
            if sym == sym_clean or sym == ticker.strip().upper():
                return f"{int(entry['cik_str']):010d}"
    except Exception:
        return None
    return None


def _iter_stage_log_files(run_dir: Path, sid: str) -> list[Path]:
    """Return current + archived rework logs for a stage so cumulative tool calls are never lost."""
    logs_dir = run_dir / "logs"
    if not logs_dir.exists():
        return []
    files = sorted(logs_dir.glob(f"stage_{sid}_prev_*.jsonl"))
    cur = logs_dir / f"stage_{sid}.jsonl"
    if cur.exists():
        files.append(cur)
    return files


def _extract_sec_access_details(run_dir: Path) -> dict[str, Any]:
    """Inspect cumulative logs/stage_1{a,b,c}*.jsonl for accessed filings, substantive reads, and exhibit checks."""
    accessed: dict[str, set[str]] = {"1a": set(), "1b": set(), "1c": set()}
    substantive_read: set[str] = set()
    exhibit_checked: set[str] = set()

    for sid in ("1a", "1b", "1c"):
        for p in _iter_stage_log_files(run_dir, sid):
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                tool = rec.get("tool", "")
                args = rec.get("args", {}) or {}
                if tool in ("sec_search_filing", "sec_read_filing_excerpt", "sec_list_filing_documents"):
                    acc = str(args.get("accession_number", "")).strip()
                    if not acc:
                        continue
                    accessed[sid].add(acc)
                    doc = str(args.get("document", "") or "").strip()
                    doc_l = doc.lower()
                    if tool == "sec_list_filing_documents":
                        exhibit_checked.add(acc)
                        substantive_read.add(acc)
                    elif tool == "sec_read_filing_excerpt":
                        substantive_read.add(acc)
                        if "99" in doc_l or "exhibit" in doc_l or "ex-" in doc_l:
                            exhibit_checked.add(acc)
                    elif tool == "sec_search_filing":
                        q = str(args.get("query", "") or "").strip().lower()
                        # A narrow single-word "dividend" probe on an 8-K does NOT count as reading the filing body
                        if q not in ("dividend", "dividends", "payable"):
                            substantive_read.add(acc)
                        if "99" in doc_l or "exhibit" in doc_l or "ex-" in doc_l:
                            exhibit_checked.add(acc)
                            substantive_read.add(acc)

    return {
        "accessed": accessed,
        "accessed_all": accessed["1a"] | accessed["1b"] | accessed["1c"],
        "substantive_read": substantive_read,
        "exhibit_checked": exhibit_checked,
    }


def _extract_accessed_filings_from_logs(run_dir: Path) -> dict[str, set[str]]:
    """Inspect cumulative logs/stage_1{a,b,c}*.jsonl to see which SEC accession numbers were actually inspected."""
    return _extract_sec_access_details(run_dir)["accessed"]


_NOTE_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "分部与收入拆解 (Segment/Disaggregation)",
        re.compile(r"segment|disaggregat|revenue\s+by|product|geographic|operating\s+income|franchis", re.IGNORECASE),
    ),
    (
        "债务明细与利率 (Debt/Rates)",
        re.compile(r"debt|senior\s+note|borrowing|credit\s+facilit|interest\s+rate|maturit|weighted.average\s+interest", re.IGNORECASE),
    ),
    (
        "融资/经营租赁 (Leases/ROU)",
        re.compile(r"lease|right-of-use|\brou\b|rent\s+expense", re.IGNORECASE),
    ),
    (
        "税务与一次性税项 (Income Taxes)",
        re.compile(r"income\s+tax|effective\s+tax|deferred\s+tax|tax\s+rate|uncertain\s+tax|pillar\s+two", re.IGNORECASE),
    ),
    (
        "股本回购与股权激励 (Buybacks/SBC)",
        re.compile(r"repurchase|buyback|treasury\s+stock|stock-based|share-based|equity\s+award|\brsu\b|dilut", re.IGNORECASE),
    ),
    (
        "诉讼/承诺与表外事项 (Contingencies/Commitments)",
        re.compile(r"contingenc|litigation|legal\s+proceeding|commitment|off-balance|guarant|restructur|impairment|antitrust", re.IGNORECASE),
    ),
)

_XBRL_CORE_AUDIT_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("revenue", "营收", ("营收", "营业收入", "总收入", "收入", "Revenue")),
    ("operating_income", "营业利润(EBIT)", ("营业利润", "经营利润", "EBIT", "Operating Income")),
    ("net_income", "净利润", ("净利润", "归母净利润", "归属普通股净利润", "Net Income")),
    ("operating_cash_flow", "经营现金流(CFO)", ("经营现金流", "经营活动现金流", "CFO", "OCF")),
    ("capex", "资本开支(CapEx)", ("资本开支", "资本支出", "CapEx", "Capex")),
    ("share_repurchases", "股票回购", ("回购金额", "回购额", "股票回购", "股份回购", "回购", "Buyback")),
    ("dividends_paid", "现金分红", ("现金分红", "股息支付", "分红总额", "支付分红", "分红金额", "Dividends")),
    ("diluted_shares", "稀释股数", ("稀释股数", "稀释加权股数", "加权稀释股数", "Diluted Shares")),
    ("stock_based_compensation", "股权激励(SBC)", ("股权激励", "股份支付", "SBC")),
    ("interest_expense", "利息支出", ("利息支出", "利息费用", "Interest Expense")),
    ("cash_and_equivalents", "现金及等价物", ("现金及等价物", "现金及短投", "现金", "Cash")),
    ("long_term_debt", "有息负债/长债", ("有息负债", "有息债务", "长期债务", "长期借款", "总债务", "债务(去重)", "债务（去重）", "去重债务", "长债", "债务", "Debt")),
)


def _audit_note_topic_coverage(run_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Inspect cumulative logs/stage_1{a,b,c}*.jsonl search queries to check 10-K/10-Q footnote topic coverage."""
    queries: list[str] = []
    for sid in ("1a", "1b", "1c"):
        for p in _iter_stage_log_files(run_dir, sid):
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                tool = rec.get("tool", "")
                args = rec.get("args", {}) or {}
                if tool in ("sec_search_filing", "sec_fulltext_search"):
                    q = str(args.get("query", "")).strip()
                    if q:
                        queries.append(q)
                elif tool == "sec_read_filing_excerpt":
                    for k in ("section", "heading", "query", "document"):
                        v = str(args.get(k, "")).strip()
                        if v:
                            queries.append(v)

    blob = "\n".join(queries)
    rows: list[dict[str, Any]] = []
    missing_topics: list[str] = []
    for label, pat in _NOTE_TOPICS:
        hits = [q for q in queries if pat.search(q)]
        covered = bool(pat.search(blob))
        rows.append(
            {
                "topic": label,
                "covered": covered,
                "sample_queries": hits[:3],
            }
        )
        if not covered:
            missing_topics.append(label)
    return rows, missing_topics


def _extract_xbrl_annual_years(facts_root: dict[str, Any], max_years: int = 11) -> dict[str, list[int]]:
    """Return sorted list of recent annual fiscal years available in XBRL for each core metric."""
    out: dict[str, list[int]] = {}
    for metric_key, _zh, _aliases in _XBRL_CORE_AUDIT_SPECS:
        spec = METRIC_TAGS.get(metric_key)
        if not spec:
            continue
        taxonomy, tags, kind = spec
        tax_obj = facts_root.get(taxonomy) or {}
        years_found: set[int] = set()
        for tag in tags:
            t_obj = tax_obj.get(tag)
            if not t_obj:
                continue
            units = t_obj.get("units") or {}
            items: list[dict[str, Any]] = []
            for u_name in ("USD", "shares", "USD/shares"):
                if u_name in units:
                    items = units[u_name]
                    break
            if not items and units:
                items = next(iter(units.values()))
            for it in items:
                form = str(it.get("form", "")).upper()
                if form not in ("10-K", "10-K/A", "20-F"):
                    continue
                val = it.get("val")
                if val is None:
                    continue
                end_s = str(it.get("end", ""))
                if len(end_s) < 4 or not end_s[:4].isdigit():
                    continue
                if kind == "duration":
                    start_s = str(it.get("start", ""))
                    if len(start_s) >= 10 and len(end_s) >= 10:
                        try:
                            d0 = datetime.strptime(start_s[:10], "%Y-%m-%d")
                            d1 = datetime.strptime(end_s[:10], "%Y-%m-%d")
                            if (d1 - d0).days < 300:
                                continue
                        except ValueError:
                            continue
                years_found.add(int(end_s[:4]))
        if years_found:
            out[metric_key] = sorted(years_found)[-max_years:]
    return out


def _count_metric_values_in_data_md(data_md: str, aliases: tuple[str, ...]) -> tuple[int, int]:
    """Count (numeric_cells, missing_or_na_cells) for a metric across all GFM tables in 01_data.md."""
    lines = data_md.splitlines()
    best_num = 0
    best_na = 0
    i = 0
    num_re = re.compile(r"\d[\d,]*(?:\.\d+)?")
    na_re = re.compile(r"^(?:N/A|NA|缺失|未披露|-|—|--|无)$", re.IGNORECASE)

    def _split(ln: str) -> list[str]:
        s = ln.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in s.split("|")]

    def _matches(cell: str) -> bool:
        cl = cell.lower()
        return any(a.lower() in cl for a in aliases)

    while i < len(lines):
        if (
            "|" in lines[i]
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", lines[i + 1])
        ):
            headers = _split(lines[i])
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split(lines[i]))
                i += 1
            # 1. Column-oriented check (metric is a column header, years are rows)
            for col_idx, h in enumerate(headers):
                if _matches(h):
                    n_num = 0
                    n_na = 0
                    for r in rows:
                        if col_idx >= len(r):
                            continue
                        cell = r[col_idx]
                        if na_re.match(cell):
                            n_na += 1
                        elif num_re.search(cell):
                            n_num += 1
                    if n_num > best_num or (n_num == best_num and n_na > best_na):
                        best_num, best_na = n_num, n_na
            # 2. Row-oriented check (metric is in col 0, years are columns)
            for r in rows:
                if r and _matches(r[0]):
                    n_num = 0
                    n_na = 0
                    for cell in r[1:]:
                        if na_re.match(cell):
                            n_na += 1
                        elif num_re.search(cell):
                            n_num += 1
                    if n_num > best_num or (n_num == best_num and n_na > best_na):
                        best_num, best_na = n_num, n_na
            continue
        i += 1
    return best_num, best_na


def _audit_xbrl_coverage_vs_data_md(
    cik: str,
    ticker: str,
    data_md: str,
    cache_dir: Path,
    library_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compare annual XBRL availability in facts_{cik}.json against numeric coverage in 01_data.md."""
    facts_file = _find_sec_cache_path(
        f"facts_{cik}.json",
        ticker=ticker,
        library_dir=library_dir,
        cache_dir=cache_dir,
    )
    if facts_file is None or not data_md.strip():
        return [], []
    try:
        facts_root = json.loads(facts_file.read_text(encoding="utf-8")).get("facts", {})
    except Exception:
        return [], []

    xbrl_years = _extract_xbrl_annual_years(facts_root, max_years=11)
    if not xbrl_years:
        return [], []

    rows: list[dict[str, Any]] = []
    flags: list[str] = []
    for metric_key, zh_label, aliases in _XBRL_CORE_AUDIT_SPECS:
        yrs = xbrl_years.get(metric_key) or []
        if not yrs:
            continue
        x_cnt = len(yrs)
        md_num, md_na = _count_metric_values_in_data_md(data_md, aliases)
        status = "✅ 覆盖充分"
        if x_cnt >= 5 and md_num == 0:
            status = "❌ 表格缺失"
            flags.append(
                f"XBRL 对账告警：{zh_label}（{metric_key}）在本地 SEC XBRL 中有 {x_cnt} 个完整财年（{yrs[0]}–{yrs[-1]}），"
                f"但 01_data.md 表格中未检出该指标数值，请核查是否漏提取或漏合并。"
            )
        elif x_cnt >= 8 and md_num < min(x_cnt - 3, 5):
            status = f"⚠️ 年份偏少 ({md_num}/{x_cnt})"
            flags.append(
                f"XBRL 对账告警：{zh_label}（{metric_key}）在本地 SEC XBRL 中有 {x_cnt} 年数据（{yrs[0]}–{yrs[-1]}），"
                f"但 01_data.md 表格仅覆盖约 {md_num} 期（另有 {md_na} 格标为 N/A/缺失），请核查是否漏抄早年数据。"
            )
        rows.append(
            {
                "metric": zh_label,
                "xbrl_years": f"{yrs[0]}–{yrs[-1]} ({x_cnt}年)",
                "md_numeric": md_num,
                "md_na": md_na,
                "status": status,
            }
        )
    return rows, flags


_SUBSTANTIVE_EX99_RE = re.compile(
    r"(?:recast|segment|targets?|guidance|metrics|investor\s+release|financial\s+results|presentation|acquisition|merger|credit\s+agreement)",
    re.IGNORECASE,
)
_DEBT_ISSUANCE_RE = re.compile(
    r"(?:underwriting\s+agreement|medium-term\s+notes|senior\s+notes|aggregate\s+principal\s+amount|issuance\s+of[^\n]{0,60}notes)",
    re.IGNORECASE,
)


def _inspect_cached_8k_cover(
    cik: str,
    acc: str,
    *,
    ticker: str = "",
    library_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, bool]:
    """Inspect locally cached 8-K cover text (if already downloaded) for EX-99.1 & bond issuance signals."""
    acc_nd = acc.replace("-", "")
    sec_dirs: list[Path] = []
    sym_clean = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper())
    if library_dir is not None and sym_clean:
        sec_dirs.append(library_dir / sym_clean / "sec")
    if cache_dir is not None:
        sec_dirs.append(cache_dir / "edgar")

    cover_text = ""
    has_local_exhibit = False
    for d in sec_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob(f"text_{cik}_{acc_nd}_*.txt")):
            nl = p.name.lower()
            if "99" in nl or "exhibit" in nl or "ex-" in nl:
                has_local_exhibit = True
            elif not cover_text:
                try:
                    cover_text = p.read_text(encoding="utf-8", errors="replace")[:40000]
                except Exception:
                    pass
        if (d / f"filing_index_{cik}_{acc_nd}.json").exists():
            # Index fetched previously; still check whether any EX-99 text was downloaded or logged
            pass
        if cover_text or has_local_exhibit:
            break

    mentions_ex99 = bool(cover_text and re.search(r"Exhibit\s*99\.1|\b99\.1\b", cover_text, re.IGNORECASE))
    mentions_substantive_ex99 = bool(mentions_ex99 and _SUBSTANTIVE_EX99_RE.search(cover_text))
    mentions_debt_issuance = bool(cover_text and _DEBT_ISSUANCE_RE.search(cover_text))
    return {
        "has_local_cover": bool(cover_text),
        "has_local_exhibit": has_local_exhibit,
        "mentions_substantive_ex99": mentions_substantive_ex99,
        "mentions_debt_issuance": mentions_debt_issuance,
    }


def _summarize_key_sec_filings(
    cik: str,
    cache_dir: Path,
    access_details: dict[str, Any],
    *,
    ticker: str = "",
    library_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """List key recent filings from cached submissions_<CIK>.json and flag Stage 1 read/exhibit status."""
    sub_file = _find_sec_cache_path(
        f"submissions_{cik}.json",
        ticker=ticker,
        library_dir=library_dir,
        cache_dir=cache_dir,
    )
    if sub_file is None:
        return []
    try:
        subs = json.loads(sub_file.read_text(encoding="utf-8"))
    except Exception:
        return []

    recent = subs.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    accessions = recent.get("accessionNumber", [])
    items_list = recent.get("items", [])

    # Determine latest balance sheet report_date across 10-K / 10-Q
    latest_report_date = ""
    for idx, form in enumerate(forms):
        fu = str(form).upper()
        if fu in ("10-K", "10-Q", "20-F"):
            rd = str(report_dates[idx]) if idx < len(report_dates) else ""
            if rd and rd > latest_report_date:
                latest_report_date = rd
            if latest_report_date:
                break

    cutoff_8k = (datetime.now(timezone.utc) - timedelta(days=200)).strftime("%Y-%m-%d")
    accessed_all: set[str] = access_details["accessed_all"]
    substantive_read: set[str] = access_details["substantive_read"]
    exhibit_checked: set[str] = access_details["exhibit_checked"]

    key_filings: list[dict[str, Any]] = []
    counts = {"10-K": 0, "10-Q": 0, "8-K": 0}
    for idx, form in enumerate(forms):
        fu = str(form).upper()
        fdate = str(dates[idx]) if idx < len(dates) else ""
        rdate = str(report_dates[idx]) if idx < len(report_dates) else ""
        acc = str(accessions[idx]) if idx < len(accessions) else ""
        items = parse_sec_items(items_list[idx] if idx < len(items_list) else [])

        include = False
        if fu == "10-K" and counts["10-K"] < 2:
            include = True
            counts["10-K"] += 1
        elif fu == "10-Q" and counts["10-Q"] < 2:
            include = True
            counts["10-Q"] += 1
        elif fu == "8-K" and counts["8-K"] < 8 and fdate >= cutoff_8k:
            # Cover material agreements (1.01), M&A (2.01), earnings (2.02), debt obligations (2.03),
            # Reg FD presentations/targets (7.01), and Other Events like segment recast/bond issuance (8.01)
            if any(it in ("1.01", "2.01", "2.02", "2.03", "7.01", "8.01") for it in items):
                include = True
                counts["8-K"] += 1

        if include:
            cover_info = (
                _inspect_cached_8k_cover(cik, acc, ticker=ticker, library_dir=library_dir, cache_dir=cache_dir)
                if fu == "8-K"
                else {
                    "has_local_cover": False,
                    "has_local_exhibit": False,
                    "mentions_substantive_ex99": False,
                    "mentions_debt_issuance": False,
                }
            )
            key_filings.append(
                {
                    "form": fu,
                    "filing_date": fdate,
                    "report_date": rdate,
                    "accession_number": acc,
                    "items": items,
                    "post_bs": bool(latest_report_date and fdate >= latest_report_date),
                    "has_901": "9.01" in items,
                    "opened_by_stage1": acc in accessed_all,
                    "substantive_read": acc in substantive_read,
                    "exhibit_checked": (acc in exhibit_checked) or cover_info["has_local_exhibit"],
                    "cover_mentions_substantive_ex99": cover_info["mentions_substantive_ex99"],
                    "cover_mentions_debt_issuance": cover_info["mentions_debt_issuance"],
                }
            )
    return key_filings


def _evaluate_8k_flags(key_filings: list[dict[str, Any]], data_md: str) -> tuple[list[str], list[str]]:
    """Return (hard_flags, advisory_flags) for unopened/unread recent 8-Ks and unchecked EX-99.1 exhibits."""
    hard: list[str] = []
    advisory: list[str] = []
    for kf in key_filings:
        if kf["form"] != "8-K":
            continue
        items = kf["items"]
        items_str = ",".join(items)
        acc = kf["accession_number"]
        fdate = kf["filing_date"]
        is_post_bs = bool(kf["post_bs"])
        is_material = any(it in ("1.01", "2.01", "2.02", "2.03", "8.01") for it in items)

        # Hard flag A: Post-BS material 8-K never opened or only probed with "dividend"
        if is_post_bs and is_material and not kf["substantive_read"]:
            if not kf["opened_by_stage1"]:
                hard.append(
                    f"近期重大 8-K 未打开：Item {items_str}（{fdate}，accession: {acc}）提交于最新资产负债表日之后，"
                    "可能包含重大协议/并购、新发公司债、分部重编或业绩公告，请先读取正文及附件。"
                )
            else:
                hard.append(
                    f"近期 8-K 仅做过分红关键词检索、未读正文：Item {items_str}（{fdate}，accession: {acc}）；"
                    "请完整读取其 Item 正文（警惕资产负债表日后大额发债、重大协议或分部重编）。"
                )
        # Hard flag B: 8-K cover references substantive Exhibit 99.1 (recast/segment/targets/guidance) but EX-99.1 unchecked
        if kf["cover_mentions_substantive_ex99"] and not kf["exhibit_checked"]:
            hard.append(
                f"近期 8-K 附件 EX-99.1 未核查：Item {items_str}（{fdate}，accession: {acc}）封面明确引用了包含"
                "重编分部/长期目标/业绩或重要指标的 Exhibit 99.1，但阶段 1 未调用 sec_list_filing_documents 或读取 EX-99.1。"
            )
        elif is_post_bs and "2.02" in items and kf["opened_by_stage1"] and not kf["exhibit_checked"]:
            hard.append(
                f"最新业绩 8-K 附件 EX-99.1 未核查：Item {items_str}（{fdate}，accession: {acc}），"
                "请调用 sec_list_filing_documents 并读取 EX-99.1 业绩公告全文。"
            )

        # Advisory: pre-BS unopened Item 7.01/1.01/2.01 8-K
        if not is_post_bs and not kf["opened_by_stage1"] and any(it in ("1.01", "2.01", "7.01") for it in items):
            advisory.append(
                f"近期 8-K（Item {items_str}，{fdate}，accession: {acc}）未被阶段 1 打开；"
                "可能含战略与长期利润率目标、分部重编演示稿或重大协议，建议核查其正文及 EX-99.1。"
            )

        # Advisory: locally cached post-BS bond/notes issuance 8-K not reflected in 01_data.md
        if is_post_bs and kf["cover_mentions_debt_issuance"] and data_md:
            debt_reflected = (
                acc in data_md
                or bool(re.search(r"新发[^\n]{0,20}(?:债|票据)|中期票据|高级票据|发行[^\n]{0,20}(?:债|票据)|Notes\s+due", data_md, re.IGNORECASE))
            )
            if not debt_reflected:
                advisory.append(
                    f"资产负债表日后新发债提醒：8-K（{fdate}，accession: {acc}）正文涉及新发公司债/中期票据，"
                    "但 01_data.md 尚未记录该期后发债金额及最新边际票面利率，请核查并补充至特别注意事项/桥接说明。"
                )
    return hard, advisory


def _has_multi_period_segment_table(data_md: str) -> bool:
    """Check whether 01_data.md contains a multi-period segment table (handles compact headers like 收入/占比/营业利润/率)."""
    table_txt = "\n".join(ln for ln in data_md.splitlines() if ln.lstrip().startswith("|"))
    if "分部" not in table_txt:
        return False
    if "营业利润率" in table_txt or "收入占比" in table_txt:
        return True
    return ("占比" in table_txt) and ("营业利润" in table_txt or "EBITDA" in table_txt)


def _check_market_dividend_date_blind(run_dir: Path) -> str | None:
    """Inspect 01_market.md strictly for missing post-BS dividend pay date (NEVER returns prices/multiples)."""
    mp = run_dir / "01_market.md"
    if not mp.exists():
        return None
    text = mp.read_text(encoding="utf-8", errors="replace")
    # Check if a post-BS dividend exists (ex-dividend date noted) while payment date is missing
    has_ex_div = ("除息" in text) or ("ex-dividend" in text.lower())
    pay_date_missing = bool(
        re.search(r"实际支付日[^\n]{0,40}缺失|支付日[^\n]{0,30}(?:缺失|未披露|未找到)", text)
    )
    if has_ex_div and pay_date_missing:
        return (
            "1B 市场文件(01_market.md)检测到资产负债表日后存在除息分红，但「实际支付日」标为缺失；"
            "请核查上方 8-K 清单（特别是最新 Item 2.02 业绩公告 EX-99.1 与近 4 个月 Item 8.01 分红宣告 8-K），"
            "若确认法定文件有披露实际支付日，则应打回 1B 补全。"
        )
    return None


def evaluate_stage1_hard_flags(
    run_dir: Path,
    ticker: str,
    cache_dir: Path,
    *,
    library_dir: Path | None = None,
) -> list[str]:
    """Return objective deterministic hard flags that justify unlocking a 2nd rework round."""
    hard_flags: list[str] = []
    cik = _lookup_cached_cik(ticker, cache_dir, library_dir=library_dir)
    data_path = run_dir / "01_data.md"
    data_md = data_path.read_text(encoding="utf-8", errors="replace") if data_path.exists() else ""

    if cik:
        access_details = _extract_sec_access_details(run_dir)
        key_filings = _summarize_key_sec_filings(
            cik,
            cache_dir,
            access_details,
            ticker=ticker,
            library_dir=library_dir,
        )
        hard_8k, _adv_8k = _evaluate_8k_flags(key_filings, data_md)
        hard_flags.extend(hard_8k)

        if data_md:
            _xbrl_rows, xbrl_flags = _audit_xbrl_coverage_vs_data_md(
                cik=cik,
                ticker=ticker,
                data_md=data_md,
                cache_dir=cache_dir,
                library_dir=library_dir,
            )
            hard_flags.extend(xbrl_flags)

    div_flag = _check_market_dividend_date_blind(run_dir)
    if div_flag:
        hard_flags.append(div_flag)

    if data_md and "多元业务" in data_md and not _has_multi_period_segment_table(data_md):
        hard_flags.append("01_data.md 标有「多元业务」标签，但缺少多期分部业绩表（含收入占比/营业利润率）。")

    return hard_flags


def build_stage1_coverage_dossier(
    run_dir: Path,
    ticker: str,
    cache_dir: Path,
    rework_round: int = 0,
    *,
    library_dir: Path | None = None,
) -> str:
    """Build a concise, strictly market-blind coverage dossier banner for Stage 1D."""
    access_details = _extract_sec_access_details(run_dir)
    accessed = access_details["accessed"]
    cik = _lookup_cached_cik(ticker, cache_dir, library_dir=library_dir)
    data_md_full = (
        (run_dir / "01_data.md").read_text(encoding="utf-8", errors="replace")
        if (run_dir / "01_data.md").exists()
        else ""
    )

    hard_flags: list[str] = []
    advisory_flags: list[str] = []
    body_sections: list[str] = []

    if cik:
        key_filings = _summarize_key_sec_filings(
            cik,
            cache_dir,
            access_details,
            ticker=ticker,
            library_dir=library_dir,
        )
        if key_filings:
            body_sections.append("\n### 关键 SEC 法定文件覆盖对照（来自本地 submissions 缓存）")
            body_sections.append("|表单|申报日|报告期|Accession|Items|阶段1覆盖状态|")
            body_sections.append("|---|---|---|---|---|---|")
            for kf in key_filings:
                if kf["form"] == "8-K":
                    if not kf["opened_by_stage1"]:
                        status_txt = "❌ 未打开"
                    elif not kf["substantive_read"]:
                        status_txt = "⚠️ 仅搜分红（未读正文）"
                    elif (kf["cover_mentions_substantive_ex99"] or ("2.02" in kf["items"])) and not kf["exhibit_checked"]:
                        status_txt = "⚠️ 仅查封面（未核 EX-99.1）"
                    elif kf["exhibit_checked"]:
                        status_txt = "✅ 已读（含附件核查）"
                    else:
                        status_txt = "✅ 已读正文"
                else:
                    status_txt = "✅ 已打开" if kf["opened_by_stage1"] else "❌ 未打开"
                items_str = ",".join(kf["items"]) or "-"
                body_sections.append(
                    f"|{kf['form']}|{kf['filing_date']}|{kf['report_date']}|{kf['accession_number']}|{items_str}|{status_txt}|"
                )

            ten_ks = [k for k in key_filings if k["form"] == "10-K"]
            if len(ten_ks) >= 2 and not ten_ks[1]["opened_by_stage1"]:
                if any(kw in data_md_full for kw in ("未在本K三年表披露", "未披露", "缺失")):
                    advisory_flags.append(
                        f"上一年 10-K（{ten_ks[1]['filing_date']}，accession: {ten_ks[1]['accession_number']}）未被阶段 1 打开；"
                        "若 01_data.md 的关键经营指标或历史附注缺少前 1–2 年数据，请抽查该 10-K 确认是否可补全。"
                    )

            hard_8k, adv_8k = _evaluate_8k_flags(key_filings, data_md_full)
            hard_flags.extend(hard_8k)
            advisory_flags.extend(adv_8k)

        # Also list cached local text files for this CIK (prefer library/{TICKER}/sec/, fallback .cache/edgar/)
        sym_clean = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper())
        sec_dirs = []
        if library_dir is not None and sym_clean:
            sec_dirs.append((library_dir / sym_clean / "sec", f"library/{sym_clean}/sec/"))
        sec_dirs.append((cache_dir / "edgar", ".cache/edgar/"))
        cached_txts: list[str] = []
        src_label = ""
        for d, lbl in sec_dirs:
            if d.exists():
                found = sorted(p.name for p in d.glob(f"text_{cik}_*.txt"))
                if found:
                    cached_txts = found
                    src_label = lbl
                    break
        if cached_txts:
            body_sections.append(f"\n本地已缓存纯文本财报文件（{src_label}）：共 {len(cached_txts)} 份（" + ", ".join(cached_txts[:8]) + ("..." if len(cached_txts) > 8 else "") + "）")

        # Upgrade 1: Deterministic XBRL vs 01_data.md coverage audit (hard flags)
        xbrl_rows, xbrl_flags = _audit_xbrl_coverage_vs_data_md(
            cik=cik,
            ticker=ticker,
            data_md=data_md_full,
            cache_dir=cache_dir,
            library_dir=library_dir,
        )
        if xbrl_rows:
            body_sections.append("\n### XBRL 主表逐年覆盖对账（Python 确定性核查，零额外 Token）")
            body_sections.append("|核心指标|SEC XBRL 可用年份|01_data 表格数值数|标 N/A 或缺失数|状态|")
            body_sections.append("|---|---|---:|---:|---|")
            for xr in xbrl_rows:
                body_sections.append(
                    f"|{xr['metric']}|{xr['xbrl_years']}|{xr['md_numeric']}|{xr['md_na']}|{xr['status']}|"
                )
            hard_flags.extend(xbrl_flags)

    # Upgrade 2: 10-K/10-Q footnote topic-level search coverage audit (advisory)
    topic_rows, missing_topics = _audit_note_topic_coverage(run_dir)
    if any(r["covered"] for r in topic_rows) or _iter_stage_log_files(run_dir, "1a"):
        body_sections.append("\n### 10-K/10-Q 六大必查附注主题检索覆盖（来自阶段 1 累计工具日志）")
        body_sections.append("|附注主题|是否检索过|阶段 1 检索词示例|")
        body_sections.append("|---|---|---|")
        for tr in topic_rows:
            st_lbl = "✅ 已检索" if tr["covered"] else "⚠️ 未检索"
            sample = ", ".join(tr["sample_queries"]) if tr["sample_queries"] else "—"
            body_sections.append(f"|{tr['topic']}|{st_lbl}|{sample}|")
        if len(missing_topics) >= 2:
            advisory_flags.append(
                "附注主题覆盖提醒：阶段 1 工具日志中未检出以下附注主题的定向检索："
                + "、".join(missing_topics)
                + "；请结合 01_data.md 检查这些附注是否存在遗漏的债务利率、租赁、税务或重大表外承诺。"
            )

    # Price-blind dividend payment date check from 01_market.md (hard flag)
    div_flag = _check_market_dividend_date_blind(run_dir)
    if div_flag:
        hard_flags.append(div_flag)

    # Structural table checks on 01_data.md
    if data_md_full:
        if "多元业务" in data_md_full and not _has_multi_period_segment_table(data_md_full):
            hard_flags.append("01_data.md 标有「多元业务」标签，但缺少多期分部业绩表（含收入占比/营业利润率）。")
        if "拆股" in data_md_full and "N/A" in data_md_full and "历史估值" in data_md_full:
            advisory_flags.append("01_data.md 存在拆股口径不一致导致早年每股序列被标 N/A，请核查是否已在缺失项中清晰说明影响。")

    # Smart Conditional 2-Round Rule banner
    if rework_round == 0:
        round_note = "（初检：如发现可由法定文件补全的实质遗漏，可输出 VERDICT: REWORK，触发第 1 轮定向返工）"
    elif rework_round == 1:
        if hard_flags:
            round_note = (
                f"（第 1 轮返工后复检：检测到 {len(hard_flags)} 项确定性硬告警仍未消除，已解锁最终第 2 轮返工权限；"
                "仅允许针对硬告警输出 VERDICT: REWORK，严禁因措辞或次要细节打回）"
            )
        else:
            round_note = (
                "（第 1 轮返工后复检：确定性硬检查已全部通过！按条件式规则严禁再次打回，必须输出 VERDICT: PASS 和 REWORK_TARGETS: NONE）"
            )
    else:
        round_note = "（最终终检：已达最大 2 轮返工上限，严禁再次打回，必须输出 VERDICT: PASS 和 REWORK_TARGETS: NONE）"

    lines: list[str] = [
        "===== [SYSTEM_STAGE1_COVERAGE_DOSSIER] =====",
        f"当前质检轮次：第 {rework_round + 1} 轮{round_note}",
        f"阶段 1 已打开检索的 SEC 申报数：1A={len(accessed['1a'])} 份, 1B={len(accessed['1b'])} 份, 1C={len(accessed['1c'])} 份",
        *body_sections,
    ]

    if hard_flags:
        lines.append("\n### Python 确定性硬告警（未解决时允许解锁第 2 轮返工）")
        for idx, flag in enumerate(hard_flags, 1):
            lines.append(f"{idx}. [硬告警] {flag}")
    if advisory_flags:
        lines.append("\n### Python 确定性预检提醒（请逐项查验后决定是否打回）")
        for idx, flag in enumerate(advisory_flags, 1):
            lines.append(f"{idx}. {flag}")
    if not hard_flags and not advisory_flags:
        lines.append("\n### Python 确定性预检：未发现明显漏查硬缺口（仍请核查分部/指标/附注语义完备度）。")

    lines.append("===== END OF SYSTEM_STAGE1_COVERAGE_DOSSIER =====")
    return "\n".join(lines)
