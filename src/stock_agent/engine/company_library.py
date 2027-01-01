"""Persistent per-company local data library (library/{TICKER}/) with completeness gate.

Decouples downloaded company source data & verified Stage 1 snapshots from individual
analysis runs (runs/{run_id}/):
- Deleting an analysis run NEVER deletes library/{TICKER}/ or SEC filing caches.
- Deleting a company from the library removes library/{TICKER}/ and its CIK-specific
  SEC cache files without touching runs/.
- Enforces a 4-way deterministic Completeness Gate (latest SEC filing freshness, raw SEC
  coverage, configurable third-party TTL [default 7 days], and Stage 1D audit pass) before
  allowing Mode A fast reuse.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stock_agent.data.sec_edgar import parse_sec_items
from stock_agent.engine.stage1_audit import parse_stage1d_verdict
from stock_agent.engine.stages import parse_artifact_status


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_ticker(ticker: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper())
    return clean or "UNKNOWN"


def _parse_iso_ts(iso_str: str | None) -> float | None:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return None


def _tickers_file_candidates(library_dir: Path, cache_dir: Path) -> list[Path]:
    return [
        library_dir / "_global" / "company_tickers.json",
        cache_dir / "edgar" / "company_tickers.json",
    ]


def _lookup_cik_from_cache(ticker: str, cache_dir: Path, library_dir: Path | None = None) -> tuple[str | None, str]:
    """Resolve 10-digit zero-padded CIK and company title from local SEC tickers cache."""
    cands = _tickers_file_candidates(library_dir, cache_dir) if library_dir else [cache_dir / "edgar" / "company_tickers.json"]
    tf = next((p for p in cands if p.exists()), None)
    if tf is None:
        return None, ""
    try:
        data = json.loads(tf.read_text(encoding="utf-8"))
        sym = sanitize_ticker(ticker)
        sym_dash = sym.replace(".", "-")
        for entry in data.values():
            t = str(entry.get("ticker", "")).upper()
            if t == sym or t == sym_dash:
                cik_int = int(entry["cik_str"])
                return f"{cik_int:010d}", str(entry.get("title", ""))
    except Exception:
        pass
    return None, ""


_PAY_DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2}|[A-Za-z]+\s+\d{1,2},\s+20\d{4})")


def _extract_verified_div_pay_date(ref_mkt: str, ex_date: str) -> str | None:
    """Extract an already SEC-verified payment date for ex_date from reference 01_market.md.

    Supports both:
    1. Markdown table layout where '实际支付日'/'支付日' is a column header and the
       payment date sits in the matching data row.
    2. Inline text layout where '支付日: YYYY-MM-DD' appears near ex_date.
    """
    if not ref_mkt or not ex_date:
        return None
    ex_short = ex_date[5:] if len(ex_date) == 10 else ""
    lines = ref_mkt.splitlines()

    # 1. Markdown table parser: find table with a payment-date column
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if (
            "|" in ln
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", lines[i + 1])
        ):
            headers = [c.strip() for c in ln.strip("|").split("|")]
            pay_col = next(
                (idx for idx, h in enumerate(headers) if re.search(r"实际支付日|支付日|pay(?:ment|able)?\s*date", h, re.IGNORECASE)),
                None,
            )
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row_text = lines[i]
                cells = [c.strip() for c in row_text.strip("|").split("|")]
                row_matches_ex = (ex_date in row_text) or (bool(ex_short) and ex_short in row_text and ex_date[:4] in row_text)
                if pay_col is not None and row_matches_ex and pay_col < len(cells):
                    m = _PAY_DATE_RE.search(cells[pay_col])
                    if m and "待核查" not in cells[pay_col]:
                        return m.group(1)
                i += 1
            continue
        i += 1

    # 2. Inline fallback when ex_date is mentioned in ref_mkt
    if ex_date in ref_mkt:
        m = re.search(
            r"(?:实际支付日|支付日|payable)[^0-9\n]{0,20}(20\d{2}-\d{2}-\d{2}|[A-Za-z]+\s+\d{1,2},\s+20\d{4})",
            ref_mkt,
            re.IGNORECASE,
        )
        if m:
            return m.group(1)
    return None


def _latest_sec_filings_from_submissions(sub_data: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Extract the newest 10-K, 10-Q, material 8-K (Item 2.02/1.01), and 8-K Item 8.01 metadata."""
    recent = (sub_data.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    accs = recent.get("accessionNumber") or []
    fdates = recent.get("filingDate") or []
    rdates = recent.get("reportDate") or []
    items_list = recent.get("items") or []
    out: dict[str, dict[str, str]] = {}
    for idx, (form, acc, fdate, rdate) in enumerate(zip(forms, accs, fdates, rdates)):
        f_up = str(form).upper()
        items = parse_sec_items(items_list[idx] if idx < len(items_list) else [])
        if f_up in ("10-K", "20-F") and "10-K" not in out:
            out["10-K"] = {
                "form": f_up,
                "accession": str(acc),
                "filing_date": str(fdate),
                "report_date": str(rdate),
            }
        elif f_up == "10-Q" and "10-Q" not in out:
            out["10-Q"] = {
                "form": f_up,
                "accession": str(acc),
                "filing_date": str(fdate),
                "report_date": str(rdate),
            }
        elif f_up == "8-K":
            # Material 8-Ks (Item 1.01 material agreement, 2.01 M&A, 2.02 earnings, 2.03 direct debt obligation)
            mat_items = [it for it in items if it in ("1.01", "2.01", "2.02", "2.03")]
            if mat_items and "8-K-material" not in out:
                out["8-K-material"] = {
                    "form": "8-K",
                    "accession": str(acc),
                    "filing_date": str(fdate),
                    "report_date": str(rdate),
                    "items": ",".join(mat_items),
                }
            adv_items = [it for it in items if it in ("7.01", "8.01")]
            if adv_items and "8-K-801" not in out:
                out["8-K-801"] = {
                    "form": "8-K",
                    "accession": str(acc),
                    "filing_date": str(fdate),
                    "report_date": str(rdate),
                    "items": ",".join(adv_items),
                }
        if all(k in out for k in ("10-K", "10-Q", "8-K-material", "8-K-801")):
            break
    return out


def _read_local_submissions_latest(
    cik: str | None,
    cache_dir: Path,
    sec_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    if not cik:
        return {}
    cands = []
    if sec_dir is not None:
        cands.append(sec_dir / f"submissions_{cik}.json")
    cands.append(cache_dir / "edgar" / f"submissions_{cik}.json")
    sp = next((p for p in cands if p.exists()), None)
    if sp is None:
        return {}
    try:
        return _latest_sec_filings_from_submissions(json.loads(sp.read_text(encoding="utf-8")))
    except Exception:
        return {}


def _latest_period_label(sec_filings: dict[str, dict[str, str]]) -> str:
    """Return the newest report_date across 10-K and 10-Q."""
    dates = [
        v.get("report_date") or v.get("filing_date") or ""
        for v in sec_filings.values()
        if isinstance(v, dict)
    ]
    dates = [d for d in dates if d]
    return max(dates) if dates else ""


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _extract_latest_bs_date_from_text(md_text: str) -> str | None:
    """Find the most recent YYYY-MM-DD balance sheet date mentioned in 01_data.md / 01a_core.md."""
    # Prefer dates near 桥接表 / 截止 / 资产负债表日
    for pat in (
        r"(?:资产负债表日|估值桥接表|最新一期|财报截止日|预测起点)[^\n]{0,40}?(20\d{2}-\d{2}-\d{2})",
        r"(20\d{2}-(?:03-31|06-30|09-30|12-31|09-2[5-9]|06-2[5-9]|12-2[5-9]|03-2[5-9]))",
    ):
        matches = re.findall(pat, md_text)
        if matches:
            return sorted(set(matches))[-1]
    all_dates = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", md_text)
    return max(all_dates) if all_dates else None


def _extract_ttm_fcf_from_core(md_text: str) -> float | None:
    """Best-effort extract TTM FCF (in USD millions) from 01a_core.md / 01_data.md."""
    for line in md_text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        if re.search(r"^(?:自由现金流|FCF|核心现金流)", cells[0], re.IGNORECASE) and not re.search(r"每股|收益率|%|P/FCF", cells[0]):
            # Prefer last numeric cell (typically TTM column)
            for cell in reversed(cells[1:]):
                m = re.search(r"(-?[0-9,]+(?:\.\d+)?)", cell)
                if m:
                    try:
                        return float(m.group(1).replace(",", ""))
                    except ValueError:
                        pass
    return None


def _extract_historical_multiples_from_history(md_text: str) -> tuple[list[float], list[float]]:
    """Extract annual historical PE and P/FCF values from 01b_history.md for live percentile calculation."""
    pes: list[float] = []
    pfcfs: list[float] = []
    in_mult_section = False
    headers: list[str] = []
    for line in md_text.splitlines():
        if re.match(r"^#{1,3}\s+.*估值倍数|历史.*估值", line):
            in_mult_section = True
            headers = []
            continue
        if in_mult_section and re.match(r"^#{1,3}\s+", line):
            in_mult_section = False
            continue
        if not in_mult_section or "|" not in line:
            continue
        if re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not headers:
            headers = cells
            continue
        if re.search(r"中位数|平均|Median|Mean", cells[0], re.IGNORECASE):
            continue
        for idx, h in enumerate(headers):
            if idx >= len(cells):
                continue
            m = re.search(r"(\d+(?:\.\d+)?)x?", cells[idx])
            if not m:
                continue
            val = float(m.group(1))
            if re.search(r"^PE$|市盈率|\bPE\b", h, re.IGNORECASE) and not re.search(r"远期|FCF", h, re.IGNORECASE):
                if 1.0 < val < 500.0:
                    pes.append(val)
            elif re.search(r"P/FCF", h, re.IGNORECASE):
                if 1.0 < val < 1000.0:
                    pfcfs.append(val)
    return pes, pfcfs


class CompanyLibrary:
    """Manages persistent per-company local data library under library/{TICKER}/."""

    SNAPSHOT_FILES = ("01a_core.md", "01b_history.md", "01_data.md", "01d_audit.md")

    def __init__(self, library_dir: Path, cache_dir: Path) -> None:
        self.library_dir = library_dir
        self.cache_dir = cache_dir
        self.library_dir.mkdir(parents=True, exist_ok=True)
        (self.library_dir / "_global").mkdir(parents=True, exist_ok=True)

    def global_dir(self) -> Path:
        p = self.library_dir / "_global"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def fred_dir(self) -> Path:
        return self.global_dir() / "fred"

    def company_dir(self, ticker: str) -> Path:
        return self.library_dir / sanitize_ticker(ticker)

    def sec_dir(self, ticker: str) -> Path:
        return self.company_dir(ticker) / "sec"

    def market_raw_dir(self, ticker: str) -> Path:
        return self.company_dir(ticker) / "market"

    def web_raw_dir(self, ticker: str) -> Path:
        return self.company_dir(ticker) / "web"

    def snapshot_dir(self, ticker: str) -> Path:
        return self.company_dir(ticker) / "stage1_snapshot"

    def migrate_legacy_cache(self, runs_dir: Path | None = None) -> dict[str, int]:
        """Move legacy .cache/edgar & .cache/fred & library/{T}/raw/* into unified library/ layout."""
        moved_global = 0
        moved_sec = 0
        moved_raw = 0

        # 1. Move company_tickers.json -> library/_global/company_tickers.json
        old_tickers = self.cache_dir / "edgar" / "company_tickers.json"
        new_tickers = self.global_dir() / "company_tickers.json"
        if old_tickers.exists() and not new_tickers.exists():
            shutil.move(str(old_tickers), str(new_tickers))
            moved_global += 1

        # 2. Move .cache/fred/* -> library/_global/fred/
        old_fred = self.cache_dir / "fred"
        if old_fred.exists():
            self.fred_dir().mkdir(parents=True, exist_ok=True)
            for p in old_fred.iterdir():
                if p.is_file():
                    dst = self.fred_dir() / p.name
                    if not dst.exists():
                        shutil.move(str(p), str(dst))
                        moved_global += 1
                    else:
                        p.unlink()
            try:
                old_fred.rmdir()
            except OSError:
                pass

        # 3. Build CIK -> preferred ticker map (prefer existing library/ or runs/ ticker aliases like GOOG)
        cik_to_ticker: dict[str, str] = {}
        for d in self.library_dir.iterdir():
            if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
                continue
            m = self.load_manifest(d.name)
            c = m.get("cik") or (_lookup_cik_from_cache(d.name, self.cache_dir, self.library_dir)[0] or "")
            if c:
                cik_to_ticker[c] = sanitize_ticker(d.name)
        if runs_dir and runs_dir.exists():
            for d in runs_dir.iterdir():
                sp = d / "state.json"
                if d.is_dir() and sp.exists():
                    try:
                        sym = sanitize_ticker(str(json.loads(sp.read_text(encoding="utf-8")).get("ticker", "")))
                        c, _ = _lookup_cik_from_cache(sym, self.cache_dir, self.library_dir)
                        if c and c not in cik_to_ticker:
                            cik_to_ticker[c] = sym
                    except Exception:
                        pass
        if new_tickers.exists():
            try:
                for entry in json.loads(new_tickers.read_text(encoding="utf-8")).values():
                    c = f"{int(entry['cik_str']):010d}"
                    if c not in cik_to_ticker:
                        cik_to_ticker[c] = sanitize_ticker(str(entry.get("ticker", "")))
            except Exception:
                pass

        # 4. Move .cache/edgar/*_{cik}* -> library/{TICKER}/sec/
        old_edgar = self.cache_dir / "edgar"
        if old_edgar.exists():
            for p in list(old_edgar.iterdir()):
                if not p.is_file():
                    continue
                m = re.search(r"_(\d{10})(?:[._]|$)", p.name)
                if not m:
                    continue
                sym = cik_to_ticker.get(m.group(1))
                if not sym:
                    continue
                dst_dir = self.sec_dir(sym)
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / p.name
                if not dst.exists():
                    shutil.move(str(p), str(dst))
                    moved_sec += 1
                else:
                    p.unlink()
            try:
                old_edgar.rmdir()
            except OSError:
                pass

        # 5. Flatten old library/{TICKER}/raw/{market,web} -> library/{TICKER}/{market,web}
        for d in self.library_dir.iterdir():
            if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
                continue
            raw_d = d / "raw"
            if raw_d.exists() and raw_d.is_dir():
                for sub in ("market", "web"):
                    src_sub = raw_d / sub
                    if src_sub.exists() and src_sub.is_dir():
                        dst_sub = d / sub
                        for f in src_sub.iterdir():
                            if f.is_file():
                                dst_sub.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(f), str(dst_sub / f.name))
                                moved_raw += 1
                shutil.rmtree(raw_d, ignore_errors=True)

        return {"moved_global": moved_global, "moved_sec": moved_sec, "moved_raw": moved_raw}

    def manifest_path(self, ticker: str) -> Path:
        return self.company_dir(ticker) / "manifest.json"

    def load_manifest(self, ticker: str) -> dict[str, Any]:
        mp = self.manifest_path(ticker)
        if not mp.exists():
            return {}
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_manifest(self, ticker: str, manifest: dict[str, Any]) -> None:
        cdir = self.company_dir(ticker)
        cdir.mkdir(parents=True, exist_ok=True)
        manifest["ticker"] = sanitize_ticker(ticker)
        manifest["updated_at"] = _now_iso()
        mp = self.manifest_path(ticker)
        tmp = mp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(mp)

    def _cik_cache_files(self, cik: str | None) -> list[Path]:
        if not cik:
            return []
        edgar_dir = self.cache_dir / "edgar"
        if not edgar_dir.exists():
            return []
        files: list[Path] = []
        for pat in (
            f"facts_{cik}.json",
            f"submissions_{cik}.json",
            f"filing_index_{cik}_*.json",
            f"raw_{cik}_*",
            f"text_{cik}_*.txt",
        ):
            files.extend(edgar_dir.glob(pat))
        return files

    def save_stage1_snapshot(
        self,
        run_dir: Path,
        ticker: str,
        company: str = "",
        *,
        source_run_id: str = "",
    ) -> dict[str, Any]:
        """Persist verified Stage 1 artifacts from a completed run into library/{TICKER}/stage1_snapshot/."""
        sym = sanitize_ticker(ticker)
        data_path = run_dir / "01_data.md"
        core_path = run_dir / "01a_core.md"
        hist_path = run_dir / "01b_history.md"
        if not (data_path.exists() and core_path.exists() and hist_path.exists()):
            return {"saved": False, "reason": "Stage 1 artifacts incomplete"}

        data_text = data_path.read_text(encoding="utf-8", errors="replace")
        data_status, data_reason = parse_artifact_status(data_text)
        if data_status == "BLOCKED":
            return {"saved": False, "reason": f"01_data.md is BLOCKED: {data_reason}"}

        audit_path = run_dir / "01d_audit.md"
        audit_verdict = ""
        audit_status = ""
        if audit_path.exists():
            audit_text = audit_path.read_text(encoding="utf-8", errors="replace")
            audit_status, _ = parse_artifact_status(audit_text)
            v = parse_stage1d_verdict(audit_text)
            audit_verdict = v.verdict

        sdir = self.snapshot_dir(sym)
        sdir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for fname in self.SNAPSHOT_FILES:
            src = run_dir / fname
            if src.exists():
                shutil.copy2(src, sdir / fname)
                copied.append(fname)

        # Keep reference copy of 01_market.md (for dividend verification hints only, never reused as current price)
        mkt_src = run_dir / "01_market.md"
        if mkt_src.exists():
            shutil.copy2(mkt_src, sdir / "01_market_ref.md")

        cik, sec_name = _lookup_cik_from_cache(sym, self.cache_dir, self.library_dir)
        sec_filings = _read_local_submissions_latest(cik, self.cache_dir, self.sec_dir(sym))
        bs_date = _extract_latest_bs_date_from_text(data_text) or _latest_period_label(sec_filings)

        manifest = self.load_manifest(sym)
        manifest.update(
            {
                "ticker": sym,
                "company": company or manifest.get("company") or sec_name or sym,
                "cik": cik or manifest.get("cik") or "",
                "latest_period_end": bs_date or manifest.get("latest_period_end") or "",
                "latest_sec_filings": sec_filings or manifest.get("latest_sec_filings") or {},
                "stage1_snapshot": {
                    "saved_at": _now_iso(),
                    "source_run_id": source_run_id or run_dir.name,
                    "files": copied,
                    "data_status": data_status,
                    "data_reason": data_reason,
                    "audit_verdict": audit_verdict,
                    "audit_status": audit_status,
                    "sec_filings_at_snapshot": sec_filings or manifest.get("latest_sec_filings") or {},
                },
            }
        )
        self.save_manifest(sym, manifest)
        return {"saved": True, "ticker": sym, "files": copied, "latest_period_end": manifest["latest_period_end"]}

    def backfill_from_runs(self, runs_dir: Path) -> list[str]:
        """Auto-populate library/{TICKER}/ from existing completed runs if not yet archived."""
        if not runs_dir.exists():
            return []
        added: list[str] = []
        # Iterate newest runs first
        for entry in sorted(runs_dir.iterdir(), reverse=True):
            sp = entry / "state.json"
            if not (entry.is_dir() and sp.exists()):
                continue
            try:
                st = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
            sym = sanitize_ticker(str(st.get("ticker", "")))
            if not sym or sym == "UNKNOWN":
                continue
            manifest = self.load_manifest(sym)
            if (manifest.get("stage1_snapshot") or {}).get("files"):
                continue
            res = self.save_stage1_snapshot(
                entry,
                sym,
                company=str(st.get("company", sym)),
                source_run_id=entry.name,
            )
            if res.get("saved"):
                added.append(sym)
        return added

    async def assess_completeness(
        self,
        ticker: str,
        *,
        ttl_days: int = 7,
        check_online: bool = False,
        sec_client: Any | None = None,
    ) -> dict[str, Any]:
        """Run the 4-way deterministic Completeness Gate for a ticker."""
        sym = sanitize_ticker(ticker)
        manifest = self.load_manifest(sym)
        cik = manifest.get("cik") or ""
        sec_title = ""
        if not cik:
            cik_found, sec_title = _lookup_cik_from_cache(sym, self.cache_dir, self.library_dir)
            cik = cik_found or ""

        company = manifest.get("company") or sec_title or sym
        ttl_sec = max(1, int(ttl_days)) * 86400
        now = time.time()

        # 1. SEC raw coverage check (prefer library/{TICKER}/sec/, fallback to legacy .cache/edgar/)
        c_sec_dir = self.sec_dir(sym)
        legacy_edgar = self.cache_dir / "edgar"

        def _find_facts(c: str) -> Path | None:
            if not c:
                return None
            for d in (c_sec_dir, legacy_edgar):
                p = d / f"facts_{c}.json"
                if p.exists():
                    return p
            return None

        def _find_texts(c: str) -> list[Path]:
            if not c:
                return []
            seen_names: set[str] = set()
            found: list[Path] = []
            for d in (c_sec_dir, legacy_edgar):
                if d.exists():
                    for p in d.glob(f"text_{c}_*.txt"):
                        if p.name not in seen_names:
                            seen_names.add(p.name)
                            found.append(p)
            return found

        facts_file = _find_facts(cik)
        text_files = _find_texts(cik)
        sec_raw_ok = bool(facts_file and facts_file.exists() and len(text_files) >= 1)

        # 2. Latest SEC filing freshness (optional lightweight online ping)
        online_checked = False
        online_check_error = ""
        latest_sec_filings = _read_local_submissions_latest(cik, self.cache_dir, c_sec_dir)
        if check_online and sec_client is not None:
            try:
                info = await sec_client.lookup_company(sym)
                if info and info.cik:
                    cik = info.cik
                    company = company or info.name
                    sub_data = await sec_client.get_submissions(cik, force_refresh=True)
                    latest_sec_filings = _latest_sec_filings_from_submissions(sub_data)
                    online_checked = True
                    facts_file = _find_facts(cik)
                    text_files = _find_texts(cik)
                    sec_raw_ok = bool(facts_file and facts_file.exists() and len(text_files) >= 1)
            except Exception as exc:
                online_check_error = str(exc)

        # 3. Stage 1 snapshot quality check
        sdir = self.snapshot_dir(sym)
        snap_meta = manifest.get("stage1_snapshot") or {}
        req_files = ("01a_core.md", "01b_history.md", "01_data.md")
        snap_files_present = [f for f in self.SNAPSHOT_FILES if (sdir / f).exists()]
        has_req_snapshot = all((sdir / f).exists() for f in req_files)

        data_status = ""
        data_reason = ""
        if (sdir / "01_data.md").exists():
            data_status, data_reason = parse_artifact_status(
                (sdir / "01_data.md").read_text(encoding="utf-8", errors="replace")
            )

        audit_verdict = ""
        if (sdir / "01d_audit.md").exists():
            audit_text = (sdir / "01d_audit.md").read_text(encoding="utf-8", errors="replace")
            audit_verdict = parse_stage1d_verdict(audit_text).verdict

        snapshot_quality_ok = (
            has_req_snapshot
            and data_status in ("OK", "PARTIAL")
            and audit_verdict not in ("REWORK", "BLOCKED")
        )

        # Compare snapshot SEC filings against latest known SEC filings (10-K, 10-Q, and material 8-K Item 2.02/1.01)
        snap_sec = snap_meta.get("sec_filings_at_snapshot") or {}
        sec_has_newer_filing = False
        newer_filing_desc = ""
        notice_items: list[str] = []
        if latest_sec_filings and snap_sec:
            for form_k in ("10-K", "10-Q", "8-K-material"):
                lat = latest_sec_filings.get(form_k)
                old = snap_sec.get(form_k)
                if not lat:
                    continue
                # For snapshots created before 8-K-material was tracked, compare against the newest known filing date in snap_sec
                ref_date = (
                    (old.get("filing_date", "") if old else "")
                    or max((v.get("filing_date", "") for v in snap_sec.values() if isinstance(v, dict)), default="")
                )
                is_newer_acc = (not old) or (lat.get("accession") != old.get("accession"))
                is_newer_date = lat.get("filing_date", "") > ref_date
                if is_newer_acc and is_newer_date:
                    sec_has_newer_filing = True
                    if form_k == "8-K-material":
                        newer_filing_desc = (
                            f"发现新版重大 8-K（Item {lat.get('items', '2.02/1.01')}，提交日 {lat.get('filing_date')}，"
                            f"accession {lat.get('accession')}）"
                        )
                    else:
                        newer_filing_desc = (
                            f"发现新版 {lat.get('form', form_k)}（报告期 {lat.get('report_date') or lat.get('filing_date')}，"
                            f"提交日 {lat.get('filing_date')}）"
                        )
                    break

            # Item 8.01 8-K is advisory only (does not falsely invalidate Mode A on routine announcements)
            lat_801 = latest_sec_filings.get("8-K-801")
            old_801 = snap_sec.get("8-K-801")
            ref_801_date = (
                (old_801.get("filing_date", "") if old_801 else "")
                or max((v.get("filing_date", "") for v in snap_sec.values() if isinstance(v, dict)), default="")
            )
            if lat_801 and (not old_801 or lat_801.get("accession") != old_801.get("accession")) and lat_801.get("filing_date", "") > ref_801_date:
                notice_items.append(
                    f"提示：公司新发了 Item 8.01 8-K（提交日 {lat_801.get('filing_date')}，accession {lat_801.get('accession')}），"
                    "若涉及新分红宣告或回购变动，可酌情切模式 B 更新。"
                )

        # 4. Third-party & slow-changing data freshness check (configurable TTL, default 7 days)
        snap_ts = _parse_iso_ts(snap_meta.get("saved_at"))
        if snap_ts is None and (sdir / "01_data.md").exists():
            snap_ts = (sdir / "01_data.md").stat().st_mtime

        fred_candidates = [
            (self.fred_dir() / "DGS10.csv", self.cache_dir / "fred" / "DGS10.csv"),
            (self.fred_dir() / "damodaran_erp.html", self.cache_dir / "fred" / "damodaran_erp.html"),
        ]
        fred_files = [next((p for p in pair if p.exists()), None) for pair in fred_candidates]
        fred_ages_days = [
            round((now - p.stat().st_mtime) / 86400.0, 1)
            for p in fred_files
            if p is not None
        ]
        fred_fresh = bool(fred_ages_days) and max(fred_ages_days) <= ttl_days

        mkt_raw = self.market_raw_dir(sym)
        mkt_raw_files = list(mkt_raw.glob("*.json")) if mkt_raw.exists() else []
        web_raw = self.web_raw_dir(sym)
        web_raw_files = list(web_raw.glob("*.json")) if web_raw.exists() else []

        snap_age_days = round((now - snap_ts) / 86400.0, 1) if snap_ts is not None else None
        third_party_age_days = snap_age_days
        if mkt_raw_files:
            oldest_mkt = max((now - p.stat().st_mtime) / 86400.0 for p in mkt_raw_files)
            third_party_age_days = round(oldest_mkt, 1)

        third_party_expired = False
        if snap_age_days is not None and snap_age_days > ttl_days:
            third_party_expired = True
        if fred_ages_days and max(fred_ages_days) > ttl_days:
            third_party_expired = True

        # Assemble missing / stale items clearly
        missing_items: list[str] = []
        if not cik:
            missing_items.append("尚未解析 SEC CIK")
        if not (facts_file and facts_file.exists()):
            missing_items.append("缺少 SEC XBRL companyfacts 原始数据")
        if len(text_files) < 1:
            missing_items.append("缺少本地 SEC 10-K/10-Q 原文文本")
        if sec_has_newer_filing and newer_filing_desc:
            missing_items.append(newer_filing_desc)
        if not has_req_snapshot:
            missing_items.append("尚未生成完整阶段 1 快照（01a/01b/01_data）")
        elif data_status == "BLOCKED":
            missing_items.append(f"阶段 1 快照为 BLOCKED（{data_reason}）")
        elif audit_verdict == "REWORK":
            missing_items.append("阶段 1D 质检尚未通过（仍为 REWORK）")
        if third_party_expired:
            age_txt = f"{snap_age_days} 天" if snap_age_days is not None else f">{ttl_days} 天"
            missing_items.append(f"第三方/利率/同业数据已超过 {ttl_days} 天自动有效期（当前 {age_txt}）")

        can_mode_a = bool(
            snapshot_quality_ok
            and sec_raw_ok
            and not sec_has_newer_filing
            and not third_party_expired
        )
        can_mode_b = bool(sec_raw_ok)

        if can_mode_a:
            status = "complete"
        elif has_req_snapshot and (sec_has_newer_filing or third_party_expired):
            status = "stale"
        elif can_mode_b or has_req_snapshot or mkt_raw_files or web_raw_files:
            status = "partial"
        else:
            status = "empty"

        # Compute total disk usage (library/{TICKER}/ + CIK-specific .cache/edgar/ files)
        disk_bytes = _dir_size_bytes(self.company_dir(sym))
        for cf in self._cik_cache_files(cik):
            try:
                disk_bytes += cf.stat().st_size
            except OSError:
                pass

        latest_period = manifest.get("latest_period_end") or _latest_period_label(latest_sec_filings)

        return {
            "ticker": sym,
            "company": company,
            "cik": cik,
            "exists": status != "empty",
            "status": status,  # complete | stale | partial | empty
            "can_mode_a": can_mode_a,
            "can_mode_b": can_mode_b,
            "latest_period_end": latest_period,
            "latest_sec_filings": latest_sec_filings,
            "ttl_days": ttl_days,
            "snapshot_age_days": snap_age_days,
            "third_party_age_days": third_party_age_days,
            "online_checked": online_checked,
            "online_check_error": online_check_error,
            "disk_bytes": disk_bytes,
            "disk_mb": round(disk_bytes / (1024 * 1024), 2),
            "checks": {
                "sec_raw_ok": sec_raw_ok,
                "sec_text_count": len(text_files),
                "sec_has_newer_filing": sec_has_newer_filing,
                "newer_filing_desc": newer_filing_desc,
                "snapshot_quality_ok": snapshot_quality_ok,
                "snapshot_files": snap_files_present,
                "data_status": data_status,
                "audit_verdict": audit_verdict,
                "fred_fresh": fred_fresh,
                "market_raw_count": len(mkt_raw_files),
                "web_raw_count": len(web_raw_files),
                "third_party_expired": third_party_expired,
            },
            "missing_items": missing_items,
            "notice_items": notice_items,
            "updated_at": manifest.get("updated_at") or snap_meta.get("saved_at") or "",
        }

    async def list_companies(
        self,
        *,
        ttl_days: int = 7,
        runs_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """List all companies in library/ (plus any CIK-only SEC caches)."""
        if runs_dir is not None:
            self.backfill_from_runs(runs_dir)

        tickers: set[str] = set()
        seen_ciks: set[str] = set()
        if self.library_dir.exists():
            for d in self.library_dir.iterdir():
                if d.is_dir() and not d.name.startswith(".") and not d.name.startswith("_"):
                    sym = sanitize_ticker(d.name)
                    tickers.add(sym)
                    m = self.load_manifest(sym)
                    c = m.get("cik") or (_lookup_cik_from_cache(sym, self.cache_dir, self.library_dir)[0] or "")
                    if c:
                        seen_ciks.add(c)

        # Also surface any legacy CIK-only SEC caches still in .cache/edgar/
        tf = next((p for p in _tickers_file_candidates(self.library_dir, self.cache_dir) if p.exists()), None)
        if tf is not None and (self.cache_dir / "edgar").exists():
            try:
                cik_to_ticker: dict[str, str] = {}
                for entry in json.loads(tf.read_text(encoding="utf-8")).values():
                    c = f"{int(entry['cik_str']):010d}"
                    cik_to_ticker.setdefault(c, str(entry.get("ticker", "")).upper())
                for fp in (self.cache_dir / "edgar").glob("facts_*.json"):
                    c = fp.stem.replace("facts_", "")
                    if c in seen_ciks:
                        continue
                    t = cik_to_ticker.get(c)
                    if t:
                        tickers.add(sanitize_ticker(t))
                        seen_ciks.add(c)
            except Exception:
                pass

        items: list[dict[str, Any]] = []
        for sym in sorted(tickers):
            info = await self.assess_completeness(sym, ttl_days=ttl_days, check_online=False)
            if info["exists"]:
                items.append(info)
        items.sort(key=lambda x: (x["status"] != "complete", -(x["disk_bytes"] or 0), x["ticker"]))
        return items

    def delete_company(self, ticker: str) -> dict[str, Any]:
        """Delete a company's local library folder AND its CIK-specific SEC cache files (never touches runs/)."""
        sym = sanitize_ticker(ticker)
        manifest = self.load_manifest(sym)
        cik = manifest.get("cik") or ""
        if not cik:
            cik_found, _ = _lookup_cik_from_cache(sym, self.cache_dir, self.library_dir)
            cik = cik_found or ""

        removed_edgar = 0
        for cf in self._cik_cache_files(cik):
            try:
                cf.unlink()
                removed_edgar += 1
            except OSError:
                pass

        cdir = self.company_dir(sym)
        removed_lib = False
        if cdir.exists():
            shutil.rmtree(cdir)
            removed_lib = True

        return {
            "ticker": sym,
            "removed_library_dir": removed_lib,
            "removed_edgar_files": removed_edgar,
        }

    def restore_stage1_files(self, ticker: str, run_dir: Path) -> list[str]:
        """Copy verified Stage 1 snapshot files (excluding 01_market.md) into run_dir for Mode A."""
        sym = sanitize_ticker(ticker)
        sdir = self.snapshot_dir(sym)
        restored: list[str] = []
        for fname in self.SNAPSHOT_FILES:
            src = sdir / fname
            if src.exists():
                shutil.copy2(src, run_dir / fname)
                restored.append(fname)
        return restored

    async def refresh_live_market_artifact(
        self,
        ticker: str,
        company: str,
        run_dir: Path,
        market_client: Any,
    ) -> dict[str, Any]:
        """Build a fresh, live-priced 01_market.md for Mode A fast reuse (~1-2 seconds, 0 LLM tokens)."""
        sym = sanitize_ticker(ticker)
        data_md = ""
        for cand in ("01_data.md", "01a_core.md"):
            p = run_dir / cand
            if p.exists():
                data_md = p.read_text(encoding="utf-8", errors="replace")
                break
        hist_md = (
            (run_dir / "01b_history.md").read_text(encoding="utf-8", errors="replace")
            if (run_dir / "01b_history.md").exists()
            else ""
        )
        ref_mkt = ""
        ref_path = self.snapshot_dir(sym) / "01_market_ref.md"
        if ref_path.exists():
            ref_mkt = ref_path.read_text(encoding="utf-8", errors="replace")

        bs_date = _extract_latest_bs_date_from_text(data_md)
        snap = await market_client.get_market_snapshot(sym, since_date=bs_date)
        price = snap.get("current_price")
        trade_date = snap.get("last_trading_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        val_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        currency = snap.get("currency") or "USD"
        mcap = snap.get("market_cap")
        ev = snap.get("enterprise_value")
        pe_ttm = snap.get("trailing_pe")
        pe_fwd = snap.get("forward_pe")
        pb = snap.get("price_to_book")
        ps = snap.get("price_to_sales")
        ev_rev = snap.get("ev_to_revenue")
        ev_ebitda = snap.get("ev_to_ebitda")
        div_yield = snap.get("dividend_yield")
        div_rate = snap.get("dividend_rate")

        mcap_m = (float(mcap) / 1e6) if mcap is not None else None
        ev_m = (float(ev) / 1e6) if ev is not None else None
        ttm_fcf_m = _extract_ttm_fcf_from_core(data_md)
        fcf_yield = (ttm_fcf_m / mcap_m) if (ttm_fcf_m is not None and mcap_m and mcap_m > 0) else None
        p_fcf = (mcap_m / ttm_fcf_m) if (ttm_fcf_m is not None and ttm_fcf_m > 0 and mcap_m) else None

        hist_pes, hist_pfcfs = _extract_historical_multiples_from_history(hist_md)

        def _pctile(cur_val: float | None, sample: list[float]) -> str:
            if cur_val is None or not sample:
                return "N/A（历史样本不足）"
            n = len(sample)
            le = sum(1 for x in sample if x <= cur_val)
            return f"{le / n * 100:.1f}%（历史样本 n={n}，年度；{le}/{n} 不高于当前）"

        # Post-balance-sheet dividends check: preserve SEC-verified payment date from ref_mkt if identical ex-date
        divs_after = snap.get("dividends_after_since_date") or []
        div_status = "OK"
        div_note_lines: list[str] = []
        if not divs_after:
            div_note_lines.append("无（最新资产负债表日至估值日之间未检测到除息分红）。")
        else:
            all_verified = True
            div_note_lines.append("|除息日|每股金额|支付日与核查说明|")
            div_note_lines.append("|---|---:|---|")
            for dv in divs_after:
                ex_d = str(dv.get("ex_dividend_date", ""))
                amt = dv.get("amount_per_share")
                verified_pay_date = _extract_verified_div_pay_date(ref_mkt, ex_d)
                if verified_pay_date:
                    div_note_lines.append(
                        f"|{ex_d}|${float(amt):.4f}|[事实] 沿用同财报期 SEC 核验支付日：{verified_pay_date}|"
                    )
                else:
                    all_verified = False
                    div_note_lines.append(
                        f"|{ex_d}|${float(amt):.4f}|[第三方] 新检测到除息分红，支付日待核查（建议阶段 3 前确认或重跑 1B）|"
                    )
            if not all_verified:
                div_status = "PARTIAL"

        if price is None:
            status_line = "STATUS: PARTIAL（当前股价缺失，阶段 3 前必须补齐）"
        elif div_status == "PARTIAL":
            status_line = "STATUS: PARTIAL（复用本地已核验阶段 1 资料并刷新实时行情；新检测到资产负债表日后除息分红，支付日待核查）"
        else:
            status_line = "STATUS: OK"

        def _fx(v: float | None, suffix: str = "x") -> str:
            return f"{float(v):.2f}{suffix}" if v is not None else "N/A"

        def _fp(v: float | None) -> str:
            if v is None:
                return "N/A"
            # yfinance dividendYield can be percent (e.g. 2.68) or decimal (0.0268)
            val = float(v)
            return f"{val:.2f}%" if val > 0.5 else f"{val * 100:.2f}%"

        cur_sym = "$" if currency == "USD" else f"{currency} "
        lines = [
            status_line,
            "",
            "## 市场快照（模式 A：实时行情刷新）",
            f"[第三方] 估值日期：{val_date}；最近交易日收盘价（{trade_date}）：**{cur_sym}{price:,.2f}**；"
            + (f"市值 {cur_sym}{mcap_m:,.1f}m；" if mcap_m is not None else "")
            + (f"企业价值 {cur_sym}{ev_m:,.1f}m；" if ev_m is not None else "")
            + f"计价货币：{currency}。",
            "",
            "|指标|当前值|历史分位数 / 口径说明|",
            "|---|---:|---|",
            f"|当前股价|{cur_sym}{price:,.2f}（{trade_date}）|[第三方] Yahoo Finance|",
            f"|市值|{cur_sym}{mcap_m:,.1f}m|[第三方] Yahoo Finance|" if mcap_m is not None else "|市值|N/A|[第三方] 缺失|",
            f"|当前 PE（TTM）|{_fx(pe_ttm)}|{_pctile(pe_ttm, hist_pes)}|",
            f"|远期 PE|{_fx(pe_fwd)}|[第三方] Yahoo Finance 一致预期|",
            f"|P/FCF [计算]|{_fx(p_fcf)}|{_pctile(p_fcf, hist_pfcfs)}|",
            f"|P/B / P/S|{_fx(pb)} / {_fx(ps)}|[第三方] Yahoo Finance|",
            f"|EV/收入 / EV/EBITDA|{_fx(ev_rev)} / {_fx(ev_ebitda)}|[第三方] Yahoo Finance|",
            f"|核心现金流收益率 [计算]|{fcf_yield * 100:.2f}%|TTM FCF {cur_sym}{ttm_fcf_m:,.1f}m ÷ 市值|"
            if (fcf_yield is not None and ttm_fcf_m is not None)
            else "|核心现金流收益率 [计算]|N/A|未在 01a/01_data 提取到正 TTM FCF|",
            f"|股息率|{_fp(div_yield)}|年化每股股息 {cur_sym}{div_rate:.2f}|"
            if div_rate is not None
            else f"|股息率|{_fp(div_yield)}|[第三方] Yahoo Finance|",
            "",
            f"## 最新资产负债表日（{bs_date or '见 01_data.md'}）后已付分红",
            *div_note_lines,
            "",
            "## 来源清单",
            f"1. [第三方] Yahoo Finance ({sym}) 实时行情快照，抓取于 {snap.get('retrieved_at_utc', val_date)}：{snap.get('source', '')}",
            "2. [事实] 历史财报、正常化与分位数样本复用自本地已核验资料库 `library/" + sym + "/stage1_snapshot/`",
            "",
        ]
        content = "\n".join(lines)
        (run_dir / "01_market.md").write_text(content, encoding="utf-8")
        # Only update reference copy in library if we did not downgrade an existing verified dividend reference
        ref_snap_path = self.snapshot_dir(sym) / "01_market_ref.md"
        if self.snapshot_dir(sym).exists() and (div_status == "OK" or not ref_snap_path.exists()):
            ref_snap_path.write_text(content, encoding="utf-8")
        return {
            "status": "PARTIAL" if "PARTIAL" in status_line else "OK",
            "price": price,
            "trade_date": trade_date,
        }
