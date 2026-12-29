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


def _lookup_cached_cik(ticker: str, cache_dir: Path) -> str | None:
    """Resolve 10-digit CIK purely from local .cache/edgar/company_tickers.json (zero network)."""
    tickers_file = cache_dir / "edgar" / "company_tickers.json"
    if not tickers_file.exists():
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


def _extract_accessed_filings_from_logs(run_dir: Path) -> dict[str, set[str]]:
    """Inspect logs/stage_1{a,b,c}.jsonl to see which SEC accession numbers were actually inspected."""
    accessed: dict[str, set[str]] = {"1a": set(), "1b": set(), "1c": set()}
    logs_dir = run_dir / "logs"
    for sid in ("1a", "1b", "1c"):
        p = logs_dir / f"stage_{sid}.jsonl"
        if not p.exists():
            continue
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
                if acc:
                    accessed[sid].add(acc)
    return accessed


def _summarize_key_sec_filings(cik: str, cache_dir: Path, accessed_all: set[str]) -> list[dict[str, Any]]:
    """List key recent filings from cached submissions_<CIK>.json and flag whether Stage 1 opened them."""
    sub_file = cache_dir / "edgar" / f"submissions_{cik}.json"
    if not sub_file.exists():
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

    cutoff_8k = (datetime.now(timezone.utc) - timedelta(days=200)).strftime("%Y-%m-%d")

    key_filings: list[dict[str, Any]] = []
    counts = {"10-K": 0, "10-Q": 0, "8-K": 0}
    for idx, form in enumerate(forms):
        fu = str(form).upper()
        fdate = str(dates[idx]) if idx < len(dates) else ""
        rdate = str(report_dates[idx]) if idx < len(report_dates) else ""
        acc = str(accessions[idx]) if idx < len(accessions) else ""
        items = items_list[idx] if idx < len(items_list) else []

        include = False
        if fu == "10-K" and counts["10-K"] < 2:
            include = True
            counts["10-K"] += 1
        elif fu == "10-Q" and counts["10-Q"] < 2:
            include = True
            counts["10-Q"] += 1
        elif fu == "8-K" and counts["8-K"] < 6 and fdate >= cutoff_8k:
            # Focus on earnings (2.02) and dividend/other events (8.01)
            item_strs = [str(x) for x in (items or [])]
            if any(it in ("2.02", "8.01") for it in item_strs):
                include = True
                counts["8-K"] += 1

        if include:
            key_filings.append(
                {
                    "form": fu,
                    "filing_date": fdate,
                    "report_date": rdate,
                    "accession_number": acc,
                    "items": items,
                    "opened_by_stage1": acc in accessed_all,
                }
            )
    return key_filings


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


def build_stage1_coverage_dossier(
    run_dir: Path,
    ticker: str,
    cache_dir: Path,
    rework_round: int = 0,
) -> str:
    """Build a concise, strictly market-blind coverage dossier banner for Stage 1D."""
    accessed = _extract_accessed_filings_from_logs(run_dir)
    accessed_all = accessed["1a"] | accessed["1b"] | accessed["1c"]
    cik = _lookup_cached_cik(ticker, cache_dir)

    lines: list[str] = [
        "===== [SYSTEM_STAGE1_COVERAGE_DOSSIER] =====",
        f"当前质检轮次：第 {rework_round + 1} 轮"
        + ("（返工后最终复检：严禁再次打回，必须输出 VERDICT: PASS）" if rework_round >= 1 else "（初检：如发现可由法定文件补全的实质遗漏，可输出 VERDICT: REWORK，系统最多自动打回 1 轮）"),
        f"阶段 1 已打开检索的 SEC 申报数：1A={len(accessed['1a'])} 份, 1B={len(accessed['1b'])} 份, 1C={len(accessed['1c'])} 份",
    ]

    deterministic_flags: list[str] = []

    if cik:
        key_filings = _summarize_key_sec_filings(cik, cache_dir, accessed_all)
        if key_filings:
            lines.append("\n### 关键 SEC 法定文件覆盖对照（来自本地 submissions 缓存）")
            lines.append("|表单|申报日|报告期|Accession|Items|阶段1是否已打开|")
            lines.append("|---|---|---|---|---|---|")
            for kf in key_filings:
                opened = "✅ 已打开" if kf["opened_by_stage1"] else "❌ 未打开"
                items_str = ",".join(str(x) for x in (kf["items"] or [])) or "-"
                lines.append(
                    f"|{kf['form']}|{kf['filing_date']}|{kf['report_date']}|{kf['accession_number']}|{items_str}|{opened}|"
                )

            # Flag unopened prior-year 10-K if 01_data.md has missing prior-year KPIs
            ten_ks = [k for k in key_filings if k["form"] == "10-K"]
            data_md = (run_dir / "01_data.md").read_text(encoding="utf-8", errors="replace") if (run_dir / "01_data.md").exists() else ""
            if len(ten_ks) >= 2 and not ten_ks[1]["opened_by_stage1"]:
                if any(kw in data_md for kw in ("未在本K三年表披露", "未披露", "缺失")):
                    deterministic_flags.append(
                        f"上一年 10-K（{ten_ks[1]['filing_date']}，accession: {ten_ks[1]['accession_number']}）未被阶段 1 打开；"
                        "若 01_data.md 的关键经营指标或历史附注缺少前 1–2 年数据，请抽查该 10-K 确认是否可补全。"
                    )

            # Flag unopened recent Item 2.02 earnings 8-K
            unopened_202 = [
                k for k in key_filings
                if k["form"] == "8-K" and "2.02" in [str(x) for x in (k["items"] or [])] and not k["opened_by_stage1"]
            ]
            if unopened_202:
                latest_202 = unopened_202[0]
                deterministic_flags.append(
                    f"最新业绩发布 8-K（Item 2.02，{latest_202['filing_date']}，accession: {latest_202['accession_number']}）未被阶段 1 打开；"
                    "业绩公告附件（EX-99.1）常包含季度分红宣告/实际支付日、非 GAAP 调节及经营指引。"
                )

        # Also list cached local text files for this CIK
        edgar_dir = cache_dir / "edgar"
        if edgar_dir.exists():
            cached_txts = sorted(p.name for p in edgar_dir.glob(f"text_{cik}_*.txt"))
            if cached_txts:
                lines.append(f"\n本地已缓存纯文本财报文件（.cache/edgar/）：共 {len(cached_txts)} 份（" + ", ".join(cached_txts[:8]) + ("..." if len(cached_txts) > 8 else "") + "）")

    # Price-blind dividend payment date check from 01_market.md
    div_flag = _check_market_dividend_date_blind(run_dir)
    if div_flag:
        deterministic_flags.append(div_flag)

    # Structural table check on 01_data.md
    if (run_dir / "01_data.md").exists():
        d_md = (run_dir / "01_data.md").read_text(encoding="utf-8", errors="replace")
        table_txt = "\n".join(ln for ln in d_md.splitlines() if ln.lstrip().startswith("|"))
        if "多元业务" in d_md and not (("分部" in table_txt) and ("营业利润率" in table_txt or "收入占比" in table_txt)):
            deterministic_flags.append("01_data.md 标有「多元业务」标签，但缺少多期分部业绩表（含收入占比/营业利润率）。")
        if "拆股" in d_md and "N/A" in d_md and "历史估值" in d_md:
            deterministic_flags.append("01_data.md 存在拆股口径不一致导致早年每股序列被标 N/A，请核查是否已在缺失项中清晰说明影响。")

    if deterministic_flags:
        lines.append("\n### Python 确定性预检提醒（请逐项查验后决定是否打回）")
        for idx, flag in enumerate(deterministic_flags, 1):
            lines.append(f"{idx}. {flag}")
    else:
        lines.append("\n### Python 确定性预检：未发现明显漏查硬缺口（仍请核查分部/指标/附注语义完备度）。")

    lines.append("===== END OF SYSTEM_STAGE1_COVERAGE_DOSSIER =====")
    return "\n".join(lines)
