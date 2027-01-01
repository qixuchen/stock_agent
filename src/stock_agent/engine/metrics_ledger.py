"""Deterministic Financial Metrics Lookup Ledger & Valuation DAG (指标查询表 + 计算链).

Aggregates LaTeX formulas, step-by-step per-scenario LaTeX calculations, multi-period evolution,
three-scenario comparisons with automatic DAG diff tracing (direct upstream + recursive assumptions),
Option C nested detail tables (B0 segment roll-up, normalization bridge, balance-sheet bridge),
and a complete Route A calculation DAG with recursive assumption-dependency propagation and
automatic pruning of zero/inapplicable branches.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from stock_agent.engine.provenance import build_assumptions_provenance, normalize_facts_payload

SCENARIO_KEYS = ("悲观", "基准", "乐观")


def _fnum(v: float | None, dec: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):,.{dec}f}"


def _fpct(v: float | None, dec: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{float(v) * 100:.{dec}f}%"


def _tex_esc(s: str) -> str:
    """Escape plain text for safe inclusion inside KaTeX \\text{...}."""
    return (
        str(s)
        .replace("\\", "")
        .replace("{", "(")
        .replace("}", ")")
        .replace("$", r"\$")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("_", r"\_")
    )


def _tex_num(v: float | None, dec: int = 2) -> str:
    if v is None:
        return r"\text{N/A}"
    return f"{float(v):,.{dec}f}".replace(",", "{,}")


def _tex_pct(v: float | None, dec: int = 2) -> str:
    if v is None:
        return r"\text{N/A}"
    return f"{float(v) * 100:.{dec}f}" + r"\%"


def _tex_cur(currency: str) -> str:
    return r"\$" if currency == "USD" else rf"\text{{{_tex_esc(currency)} }}\,"


def _split_pair(val: str) -> list[str]:
    return [p.strip() for p in re.split(r"\s*/\s*|\s*／\s*", val or "") if p.strip()]


def _parse_pct_str(s: str | None) -> float | None:
    if not s:
        return None
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*%", str(s))
    if not m:
        return None
    try:
        return float(m.group(1)) / 100.0
    except ValueError:
        return None


def _norm_cmp(val: str | None) -> str:
    s = re.sub(r"\s+", "", str(val or "")).replace("／", "/").lower()
    return s


def _delta_label(val: float | None, base: float | None, kind: str = "currency", cur: str = "$") -> str:
    if val is None or base is None:
        return ""
    diff = float(val) - float(base)
    if abs(diff) < 1e-9:
        return "与基准持平"
    if kind == "pct_pt":
        return f"相对基准 {diff * 100:+.2f} 个百分点"
    if kind == "mult":
        return f"相对基准 {diff:+.1f}x"
    pct_str = f"（{diff / abs(float(base)) * 100:+.1f}%）" if abs(float(base)) > 1e-9 else ""
    if kind == "millions":
        return f"相对基准 {diff:+,.1f}m{pct_str}"
    return f"相对基准 {'+' if diff >= 0 else '-'}{cur}{abs(diff):,.2f}{pct_str}"


def _extract_section_tables(path: Path, kw_pattern: str) -> list[dict[str, Any]]:
    """Extract GFM Markdown tables inside any section heading matching kw_pattern."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    in_sec = False
    sec_level = 99
    sec_title = ""
    i = 0

    def split_row(s: str) -> list[str]:
        s = s.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in s.split("|")]

    while i < len(lines):
        ln = lines[i]
        hm = re.match(r"^(#{1,4})\s+(.+)$", ln)
        if hm:
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            if re.search(kw_pattern, title, re.IGNORECASE):
                in_sec = True
                sec_level = lvl
                sec_title = title
            elif in_sec and lvl <= sec_level:
                in_sec = False
                sec_level = 99
            i += 1
            continue

        if (
            in_sec
            and "|" in ln
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", lines[i + 1])
        ):
            headers = split_row(ln)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row = split_row(lines[i])
                if len(row) < len(headers):
                    row.extend([""] * (len(headers) - len(row)))
                elif len(row) > len(headers):
                    row = row[: len(headers)]
                rows.append(row)
                i += 1
            if headers and rows:
                out.append({"title": sec_title, "headers": headers, "rows": rows})
            continue
        i += 1
    return out


def _extract_discount_rate_facts(run_dir: Path) -> dict[str, dict[str, str]]:
    """Extract observed Rf, AAA bond yield, Beta, and ERP values from 01_data.md."""
    tables = _extract_section_tables(run_dir / "01_data.md", r"折现率")
    out: dict[str, dict[str, str]] = {}
    for tbl in tables:
        for row in tbl["rows"]:
            if len(row) < 2:
                continue
            k_cell = row[0]
            v_cell = row[1]
            src_cell = row[2] if len(row) > 2 else ""
            if not out.get("rf") and re.search(r"国债|DGS10|无风险", k_cell, re.IGNORECASE):
                out["rf"] = {"value": v_cell, "source": src_cell}
            elif not out.get("aaa") and re.search(r"AAA|Aaa|优质公司债", k_cell, re.IGNORECASE) and not re.search(r"信用评级", k_cell):
                out["aaa"] = {"value": v_cell, "source": src_cell}
            elif not out.get("beta") and re.search(r"Beta", k_cell, re.IGNORECASE) and not re.search(r"^同业Beta", k_cell, re.IGNORECASE):
                out["beta"] = {"value": v_cell, "source": src_cell}
            elif not out.get("erp") and re.search(r"ERP|股权风险溢价", k_cell, re.IGNORECASE):
                out["erp"] = {"value": v_cell, "source": src_cell}
    return out


def _strip_meta_tags(s: str) -> str:
    """Remove inline [事实]/[计算]/[第三方] tags from table headers/row labels."""
    cleaned = re.sub(r"\[(?:事实|计算|第三方|假设)(?:/(?:事实|计算|第三方|假设))*\]", "", s or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _fmt_multiple_cell(raw: str) -> str:
    """Format a multiple cell like '33.7' or '10.22(5)' cleanly as '33.7x' or '10.22x (n=5)'."""
    s = _strip_meta_tags(raw)
    m_cnt = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*[xX]?\s*[（(](\d+)[）)]$", s)
    if m_cnt:
        return f"{m_cnt.group(1)}x (n={m_cnt.group(2)})"
    m_num = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*[xX]?$", s)
    if m_num:
        return f"{m_num.group(1)}x"
    return s if s.lower().endswith("x") else f"{s}x"


def _extract_hist_multiples_table(run_dir: Path) -> tuple[dict[str, Any] | None, str, str, dict[str, str]]:
    """Extract historical year-end valuation multiples table (wide OR compact layout) and scalar medians from 01_data.md §7."""
    tables = _extract_section_tables(run_dir / "01_data.md", r"7[\.\s、]|历史估值|历史年末")
    scalars: dict[str, str] = {}
    for tbl in tables:
        headers = tbl["headers"]
        rows = tbl["rows"]
        hdr_join = " ".join(headers).lower()
        row_keys = [r[0].lower() for r in rows if r]

        # Layout A (wide/transposed): | FY | 16 | ... | 中位数 |  with metric rows (PE, P/FCF, ...)
        is_hist_wide = ("中位" in hdr_join) and any(
            re.search(r"\bpe\b|p/fcf|p/b|p/affo|ev/sales", rk) for rk in row_keys
        )
        if is_hist_wide:
            parts: list[str] = []
            for r in rows:
                if len(r) >= 2:
                    k = _strip_meta_tags(r[0])
                    med = r[-1].strip()
                    if med and not re.search(r"N/A|缺失|^[-—]+$", med, re.IGNORECASE):
                        med_fmt = _fmt_multiple_cell(med)
                        k_clean = re.sub(r"\s*[\(（]?x[\)）]?$", "", k, flags=re.IGNORECASE).strip()
                        parts.append(f"{k_clean} 中位 {med_fmt}")
                        k_low = k_clean.lower()
                        if "p/fcf" in k_low:
                            scalars["p_fcf"] = med_fmt
                        elif re.search(r"\bpe\b|p/e", k_low):
                            scalars["pe"] = med_fmt
            val_str = " · ".join(parts[:2]) if parts else "见明细表"
            yr_cols = [h for h in headers[1:-1] if h]
            period_note = f"样本期 {yr_cols[0]}–{yr_cols[-1]}（共 {len(yr_cols)} 期）" if len(yr_cols) >= 2 else ""
            calc_str = (f"{period_note}；" if period_note else "") + ("，".join(parts) if parts else "详见下方历史估值倍数表。")
            detail = {
                "title": "自身历史年末估值倍数及中位数（来自 01_data.md §7）",
                "headers": headers,
                "rows": rows,
            }
            return detail, val_str, calc_str, scalars

        # Layout B (compact/columnar): | 历史年末估值... | PE | P/FCF | EV/收入 | ... | with a 中位数 row
        med_row = next((r for r in rows if r and "中位" in r[0]), None)
        is_hist_compact = (
            med_row is not None
            and any(k in headers[0] for k in ("历史", "年末", "FY", "估值"))
            and not any(k in hdr_join for k in ("同业", "可比", "远期pe"))
            and any(re.search(r"\bpe\b|p/fcf|p/b|p/affo|ev/收入|ev/sales", h.lower()) for h in headers[1:])
        )
        if is_hist_compact and med_row:
            parts = []
            for idx, h in enumerate(headers[1:], start=1):
                if idx < len(med_row):
                    v = med_row[idx].strip()
                    if v and not re.search(r"N/A|缺失|^[-—]+$", v, re.IGNORECASE):
                        h_clean = _strip_meta_tags(h)
                        v_fmt = _fmt_multiple_cell(v)
                        parts.append(f"{h_clean} 中位 {v_fmt}")
                        h_low = h_clean.lower()
                        if "p/fcf" in h_low:
                            scalars["p_fcf"] = v_fmt
                        elif re.search(r"\bpe\b|p/e", h_low):
                            scalars["pe"] = v_fmt
            val_str = " · ".join(parts[:2]) if parts else "见明细表"
            hdr0_clean = _strip_meta_tags(headers[0])
            calc_str = (f"{hdr0_clean}：" if hdr0_clean else "") + ("，".join(parts) if parts else "详见下方历史估值倍数表。")
            detail = {
                "title": "自身历史年末估值倍数及中位数（来自 01_data.md §7）",
                "headers": headers,
                "rows": rows,
            }
            return detail, val_str, calc_str, scalars

    return None, "见 01_data.md §7", "历史年末倍数表详见 01_data.md 第 7 节。", scalars


def _extract_peer_multiples_table(run_dir: Path) -> tuple[dict[str, Any] | None, str, str, dict[str, str]]:
    """Extract comparable peer valuation multiples table and scalar medians from 01_data.md §7."""
    tables = _extract_section_tables(run_dir / "01_data.md", r"7[\.\s、]|同业")
    scalars: dict[str, str] = {}
    for tbl in tables:
        hdr_join = " ".join(tbl["headers"]).lower()
        if not (
            any(k in hdr_join for k in ("公司", "ticker", "同业", "可比"))
            and any(k in hdr_join for k in ("远期pe", "forward pe", "ev/ebit", "ev/收入", "p/fcf"))
        ):
            continue
        headers = tbl["headers"]
        rows = tbl["rows"]
        peers = [_strip_meta_tags(r[0]) for r in rows if r and "中位" not in r[0]]
        med_row = next((r for r in rows if r and "中位" in r[0]), None)
        med_parts: list[str] = []
        if med_row:
            for key_name, col_label, target_kws in (
                ("fwd_pe", "远期PE", ("远期pe", "forward pe")),
                ("p_fcf", "P/FCF", ("p/fcf",)),
                ("ev_ebit", "EV/EBIT", ("ev/ebit",)),
                ("ev_rev", "EV/收入", ("ev/收入", "ev/sales")),
            ):
                for idx, h in enumerate(headers):
                    if any(kw in h.lower() for kw in target_kws) and idx < len(med_row):
                        v = med_row[idx].strip()
                        if v and not re.search(r"N/A|缺失|^[-—]+$", v, re.IGNORECASE):
                            v_fmt = _fmt_multiple_cell(v)
                            med_parts.append(f"{col_label} {v_fmt}")
                            scalars[key_name] = v_fmt
                        break
        val_str = " · ".join(med_parts[:3]) if med_parts else (f"{len(peers)} 家同业" if peers else "见明细表")
        calc_str = (
            f"可比同业（{len(peers)} 家：{', '.join(peers)}）统一截面中位数：" + "，".join(med_parts)
            if med_parts
            else "详见下方可比同业估值对标表。"
        )
        detail = {
            "title": "可比同业估值与经营指标对标表（来自 01_data.md §7）",
            "headers": headers,
            "rows": rows,
        }
        return detail, val_str, calc_str, scalars
    return None, "见 01_data.md §7", "可比同业倍数表详见 01_data.md 第 7 节。", scalars


def _extract_market_snapshot(run_dir: Path) -> dict[str, str]:
    """Extract observed PE, Forward PE, P/FCF, FCF yield, dividend yield, and market cap from 01_market.md."""
    mp = run_dir / "01_market.md"
    if not mp.exists():
        return {}
    text = mp.read_text(encoding="utf-8", errors="replace")
    out: dict[str, str] = {}

    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        k, v = cells[0], cells[1]
        if not out.get("pe_ttm") and re.search(r"TTM\s*PE|当前PE（TTM）|^PE$", k, re.IGNORECASE):
            m = re.search(r"(\d+(?:\.\d+)?x)", v, re.IGNORECASE)
            if m:
                out["pe_ttm"] = m.group(1)
        if not out.get("pe_fwd") and re.search(r"远期\s*PE", k, re.IGNORECASE):
            xs = re.findall(r"(\d+(?:\.\d+)?x)", v, re.IGNORECASE)
            if xs:
                # If row is "当前PE（TTM）／远期PE | 24.20x／19.14x"
                if re.search(r"TTM", k, re.IGNORECASE) and len(xs) >= 2:
                    out.setdefault("pe_ttm", xs[0])
                    out["pe_fwd"] = xs[1]
                else:
                    out["pe_fwd"] = xs[0]
        if not out.get("p_fcf") and re.search(r"P/FCF", k, re.IGNORECASE):
            m = re.search(r"(\d+(?:\.\d+)?x)", v, re.IGNORECASE)
            if m:
                out["p_fcf"] = m.group(1)
        if not out.get("fcf_yield") and re.search(r"(核心.*现金流|FCF).*收益率", k, re.IGNORECASE):
            m = re.search(r"(-?\d+(?:\.\d+)?%)", v)
            if m:
                out["fcf_yield"] = m.group(1)
        if not out.get("div_yield") and re.search(r"股息率", k):
            m = re.search(r"(-?\d+(?:\.\d+)?%)", v)
            if m:
                out["div_yield"] = m.group(1)
        if not out.get("market_cap") and re.search(r"市值", k):
            m = re.search(r"(\$[0-9,]+(?:\.\d+)?\s*(?:bn|m|B|M|亿)?)", v)
            if m:
                out["market_cap"] = m.group(1)

    # Prose fallback (e.g. MSFT has P/FCF 57.43x in paragraph text)
    if not out.get("p_fcf"):
        m = re.search(r"P/FCF\s*([0-9]+(?:\.[0-9]+)?x)", text, re.IGNORECASE)
        if m:
            out["p_fcf"] = m.group(1)
    if not out.get("market_cap"):
        m = re.search(r"市值\s*(\$[0-9,]+(?:\.[0-9]+)?\s*(?:bn|m|B|M)?)", text)
        if m:
            out["market_cap"] = m.group(1)
    return out


def _extract_relative_val_summary(run_dir: Path, facts: dict[str, Any] | None = None) -> str | None:
    """Extract concise implied price range from 03_facts.json['relative'] (preferred) or 03_valuation.md."""
    prices: list[float] = []
    if facts and isinstance(facts.get("relative"), list):
        for r in facts["relative"]:
            v = r.get("implied_ps")
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                prices.append(float(v))
    vp = run_dir / "03_valuation.md"
    if not prices and vp.exists():
        for tbl in _extract_section_tables(vp, r"相对估值|5\.3"):
            col_idx = -1
            for idx, h in enumerate(tbl["headers"]):
                if re.search(r"隐含.*每股|隐含股价|每股价值", h):
                    col_idx = idx
                    break
            if col_idx < 0:
                continue
            for row in tbl["rows"]:
                if col_idx >= len(row):
                    continue
                m = re.search(r"\$?\s*([0-9][0-9,]*\.\d{1,2})", row[col_idx])
                if m:
                    try:
                        prices.append(float(m.group(1).replace(",", "")))
                    except ValueError:
                        pass
    if not prices and vp.exists():
        saw_rel_row = False
        for tbl in _extract_section_tables(vp, r"反向估值与辅助验证|5\."):
            for row in tbl["rows"]:
                if len(row) >= 2 and "相对估值" in row[0]:
                    saw_rel_row = True
                    m = re.search(r"\$?\s*([0-9][0-9,]*\.\d{1,2})", row[1])
                    if m:
                        try:
                            prices.append(float(m.group(1).replace(",", "")))
                        except ValueError:
                            pass
        if not prices and saw_rel_row:
            return "N/A（有效倍数缺失）"
    if not prices:
        return None
    lo, hi = min(prices), max(prices)
    return f"${lo:,.2f}" if abs(lo - hi) < 0.01 else f"${lo:,.2f}–${hi:,.2f}"


def _extract_equity_bond_summary(run_dir: Path) -> str | None:
    """Extract current vs Year 10 pre-tax yield from 03_valuation.md §5 / §5.2 if available."""
    vp = run_dir / "03_valuation.md"
    if not vp.exists():
        return None
    y_cur = None
    y_10 = None
    for tbl in _extract_section_tables(vp, r"股权债券|5\.2"):
        y_col = -1
        for idx, h in enumerate(tbl["headers"]):
            if re.search(r"税前.*收益率|盈利收益率", h):
                y_col = idx
                break
        if y_col < 0:
            continue
        for row in tbl["rows"]:
            if y_col >= len(row):
                continue
            lbl = row[0]
            val = row[y_col]
            if re.search(r"当前|起点|第\s*0\s*年", lbl):
                y_cur = val
            elif re.search(r"第\s*10\s*年", lbl):
                y_10 = val
    if not y_cur and not y_10:
        for tbl in _extract_section_tables(vp, r"反向估值与辅助验证|5\."):
            for row in tbl["rows"]:
                if len(row) >= 2 and "股权债券" in row[0]:
                    pcts = re.findall(r"\d+\.\d+%", row[1])
                    if len(pcts) >= 3:
                        return f"{pcts[0]} → {pcts[2]}"
                    if pcts:
                        return pcts[0]
    if y_cur and y_10:
        return f"{y_cur} → {y_10}"
    return y_cur or y_10


def _finalize_dag(metrics: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prune inactive branches, compute bidirectional outputs, propagate assumptions, and compute scenario diffs."""
    active_metrics = [m for m in metrics if m.get("active", True)]
    by_id = {m["id"]: m for m in active_metrics}

    # 1. Filter inputs & couplings to active node IDs only
    edges: list[dict[str, Any]] = []
    outputs_map: dict[str, list[dict[str, str]]] = {m["id"]: [] for m in active_metrics}

    for m in active_metrics:
        clean_inputs: list[dict[str, str]] = []
        seen_in: set[str] = set()
        for inp in m.get("inputs") or []:
            src_id = inp["id"]
            if src_id in by_id and src_id != m["id"] and src_id not in seen_in:
                seen_in.add(src_id)
                role = inp.get("role", "")
                clean_inputs.append({"id": src_id, "role": role})
                outputs_map[src_id].append({"id": m["id"], "role": role})
                edges.append({"from": src_id, "to": m["id"], "kind": "solid", "role": role})
        m["inputs"] = clean_inputs

        clean_couplings: list[dict[str, str]] = []
        seen_cp: set[str] = set()
        for cp in m.get("couplings") or []:
            src_id = cp["id"]
            if src_id in by_id and src_id != m["id"] and src_id not in seen_cp:
                seen_cp.add(src_id)
                role = cp.get("role", "")
                clean_couplings.append({"id": src_id, "role": role})
                edges.append({"from": src_id, "to": m["id"], "kind": "dashed", "role": role})
        m["couplings"] = clean_couplings

    # 2. Assign reverse outputs
    for m in active_metrics:
        m["outputs"] = outputs_map[m["id"]]

    # 3. Recursive assumption-dependency propagation
    def collect_assumptions(nid: str, visiting: set[str]) -> set[str]:
        if nid in visiting:
            return set()
        visiting.add(nid)
        node = by_id[nid]
        found: set[str] = set()
        for edge_list in (node["inputs"], node["couplings"]):
            for ref in edge_list:
                pid = ref["id"]
                parent = by_id[pid]
                if parent["node_type"] == "assumption":
                    found.add(pid)
                found.update(collect_assumptions(pid, visiting))
        visiting.remove(nid)
        return found

    order_index = {m["id"]: idx for idx, m in enumerate(active_metrics)}
    for m in active_metrics:
        if m["node_type"] == "derived":
            anc = sorted(collect_assumptions(m["id"], set()), key=lambda x: order_index.get(x, 999))
            m["assumption_ancestors"] = anc
            m["depends_on_assumption"] = len(anc) > 0
        else:
            m["assumption_ancestors"] = []
            m["depends_on_assumption"] = False

        # Ensure scenario_values covers all 3 scenarios and compute changed_in_scenario
        sv = dict(m.get("scenario_values") or {})
        base_v = sv.get("基准") or m["current_value"]
        for sk in SCENARIO_KEYS:
            if not sv.get(sk):
                sv[sk] = base_v
        m["scenario_values"] = sv
        m["changed_in_scenario"] = {
            "悲观": _norm_cmp(sv["悲观"]) != _norm_cmp(sv["基准"]),
            "乐观": _norm_cmp(sv["乐观"]) != _norm_cmp(sv["基准"]),
        }
        m.pop("active", None)

    # 4. Compute per-scenario DAG diffs (which direct inputs & recursive assumptions changed vs Base)
    for m in active_metrics:
        diffs: dict[str, dict[str, Any]] = {}
        for sk in ("悲观", "乐观"):
            direct_changed: list[dict[str, Any]] = []
            unchanged_direct: list[str] = []
            for ref in list(m["inputs"]) + list(m["couplings"]):
                pm = by_id[ref["id"]]
                b_val = pm["scenario_values"]["基准"]
                s_val = pm["scenario_values"][sk]
                if pm["changed_in_scenario"].get(sk):
                    direct_changed.append(
                        {
                            "id": pm["id"],
                            "short_name": pm["short_name"],
                            "role": ref.get("role", ""),
                            "node_type": pm["node_type"],
                            "depends_on_assumption": pm["depends_on_assumption"],
                            "base_val": b_val,
                            "sc_val": s_val,
                        }
                    )
                else:
                    unchanged_direct.append(pm["short_name"])

            assump_changed: list[dict[str, Any]] = []
            for aid in m.get("assumption_ancestors") or []:
                am = by_id[aid]
                if am["changed_in_scenario"].get(sk):
                    assump_changed.append(
                        {
                            "id": am["id"],
                            "short_name": am["short_name"],
                            "base_val": am["scenario_values"]["基准"],
                            "sc_val": am["scenario_values"][sk],
                        }
                    )
            diffs[sk] = {
                "direct": direct_changed,
                "assumptions": assump_changed,
                "unchanged_direct": unchanged_direct,
            }
        m["scenario_diffs"] = diffs

    return active_metrics, edges


def build_metrics_ledger(run_dir: Path) -> dict[str, Any]:
    """Build the complete structured financial metrics lookup table & Route A DAG for a run."""
    state: dict[str, Any] = {}
    sp = run_dir / "state.json"
    if sp.exists():
        try:
            state = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    ticker = str(state.get("ticker", "")).upper()
    company = str(state.get("company", ticker))

    facts: dict[str, Any] = {}
    fp = run_dir / "03_facts.json"
    if fp.exists():
        try:
            facts = normalize_facts_payload(json.loads(fp.read_text(encoding="utf-8")))
        except Exception:
            facts = {}

    amap = build_assumptions_provenance(run_dir)
    dr_facts = _extract_discount_rate_facts(run_dir)
    mkt_snap = _extract_market_snapshot(run_dir)
    currency = str(facts.get("currency", "USD"))
    cur = "$" if currency == "USD" else f"{currency} "
    tcur = _tex_cur(currency)

    scenarios = facts.get("scenarios") or {}
    has_facts = bool(scenarios)
    base_key = facts.get("base_scenario_key", "基准")
    sc_map = {
        "悲观": scenarios.get("悲观") or {},
        "基准": scenarios.get(base_key) or {},
        "乐观": scenarios.get("乐观") or {},
    }
    base_sc = sc_map["基准"]
    bridge = facts.get("bridge") or {}
    buy_prices = facts.get("buy_prices") or {}
    yearly = facts.get("base_yearly_rows") or []

    ebit0 = facts.get("ebit0")
    ni0 = facts.get("ni0")
    shares0 = facts.get("shares0")
    price = facts.get("current_price")
    s_val = facts.get("s")
    start_date = facts.get("start_date", "")
    price_date = facts.get("price_date", "")
    s_days = int(round(float(s_val) * 365)) if s_val is not None else 0

    # Option C: Extract nested detail tables for the 3 key leaf nodes
    b0_tables = _extract_section_tables(run_dir / "02_assumptions.md", r"B0|分部增长")
    b0_detail = (
        {
            "title": b0_tables[0]["title"],
            "headers": b0_tables[0]["headers"],
            "rows": b0_tables[0]["rows"],
            "source": "02_assumptions.md §B0",
        }
        if b0_tables
        else None
    )

    norm_tables = _extract_section_tables(run_dir / "01_data.md", r"正常化")
    norm_detail = (
        {
            "title": norm_tables[0]["title"],
            "headers": norm_tables[0]["headers"],
            "rows": norm_tables[0]["rows"],
            "source": "01_data.md §4",
        }
        if norm_tables
        else None
    )

    bridge_tables = _extract_section_tables(run_dir / "01_data.md", r"桥接|估值桥")
    if bridge_tables:
        bridge_detail = {
            "title": bridge_tables[0]["title"],
            "headers": bridge_tables[0]["headers"],
            "rows": bridge_tables[0]["rows"],
            "source": "01_data.md §5",
        }
    elif bridge:
        bridge_detail = {
            "title": "估值桥接明细（USD 百万）",
            "headers": ["桥接项", "金额", "对股权价值影响"],
            "rows": [
                ["有息负债（含融资租赁）", f"{cur}{_fnum(bridge.get('total_debt'), 1)}m", "扣减"],
                ["现金及有价证券", f"{cur}{_fnum(bridge.get('cash_and_marketable'), 1)}m", "加回"],
                ["净负债合计", f"{cur}{_fnum(bridge.get('net_debt_total'), 1)}m", "EV − 净负债"],
                ["非经营资产", f"{cur}{_fnum(bridge.get('non_operating_assets'), 1)}m", "加回"],
                ["合计股权桥接调节", f"{float(bridge.get('equity_adjustment') or 0):+,.1f}m", "EV + 调节 = 财报日股权价值"],
            ],
            "source": "03_facts.json (bridge)",
        }
    else:
        bridge_detail = None

    # Check conditional zero/inapplicable branches
    exog_active = any(
        abs(float(sc.get("exog_growth1") or 0.0)) > 1e-9 or abs(float(sc.get("exog_growth2") or 0.0)) > 1e-9
        for sc in scenarios.values()
        if isinstance(sc, dict)
    )
    cash_int_active = any(
        abs(float(sc.get("cash_interest_rate") or 0.0)) > 1e-9
        for sc in scenarios.values()
        if isinstance(sc, dict)
    )

    def _sc_dict(key: str, fmt_fn=None) -> dict[str, str]:
        if not has_facts:
            return {}
        out: dict[str, str] = {}
        for nm in SCENARIO_KEYS:
            v = sc_map[nm].get(key)
            out[nm] = fmt_fn(v) if (fmt_fn and v is not None) else (str(v) if v is not None else "N/A")
        return out

    def _amap_sc(akey: str, idx: int | None = None) -> dict[str, str]:
        m = amap.get(akey) or {}
        if not m:
            return {}
        if idx is None:
            return {"悲观": m.get("bear", "N/A"), "基准": m.get("base", "N/A"), "乐观": m.get("bull", "N/A")}
        out: dict[str, str] = {}
        for zh, col in (("悲观", "bear"), ("基准", "base"), ("乐观", "bull")):
            parts = _split_pair(m.get(col, ""))
            out[zh] = parts[idx] if idx < len(parts) else (parts[0] if parts else "N/A")
        return out

    def _sc_param(sc_name: str, fact_key: str, amap_key: str | None = None, pair_idx: int | None = None) -> float | None:
        v = sc_map[sc_name].get(fact_key)
        if v is not None:
            return float(v)
        if amap_key:
            col = {"悲观": "bear", "基准": "base", "乐观": "bull"}[sc_name]
            raw_s = (amap.get(amap_key) or {}).get(col, "")
            if pair_idx is not None:
                parts = _split_pair(raw_s)
                if pair_idx < len(parts):
                    return _parse_pct_str(parts[pair_idx])
                if parts:
                    return _parse_pct_str(parts[-1])
            return _parse_pct_str(raw_s)
        return None

    def _uniform_sc_calc(latex: str, text: str) -> dict[str, dict[str, str]]:
        return {sk: {"latex": latex, "text": text, "delta_vs_base": ""} for sk in SCENARIO_KEYS}

    metrics: list[dict[str, Any]] = []

    def add_metric(
        mid: str,
        name: str,
        short_name: str,
        category: str,
        node_type: str,
        layer: int,
        branch: str,
        aliases: list[str],
        definition: str,
        formula: str,
        formula_latex: str,
        current_value: str,
        calculation: str,
        inputs: list[dict[str, str]] | None = None,
        couplings: list[dict[str, str]] | None = None,
        timeline: list[dict[str, str]] | None = None,
        sc_table: dict[str, str] | None = None,
        scenario_values: dict[str, str] | None = None,
        scenario_calculations: dict[str, dict[str, str]] | None = None,
        rationale: str = "",
        source: str = "",
        url: str = "",
        detail_table: dict[str, Any] | None = None,
        active: bool = True,
    ) -> None:
        metrics.append(
            {
                "id": mid,
                "name": name,
                "short_name": short_name,
                "category": category,
                "node_type": node_type,
                "layer": layer,
                "branch": branch,
                "aliases": aliases,
                "definition": definition,
                "formula": formula,
                "formula_latex": formula_latex,
                "current_value": current_value,
                "calculation": calculation,
                "inputs": inputs or [],
                "couplings": couplings or [],
                "timeline": timeline or [],
                "scenarios": sc_table or {},
                "scenario_values": scenario_values or (dict(sc_table) if sc_table else {k: current_value for k in SCENARIO_KEYS}),
                "scenario_calculations": scenario_calculations or _uniform_sc_calc("", calculation),
                "rationale": rationale,
                "source": source,
                "url": url,
                "detail_table": detail_table,
                "active": active,
            }
        )

    # ============================================================
    # Layer 0: 事实底座 (Facts)
    # ============================================================
    ebit_val_str = f"{cur}{_fnum(ebit0, 1)}m" if ebit0 is not None else "见 01_data.md §4"
    ebit_calc_tex = (
        rf"\text{{EBIT}}_0^{{\text{{norm}}}} = {tcur}{_tex_num(ebit0, 1)}\text{{m}} \quad (\text{{财报截止日 }} {_tex_esc(start_date)})"
        if ebit0 is not None
        else ""
    )
    add_metric(
        mid="ebit_norm",
        name="正常化营业利润（Normalized EBIT）",
        short_name="起点正常化 EBIT",
        category="盈利与现金流",
        node_type="fact",
        layer=0,
        branch="core",
        aliases=["TTM正常化EBIT", "正常化EBIT", "正常化营业利润", "营业利润", "EBIT"],
        definition="剔除非经常性一次性项目（如重组、大额罚款或估值型薪酬）后的核心主营经营利润，作为路线 A DCF 的预测起点。",
        formula="正常化 EBIT = 报告 TTM 营业利润 ± 非经常性经营项调整",
        formula_latex=r"\text{EBIT}_0^{\text{norm}} = \text{EBIT}_{\text{TTM}}^{\text{GAAP}} \pm \sum \text{非经常性经营项调整}",
        current_value=ebit_val_str,
        calculation=(
            f"预测起点（{start_date}）TTM 正常化 EBIT = {cur}{_fnum(ebit0, 1)}m"
            if ebit0 is not None
            else "详见 01_data.md §4 正常化表"
        ),
        scenario_calculations=_uniform_sc_calc(ebit_calc_tex, f"预测起点（{start_date}）TTM 正常化 EBIT = {ebit_val_str}"),
        timeline=[
            {"stage": "预测起点 (TTM)", "value": ebit_val_str, "note": "正常化基数"},
            *(
                [{"stage": "第 1 年 (基准)", "value": f"{cur}{_fnum(yearly[0]['ebit'], 1)}m", "note": "前5年增速启动"}]
                if yearly and yearly[0].get("ebit") is not None
                else []
            ),
            *(
                [{"stage": "第 5 年 (基准)", "value": f"{cur}{_fnum(yearly[4]['ebit'], 1)}m", "note": "前5年末"}]
                if len(yearly) >= 5 and yearly[4].get("ebit") is not None
                else []
            ),
            *(
                [{"stage": "第 10 年 (基准)", "value": f"{cur}{_fnum(yearly[9]['ebit'], 1)}m", "note": "预测期末"}]
                if len(yearly) >= 10 and yearly[9].get("ebit") is not None
                else []
            ),
        ],
        source="01_data.md §4 正常化表 → 03_model.py",
        detail_table=norm_detail,
    )

    ni_val_str = f"{cur}{_fnum(ni0, 1)}m" if ni0 is not None else "见 01_data.md §4"
    ni_calc_tex = (
        rf"\begin{{aligned}} \text{{NI}}_0^{{\text{{norm}}}} &= {tcur}{_tex_num(ni0, 1)}\text{{m}} \\ \text{{EPS}}_0^{{\text{{norm}}}} &= \frac{{{tcur}{_tex_num(ni0, 1)}\text{{m}}}}{{{_tex_num(shares0, 1)}\text{{m 股}}}} = {tcur}{_tex_num(ni0 / shares0, 2)}/\text{{股}} \end{{aligned}}"
        if (ni0 is not None and shares0)
        else (rf"\text{{NI}}_0^{{\text{{norm}}}} = {tcur}{_tex_num(ni0, 1)}\text{{m}}" if ni0 is not None else "")
    )
    add_metric(
        mid="ni_pretax_norm",
        name="起点正常化净利润（Normalized Net Income）",
        short_name="起点正常化净利",
        category="盈利与现金流",
        node_type="fact",
        layer=0,
        branch="core",
        aliases=["起点正常化净利润", "正常化净利润", "归属普通股净利润"],
        definition="预测起点的 TTM 正常化归母净利润，剔除一次性税后非经常损益，用作每股收益 EPS 与 PE 估值的盈利基数。",
        formula="正常化净利润 = 报告 TTM 净利润 ± 税后一次性调整项",
        formula_latex=r"\text{NI}_0^{\text{norm}} = \text{NI}_{\text{TTM}}^{\text{GAAP}} \pm \sum \text{税后一次性调整项}",
        current_value=ni_val_str,
        calculation=(
            f"预测起点（{start_date}）TTM 正常化净利润 = {cur}{_fnum(ni0, 1)}m"
            + (f"（对应起点正常化 EPS = {cur}{_fnum(ni0 / shares0, 2)}）" if (ni0 is not None and shares0) else "")
            if ni0 is not None
            else "详见 01_data.md §4 正常化表"
        ),
        scenario_calculations=_uniform_sc_calc(ni_calc_tex, f"预测起点 TTM 正常化净利润 = {ni_val_str}"),
        source="01_data.md §4 正常化表 → 03_model.py",
        detail_table=norm_detail,
    )

    pretax0 = facts.get("pretax0")
    if pretax0 is None and ni0 is not None:
        base_tax_f = _sc_param("基准", "tax_rate", "tax_rate")
        if base_tax_f is not None and 0.0 < float(base_tax_f) < 0.8:
            pretax0 = float(ni0) / (1.0 - float(base_tax_f))
    ebt_val_str = f"{cur}{_fnum(pretax0, 1)}m" if pretax0 is not None else "见 01_data.md §4"
    ebt_ps = (float(pretax0) / float(shares0)) if (pretax0 is not None and shares0) else None
    ebt_calc_tex = (
        rf"\begin{{aligned}} \text{{EBT}}_0 &= {tcur}{_tex_num(pretax0, 1)}\text{{m}} \\ \text{{每股税前利润}} &= \frac{{{tcur}{_tex_num(pretax0, 1)}\text{{m}}}}{{{_tex_num(shares0, 1)}\text{{m 股}}}} = {tcur}{_tex_num(ebt_ps, 2)}/\text{{股}} \end{{aligned}}"
        if (pretax0 is not None and ebt_ps is not None)
        else (rf"\text{{EBT}}_0 = {tcur}{_tex_num(pretax0, 1)}\text{{m}}" if pretax0 is not None else "")
    )
    add_metric(
        mid="ebt_norm",
        name="起点税前利润（Pre-tax Income, EBT₀）",
        short_name="起点税前利润 EBT₀",
        category="盈利与现金流",
        node_type="fact",
        layer=0,
        branch="aux",
        aliases=["起点税前利润", "正常化税前利润", "税前利润", "每股税前利润", "EBT"],
        definition="预测起点的正常化税前利润（扣除利息费用后、缴纳所得税前），是股权债券法对比税前 AAA 公司债收益率的直接分子基数。",
        formula="每股税前利润 = 正常化税前利润 (EBT₀) ÷ 稀释股数",
        formula_latex=r"\text{EBT}_0^{\text{norm}} = \text{EBT}_{\text{TTM}}^{\text{GAAP}} \pm \sum \text{税前一次性调整项}",
        current_value=ebt_val_str,
        calculation=(
            f"预测起点（{start_date}）正常化税前利润 = {cur}{_fnum(pretax0, 1)}m"
            + (f"（折合每股税前利润 {cur}{_fnum(ebt_ps, 2)}/股）" if ebt_ps is not None else "")
            if pretax0 is not None
            else "详见 01_data.md §4 正常化表"
        ),
        scenario_calculations=_uniform_sc_calc(ebt_calc_tex, f"预测起点正常化税前利润 = {ebt_val_str}"),
        source="01_data.md §4 正常化表 → 03_model.py",
        detail_table=norm_detail,
    )

    sh_val_str = f"{_fnum(shares0, 1)}m 股" if shares0 is not None else "见 01_data.md §5"
    add_metric(
        mid="shares0",
        name="期初稀释股数（Diluted Shares）",
        short_name="期初稀释股数",
        category="折现率与桥接",
        node_type="fact",
        layer=0,
        branch="core",
        aliases=["期初稀释股数", "稀释股数", "期初股本"],
        definition="最新财报披露的加权平均稀释股数，用于将估值日总股权价值换算为每股内在价值，并作为未来 10 年回购/稀释路径的起始股本。",
        formula="每股内在价值 = 估值日股权价值 ÷ 期初稀释股数",
        formula_latex=r"N_0 = \text{最新财报期加权稀释股数},\quad V_{\text{per share}} = \frac{E_{\text{val}}}{N_0}",
        current_value=sh_val_str,
        calculation=(
            f"期初稀释股数 = {_fnum(shares0, 1)} 百万股（财报截止日 {start_date}）"
            if shares0 is not None
            else "详见 01_data.md §5 估值桥接表"
        ),
        scenario_calculations=_uniform_sc_calc(
            rf"N_0 = {_tex_num(shares0, 1)}\text{{m 股}} \quad (\text{{截止 }} {_tex_esc(start_date)})" if shares0 is not None else "",
            f"期初稀释股数 = {sh_val_str}",
        ),
        source="01_data.md §5 估值桥接表",
    )

    px_val_str = f"{cur}{_fnum(price, 2)}" if price is not None else "见 01_market.md"
    add_metric(
        mid="current_price",
        name="当前股价（Market Price）",
        short_name="当前股价",
        category="增长与估值防线",
        node_type="fact",
        layer=0,
        branch="core",
        aliases=["当前股价", "最新股价", "现价"],
        definition="估值基准日对应最近有效交易日的市场收盘价；阶段 1C/1D/2 物理隔离该数值，仅在阶段 3 估值模型与阶段 4 报告中引入比较。",
        formula="来自 01_market.md 交易日收盘价快照",
        formula_latex=r"P_0 = \text{估值日最近有效交易日收盘价}",
        current_value=px_val_str,
        calculation=(
            f"估值日（{price_date}）收盘价 = {cur}{_fnum(price, 2)}（严禁流入阶段 2 盲测假设）"
            if price is not None
            else "详见 01_market.md"
        ),
        scenario_calculations=_uniform_sc_calc(
            rf"P_0 = {tcur}{_tex_num(price, 2)}/\text{{股}} \quad (\text{{交易日 }} {_tex_esc(price_date)})" if price is not None else "",
            f"估值日收盘价 = {px_val_str}",
        ),
        source="01_market.md · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    nd = bridge.get("net_debt_total")
    non_op = bridge.get("non_operating_assets")
    td = bridge.get("total_debt")
    cash = bridge.get("cash_and_marketable")
    eq_adj = bridge.get("equity_adjustment")
    nd_val_str = (
        f"{cur}{_fnum(nd, 1)}m" + ("（净现金）" if float(nd) < 0 else "")
        if nd is not None
        else "见 01_data.md §5"
    )
    nd_tex = (
        rf"\begin{{aligned}} \text{{净负债}} &= \text{{有息债务}} - \text{{现金及有价证券}} = {_tex_num(td, 1)} - {_tex_num(cash, 1)} = {tcur}{_tex_num(nd, 1)}\text{{m}} \\ \text{{股权桥接净调节}} &= -\text{{净负债}} + \text{{非经营资产}} = -({_tex_num(nd, 1)}) + {_tex_num(non_op, 1)} = {'+' if float(eq_adj or 0) >= 0 else ''}{_tex_num(eq_adj, 1)}\text{{m}} \end{{aligned}}"
        if nd is not None
        else ""
    )
    add_metric(
        mid="net_debt",
        name="净负债 / 净现金与估值桥接",
        short_name="净负债与桥接",
        category="折现率与桥接",
        node_type="fact",
        layer=0,
        branch="dcf",
        aliases=["净负债", "净现金", "桥接", "估值桥接"],
        definition="从企业价值（EV）换算到归属普通股股东的股权价值时，需要扣除的债权类索取权并加回现金与非经营资产。",
        formula="净负债 = 有息债务(含融资租赁) + 优先股 + 少数股东权益 − 现金及有价证券；股权价值 = EV − 净负债 + 非经营资产",
        formula_latex=r"\begin{aligned} \text{净负债} &= \text{有息债务} + \text{优先股} + \text{少数股东权益} - \text{现金及短投} \\ \text{股权桥接净调节} &= -\text{净负债} + \text{非经营资产} \end{aligned}",
        current_value=nd_val_str,
        calculation=(
            f"总有息债务 {_fnum(td, 1)}m − 现金及有价证券 {_fnum(cash, 1)}m"
            f" → 净负债 = {_fnum(nd, 1)}m；另加非经营资产 {_fnum(non_op, 1)}m，合计股权桥接调节 = {float(eq_adj or 0):+,.1f}m。"
            if nd is not None
            else "详见 01_data.md §5 估值桥接表"
        ),
        scenario_calculations=_uniform_sc_calc(nd_tex, f"净负债 = {nd_val_str}"),
        source=f"01_data.md §5 估值桥接表（{start_date or '最新财报日'}）→ 03_model.py",
        detail_table=bridge_detail,
    )

    wk_m = amap.get("wacc_ke") or {}
    rf_info = dr_facts.get("rf") or {}
    erp_info = dr_facts.get("erp") or {}
    beta_info = dr_facts.get("beta") or {}
    aaa_info = dr_facts.get("aaa") or {}

    rf_str = rf_info.get("value") or "见 01_data.md §7"
    add_metric(
        mid="rf",
        name="无风险利率（Rf / 10Y 美国国债）",
        short_name="无风险利率 Rf",
        category="折现率与桥接",
        node_type="fact",
        layer=0,
        branch="dcf",
        aliases=["无风险利率", "10Y国债", "10年期美债", "Rf"],
        definition="与现金流同币种的 10 年期国债收益率，是 CAPM 股权资本成本的基准底座，也是永续增长率 g 的严格上限。",
        formula="Rf = FRED 10-Year Treasury Constant Maturity Rate (DGS10)",
        formula_latex=r"R_f = \text{FRED DGS10（10 年期美国国债到期收益率）}",
        current_value=rf_str,
        calculation=f"FRED DGS10 观测值 = {rf_str}（{rf_info.get('source') or 'FRED DGS10'}）",
        scenario_calculations=_uniform_sc_calc(rf"R_f = \text{{{_tex_esc(rf_str)}}}", f"FRED DGS10 观测值 = {rf_str}"),
        source="Federal Reserve Economic Data (FRED: DGS10)",
        url="https://fred.stlouisfed.org/series/DGS10",
    )

    erp_str = erp_info.get("value") or "见 01_data.md §7"
    add_metric(
        mid="erp",
        name="股权风险溢价（Implied ERP）",
        short_name="隐含 ERP",
        category="折现率与桥接",
        node_type="fact",
        layer=0,
        branch="dcf",
        aliases=["股权风险溢价", "隐含ERP", "ERP"],
        definition="投资者要求股票市场整体高出无风险国债的长期超额回报率，采用纽约大学 Damodaran 教授每月更新的美股隐含 ERP。",
        formula="ERP = NYU Stern Damodaran US Implied Equity Risk Premium",
        formula_latex=r"\text{ERP} = \text{NYU Stern Damodaran 美股隐含股权风险溢价}",
        current_value=erp_str,
        calculation=f"Damodaran 美国隐含 ERP = {erp_str}（用于 CAPM: Ke = Rf + Beta_adj × ERP）",
        scenario_calculations=_uniform_sc_calc(rf"\text{{ERP}} = \text{{{_tex_esc(erp_str)}}}", f"Damodaran 美国隐含 ERP = {erp_str}"),
        source="Prof. Aswath Damodaran (NYU Stern)",
        url="https://pages.stern.nyu.edu/~adamodar/",
    )

    beta_str = beta_info.get("value") or "见 01_data.md §7"
    raw_beta_m = re.search(r"(\d+\.\d+)", beta_str)
    beta_tex = ""
    if raw_beta_m:
        rb = float(raw_beta_m.group(1))
        blume_b = 0.67 * rb + 0.33
        beta_tex = rf"\beta_{{\text{{adj}}}} = 0.67 \times {rb:.3f} + 0.33 \times 1.0 = {blume_b:.3f}"
    add_metric(
        mid="beta",
        name="Beta 系数（Blume 平滑）",
        short_name="Beta 系数",
        category="折现率与桥接",
        node_type="fact",
        layer=0,
        branch="dcf",
        aliases=["Blume平滑Beta", "Beta_adj", "Beta"],
        definition="衡量股票相对大盘的系统性波动风险；为避免单一历史样本偏差，采用机构标准的 Blume 平滑向 1.0 回归。",
        formula="Beta_adj = 0.67 × 原始 Beta + 0.33 × 1.0（并对照同业 Beta 中位数）",
        formula_latex=r"\beta_{\text{adj}} = 0.67 \times \beta_{\text{raw}} + 0.33 \times 1.0",
        current_value=beta_str,
        calculation=f"原始 Beta = {beta_str}；{wk_m.get('rationale', '经 Blume 平滑后代入 CAPM')}",
        scenario_calculations=_uniform_sc_calc(beta_tex, f"原始 Beta = {beta_str}"),
        source="01_data.md §7 · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    aaa_str = aaa_info.get("value") or "见 01_data.md §7"
    add_metric(
        mid="aaa_yield",
        name="长期优质公司债收益率（AAA）",
        short_name="AAA 公司债收益率",
        category="折现率与桥接",
        node_type="fact",
        layer=0,
        branch="aux",
        aliases=["AAA公司债收益率", "AAA债收益率", "优质公司债收益率", "Aaa收益率"],
        definition="投资级最高信用等级长期企业债的到期收益率，用作股权债券法比较基准与 WACC 合理性下限核对。",
        formula="来自 FRED ICE BofA US Corporate AAA Effective Yield / Moody's Aaa",
        formula_latex=r"y_{\text{AAA}} = \text{FRED 长期 AAA 优质公司债有效收益率}",
        current_value=aaa_str,
        calculation=f"观测值 = {aaa_str}（{aaa_info.get('source') or 'FRED AAA'}）",
        scenario_calculations=_uniform_sc_calc(rf"y_{{\text{{AAA}}}} = \text{{{_tex_esc(aaa_str)}}}", f"观测值 = {aaa_str}"),
        source="Federal Reserve Economic Data (FRED: BAMLC0A1CAAAEY)",
        url="https://fred.stlouisfed.org/series/BAMLC0A1CAAAEY",
    )

    # ============================================================
    # Layer 0: 主观假设 (Assumptions)
    # ============================================================
    eg_m = amap.get("ebit_growth") or {}
    eg_sc_vals: dict[str, str] = {}
    eg_sc_calcs: dict[str, dict[str, str]] = {}
    g1_base = _sc_param("基准", "g1", "ebit_growth", 0)
    g2_base = _sc_param("基准", "g2", "ebit_growth", 1)
    for sk in SCENARIO_KEYS:
        g1 = _sc_param(sk, "g1", "ebit_growth", 0)
        g2 = _sc_param(sk, "g2", "ebit_growth", 1)
        if g1 is not None and g2 is not None:
            eg_sc_vals[sk] = f"{_fpct(g1, 1)} / {_fpct(g2, 1)}"
            delta_s = ""
            if sk != "基准" and g1_base is not None and g2_base is not None:
                delta_s = f"前5年 {(g1 - g1_base) * 100:+.1f}pct ｜ 后5年 {(g2 - g2_base) * 100:+.1f}pct"
            eg_sc_calcs[sk] = {
                "latex": rf"\begin{{aligned}} g_{{1\text{{-}}5}}^{{(\text{{{sk}}})}} &= {_tex_pct(g1, 1)},\quad g_{{6\text{{-}}10}}^{{(\text{{{sk}}})}} = {_tex_pct(g2, 1)} \\ \text{{10年累计扩张倍数}} &= (1+{_tex_pct(g1, 1)})^5 (1+{_tex_pct(g2, 1)})^5 = {((1 + g1) ** 5 * (1 + g2) ** 5):.2f}\text{{x}} \end{{aligned}}",
                "text": f"{sk}情景：前 5 年 EBIT 年增 {_fpct(g1, 1)}，后 5 年年增 {_fpct(g2, 1)}",
                "delta_vs_base": delta_s,
            }
        else:
            raw_v = _amap_sc("ebit_growth").get(sk) or eg_m.get("base", "见 02_assumptions.md")
            eg_sc_vals[sk] = raw_v
            eg_sc_calcs[sk] = {"latex": rf"g_{{1\text{{-}}5 / 6\text{{-}}10}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景：{raw_v}", "delta_vs_base": ""}

    eg_base_parts = _split_pair(eg_sc_vals["基准"])
    gt_b = base_sc.get("g_term")

    add_metric(
        mid="ebit_growth",
        name="前/后 5 年营业利润（EBIT）增长率",
        short_name="前/后5年 EBIT 增长",
        category="增长与估值防线",
        node_type="assumption",
        layer=0,
        branch="core",
        aliases=["前/后5年EBIT增长", "前/后5年营业利润增长", "前五年EBIT增长", "前5年增长", "前五年增长", "后5年增长", "后五年增长", "EBIT增长"],
        definition="驱动未来 10 年现金流扩张的核心引擎；多元业务由 B0 分部加总表自下而上反推，并通过「增长 ≈ 再投资率×ROIIC + 非再投资增长」交叉验证。",
        formula="前 5 年整体 EBIT 增速 = (第 5 年分部合并 EBIT ÷ 起点正常化 EBIT)^(1/5) − 1",
        formula_latex=r"g_{1\text{-}5} = \left(\frac{\text{EBIT}_5^{\text{分部合并}}}{\text{EBIT}_0^{\text{norm}}}\right)^{1/5} - 1 \approx \text{RI} \times \text{ROIIC} + g_{\text{exog}}",
        current_value=eg_sc_vals["基准"],
        calculation=(
            f"基准前/后 5 年 = {eg_sc_vals['基准']}。"
            + (f"\nB0 分部加总：{eg_m['b0_summary']}" if eg_m.get("b0_summary") else "")
        ),
        timeline=[
            {"stage": "历史参考", "value": eg_m.get("historical", "见 01_data"), "note": "历史复合增速"},
            {"stage": "前 5 年 (基准)", "value": eg_base_parts[0] if eg_base_parts else "—", "note": "B0 分部加总锚定"},
            {"stage": "后 5 年 (基准)", "value": eg_base_parts[1] if len(eg_base_parts) > 1 else "—", "note": "向成熟期收敛"},
            {"stage": "永续期 (第11年+)", "value": _fpct(gt_b, 2) if gt_b is not None else "见永续 g", "note": "长期名义永续增速"},
        ],
        sc_table=eg_sc_vals,
        scenario_values=eg_sc_vals,
        scenario_calculations=eg_sc_calcs,
        rationale=eg_m.get("rationale", ""),
        source="02_assumptions.md §B0 分部汇总 & §B 参数表",
        detail_table=b0_detail,
    )

    exog_sc_vals = {
        sk: f"{_fpct(sc_map[sk].get('exog_growth1'), 1)} / {_fpct(sc_map[sk].get('exog_growth2'), 1)}"
        for sk in SCENARIO_KEYS
    }
    exog_sc_calcs = {
        sk: {
            "latex": rf"g_{{\text{{exog}},\,1\text{{-}}5}}^{{(\text{{{sk}}})}} = {_tex_pct(sc_map[sk].get('exog_growth1'), 1)},\quad g_{{\text{{exog}},\,6\text{{-}}10}}^{{(\text{{{sk}}})}} = {_tex_pct(sc_map[sk].get('exog_growth2'), 1)}",
            "text": f"{sk}情景前/后 5 年非再投资增长率 = {exog_sc_vals[sk]}",
            "delta_vs_base": "" if sk == "基准" else (
                "与基准持平"
                if _norm_cmp(exog_sc_vals[sk]) == _norm_cmp(exog_sc_vals["基准"])
                else f"基准 {exog_sc_vals['基准']} → {exog_sc_vals[sk]}"
            ),
        }
        for sk in SCENARIO_KEYS
    }
    add_metric(
        mid="exog_growth",
        name="非再投资增长率（提价/加盟驱动）",
        short_name="非再投资增长率",
        category="增长与估值防线",
        node_type="assumption",
        layer=0,
        branch="core",
        aliases=["非再投资增长率", "外生增长率", "提价增长"],
        definition="无需追加资本开支即可实现的经营利润增长（如特许加盟抽成、纯提价权与经营杠杆），用于解释高增长与低再投资率并存的现象。",
        formula="EBIT 增长率 = 再投资率 × ROIIC + 非再投资增长率",
        formula_latex=r"g_{\text{EBIT}} = \text{RI} \times \text{ROIIC} + g_{\text{exog}}",
        current_value=exog_sc_vals["基准"] if exog_active else "0%",
        calculation=f"基准前/后 5 年非再投资增长率 = {exog_sc_vals['基准']}",
        sc_table=exog_sc_vals if has_facts else {},
        scenario_values=exog_sc_vals,
        scenario_calculations=exog_sc_calcs,
        source="02_assumptions.md §B → 03_model.py",
        active=exog_active,
    )

    tax_m = amap.get("tax_rate") or {}
    tax_sc_vals: dict[str, str] = {}
    tax_sc_calcs: dict[str, dict[str, str]] = {}
    tax_base = _sc_param("基准", "tax_rate", "tax_rate")
    for sk in SCENARIO_KEYS:
        tv = _sc_param(sk, "tax_rate", "tax_rate")
        if tv is not None:
            tax_sc_vals[sk] = _fpct(tv, 1)
            tax_sc_calcs[sk] = {
                "latex": rf"\tau^{{(\text{{{sk}}})}} = {_tex_pct(tv, 1)},\quad 1 - \tau = {_tex_pct(1.0 - tv, 1)}",
                "text": f"{sk}情景有效税率 = {_fpct(tv, 1)}（税后留存系数 {100 - tv * 100:.1f}%）",
                "delta_vs_base": "" if sk == "基准" else _delta_label(tv, tax_base, "pct_pt"),
            }
        else:
            raw_v = _amap_sc("tax_rate").get(sk) or tax_m.get("base", "见 02_assumptions.md")
            tax_sc_vals[sk] = raw_v
            tax_sc_calcs[sk] = {"latex": rf"\tau^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景有效税率 = {raw_v}", "delta_vs_base": ""}

    add_metric(
        mid="tax_rate",
        name="有效税率（Effective Tax Rate）",
        short_name="有效税率",
        category="盈利与现金流",
        node_type="assumption",
        layer=0,
        branch="core",
        aliases=["有效税率", "税率"],
        definition="企业所得税费用占税前利润的实际比例，用于计算税后营业利润 NOPAT、税后债务成本与预测净利润。",
        formula="有效税率 = 所得税费用 ÷ 税前利润",
        formula_latex=r"\tau = \frac{\text{所得税费用}}{\text{税前利润 (EBT)}}",
        current_value=tax_sc_vals["基准"],
        calculation=f"历史参考：{tax_m.get('historical', '见01_data')}；基准假设 = {tax_sc_vals['基准']}",
        sc_table=tax_sc_vals,
        scenario_values=tax_sc_vals,
        scenario_calculations=tax_sc_calcs,
        rationale=tax_m.get("rationale", ""),
        source="01_data.md §3 & 02_assumptions.md §B",
    )

    reinv_m = amap.get("reinv") or {}
    reinv_sc_vals: dict[str, str] = {}
    reinv_sc_calcs: dict[str, dict[str, str]] = {}
    ri1_base = _sc_param("基准", "ri1", "reinv", 0)
    ri2_base = _sc_param("基准", "ri2", "reinv", 1)
    for sk in SCENARIO_KEYS:
        r1 = _sc_param(sk, "ri1", "reinv", 0)
        r2 = _sc_param(sk, "ri2", "reinv", 1)
        if r1 is not None and r2 is not None:
            reinv_sc_vals[sk] = f"{_fpct(r1, 1)} / {_fpct(r2, 1)}"
            delta_s = ""
            if sk != "基准" and ri1_base is not None and ri2_base is not None:
                delta_s = f"前5年 {(r1 - ri1_base) * 100:+.1f}pct ｜ 后5年 {(r2 - ri2_base) * 100:+.1f}pct"
            reinv_sc_calcs[sk] = {
                "latex": rf"\begin{{aligned}} \text{{RI}}_{{1\text{{-}}5}}^{{(\text{{{sk}}})}} &= {_tex_pct(r1, 1)} \implies \text{{现金转化率 }} 1-\text{{RI}} = {_tex_pct(1.0 - r1, 1)} \\ \text{{RI}}_{{6\text{{-}}10}}^{{(\text{{{sk}}})}} &= {_tex_pct(r2, 1)} \implies \text{{现金转化率 }} 1-\text{{RI}} = {_tex_pct(1.0 - r2, 1)} \end{{aligned}}",
                "text": f"{sk}情景前/后 5 年再投资率 = {_fpct(r1, 1)} / {_fpct(r2, 1)}",
                "delta_vs_base": delta_s,
            }
        else:
            raw_v = _amap_sc("reinv").get(sk) or reinv_m.get("base", "见 02_assumptions.md")
            reinv_sc_vals[sk] = raw_v
            reinv_sc_calcs[sk] = {"latex": rf"\text{{RI}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景再投资率 = {raw_v}", "delta_vs_base": ""}

    roiic_m = amap.get("roiic") or {}
    roiic_sc_vals: dict[str, str] = {}
    roiic_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in ("基准", "悲观", "乐观"):
        ro1 = _sc_param(sk, "roiic1", "roiic", 0)
        ro2 = _sc_param(sk, "roiic2", "roiic", 1)
        rot = _sc_param(sk, "roiic_term", "roiic", 2)
        if ro1 is not None and ro2 is not None and rot is not None:
            roiic_sc_vals[sk] = f"{_fpct(ro1, 0)} / {_fpct(ro2, 0)} / {_fpct(rot, 0)}"
            roiic_sc_calcs[sk] = {
                "latex": rf"\text{{ROIIC}}_{{1\text{{-}}5}} = {_tex_pct(ro1, 1)},\quad \text{{ROIIC}}_{{6\text{{-}}10}} = {_tex_pct(ro2, 1)},\quad \text{{ROIIC}}_\infty = {_tex_pct(rot, 1)}",
                "text": f"{sk}情景前5年/后5年/永续 ROIIC = {roiic_sc_vals[sk]}",
                "delta_vs_base": "" if sk == "基准" else (
                    "与基准持平" if _norm_cmp(roiic_sc_vals[sk]) == _norm_cmp(roiic_sc_vals["基准"]) else f"基准 {roiic_sc_vals['基准']} → {roiic_sc_vals[sk]}"
                ),
            }
        else:
            raw_v = _amap_sc("roiic").get(sk) or roiic_m.get("base", "见 02_assumptions.md")
            roiic_sc_vals[sk] = raw_v
            roiic_sc_calcs[sk] = {"latex": rf"\text{{ROIIC}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景 ROIIC = {raw_v}", "delta_vs_base": ""}

    # Compute terminal reinvestment per scenario
    ri_term_sc_vals: dict[str, str] = {}
    ri_term_sc_calcs: dict[str, dict[str, str]] = {}
    ri_term_base_f: float | None = None
    for sk in SCENARIO_KEYS:
        gt_v = _sc_param(sk, "g_term", "g_term")
        rot_v = _sc_param(sk, "roiic_term", "roiic", 2)
        rt_v = sc_map[sk].get("ri_term")
        if rt_v is None and gt_v is not None and rot_v is not None and rot_v > 0:
            rt_v = gt_v / rot_v
        if sk == "基准":
            ri_term_base_f = float(rt_v) if rt_v is not None else None
        if rt_v is not None:
            ri_term_sc_vals[sk] = _fpct(rt_v, 1)
            ri_term_sc_calcs[sk] = {
                "latex": rf"\begin{{aligned}} \text{{RI}}_\infty^{{(\text{{{sk}}})}} &= \frac{{g}}{{\text{{ROIIC}}_\infty}} = \frac{{{_tex_pct(gt_v, 2)}}}{{{_tex_pct(rot_v, 1)}}} = {_tex_pct(rt_v, 1)} \\ \text{{永续自由现金转化率}} &= 1 - \text{{RI}}_\infty = {_tex_pct(1.0 - float(rt_v), 1)} \end{{aligned}}",
                "text": f"{sk}情景永续再投资率 = {_fpct(gt_v, 2)} ÷ {_fpct(rot_v, 1)} = {_fpct(rt_v, 1)}",
                "delta_vs_base": "",
            }
        else:
            ri_term_sc_vals[sk] = "待阶段 3 计算" if not has_facts else "g ÷ 永续ROIIC"
            ri_term_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}
    for sk in ("悲观", "乐观"):
        rt_v = sc_map[sk].get("ri_term")
        if rt_v is None:
            gt_v = _sc_param(sk, "g_term", "g_term")
            rot_v = _sc_param(sk, "roiic_term", "roiic", 2)
            rt_v = (gt_v / rot_v) if (gt_v is not None and rot_v) else None
        if rt_v is not None and ri_term_base_f is not None:
            ri_term_sc_calcs[sk]["delta_vs_base"] = _delta_label(rt_v, ri_term_base_f, "pct_pt")

    reinv_base_parts = _split_pair(reinv_sc_vals["基准"])
    add_metric(
        mid="reinvestment_rate",
        name="再投资率（Reinvestment Rate）",
        short_name="前/后5年再投资率",
        category="盈利与现金流",
        node_type="assumption",
        layer=0,
        branch="dcf",
        aliases=["前/后5年再投资率", "前/后五年再投资率", "再投资率", "净再投资"],
        definition="企业为支撑未来增长，把税后营业利润（NOPAT）重新投入资本开支与营运资金的比例；其余 (1 − 再投资率) 转化为自由现金流 FCFF。",
        formula="再投资率 = 净再投资 ÷ NOPAT = (CapEx − 折旧摊销 + 营运资金变动) ÷ NOPAT",
        formula_latex=r"\text{RI} = \frac{\text{净再投资}}{\text{NOPAT}} = \frac{\text{CapEx} - \text{D\&A} + \Delta\text{NWC}}{\text{NOPAT}}",
        current_value=reinv_sc_vals["基准"],
        calculation=f"历史参考：{reinv_m.get('historical', '见01_data')}；基准前/后 5 年 = {reinv_sc_vals['基准']}；永续期 = {ri_term_sc_vals['基准']}",
        timeline=[
            {"stage": "历史参考", "value": reinv_m.get("historical", "见 01_data"), "note": "含周期/AI CapEx 波动"},
            {"stage": "前 5 年 (基准)", "value": reinv_base_parts[0] if reinv_base_parts else "—", "note": "扩产/成长期投入"},
            {"stage": "后 5 年 (基准)", "value": reinv_base_parts[1] if len(reinv_base_parts) > 1 else "—", "note": "投入强度收敛"},
            {"stage": "永续期 (第11年+)", "value": ri_term_sc_vals["基准"], "note": "由 g ÷ 永续ROIIC 确定"},
        ],
        sc_table=reinv_sc_vals,
        scenario_values=reinv_sc_vals,
        scenario_calculations=reinv_sc_calcs,
        rationale=reinv_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    roiic_base_parts = _split_pair(roiic_sc_vals["基准"])
    add_metric(
        mid="roiic",
        name="增量资本回报率（ROIIC / ROIC）",
        short_name="增量 ROIIC",
        category="盈利与现金流",
        node_type="assumption",
        layer=0,
        branch="dcf",
        aliases=["永续ROIIC", "前/后5年ROIIC", "增量ROIIC", "ROIIC", "ROIC"],
        definition="每新增投入 1 元净资本能带来多少新增税后营业利润（NOPAT）；决定企业增长是否真正创造超额价值（ROIIC > WACC 才创造价值）。",
        formula="ROIIC = 新增 NOPAT ÷ 新增投入资本；历史 ROIC = NOPAT ÷ 平均投入资本",
        formula_latex=r"\text{ROIIC} = \frac{\Delta \text{NOPAT}}{\Delta \text{投入资本}},\quad \text{ROIC} = \frac{\text{NOPAT}}{\text{平均投入资本}}",
        current_value=roiic_sc_vals["基准"],
        calculation=f"历史参考：{roiic_m.get('historical', '见01_data')}；基准前5年/后5年/永续 = {roiic_sc_vals['基准']}",
        timeline=[
            {"stage": "历史 ROIC", "value": roiic_m.get("historical", "见 01_data"), "note": "法定财报回溯"},
            {"stage": "前 5 年 ROIIC", "value": roiic_base_parts[0] if roiic_base_parts else "—", "note": "近期增量资本回报"},
            {"stage": "后 5 年 ROIIC", "value": roiic_base_parts[1] if len(roiic_base_parts) > 1 else "—", "note": "竞争逐步收敛"},
            {"stage": "永续期 ROIIC", "value": roiic_base_parts[2] if len(roiic_base_parts) > 2 else (roiic_base_parts[-1] if roiic_base_parts else "—"), "note": "由护城河强度锚定"},
        ],
        sc_table=roiic_sc_vals,
        scenario_values=roiic_sc_vals,
        scenario_calculations=roiic_sc_calcs,
        rationale=roiic_m.get("rationale", ""),
        source="01_data.md §3 & 02_assumptions.md §B",
    )

    gt_m = amap.get("g_term") or {}
    gt_sc_vals: dict[str, str] = {}
    gt_sc_calcs: dict[str, dict[str, str]] = {}
    gt_base_f = _sc_param("基准", "g_term", "g_term")
    for sk in SCENARIO_KEYS:
        gv = _sc_param(sk, "g_term", "g_term")
        wv = sc_map[sk].get("wacc")
        if gv is not None:
            gt_sc_vals[sk] = _fpct(gv, 2)
            gt_sc_calcs[sk] = {
                "latex": (
                    rf"g^{{(\text{{{sk}}})}} = {_tex_pct(gv, 2)} < \text{{WACC}} = {_tex_pct(wv, 2)} \quad (\text{{差额 }} \text{{WACC}} - g = {_tex_pct(float(wv) - gv, 2)})"
                    if wv is not None
                    else rf"g^{{(\text{{{sk}}})}} = {_tex_pct(gv, 2)}"
                ),
                "text": f"{sk}情景永续增长率 g = {_fpct(gv, 2)}",
                "delta_vs_base": "" if sk == "基准" else _delta_label(gv, gt_base_f, "pct_pt"),
            }
        else:
            raw_v = _amap_sc("g_term").get(sk) or gt_m.get("base", "见 02_assumptions.md")
            gt_sc_vals[sk] = raw_v
            gt_sc_calcs[sk] = {"latex": rf"g^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景永续 g = {raw_v}", "delta_vs_base": ""}

    add_metric(
        mid="g_term",
        name="永续增长率（Perpetual Growth Rate, g）",
        short_name="永续增长率 g",
        category="增长与估值防线",
        node_type="assumption",
        layer=0,
        branch="dcf",
        aliases=["永续增长率", "永续增长", "永续g"],
        definition="第 11 年及以后公司进入永续稳态的长期名义年化增长率；严格低于同币种无风险利率 Rf 和折现率 WACC。",
        formula="高名义利率环境（Rf ≥ 4.5%）下，强护城河龙头基准锚定在 Rf − 1.0% ~ 1.5%",
        formula_latex=r"g < R_f \quad \text{且} \quad g < \text{WACC}",
        current_value=gt_sc_vals["基准"],
        calculation=f"基准永续 g = {gt_sc_vals['基准']}（严格 < WACC {_fpct(base_sc.get('wacc'), 2)}）" if has_facts else f"阶段 2 基准假设 = {gt_sc_vals['基准']}",
        sc_table=gt_sc_vals,
        scenario_values=gt_sc_vals,
        scenario_calculations=gt_sc_calcs,
        rationale=gt_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    dr_m = amap.get("debt_rate") or {}
    dr_sc_vals: dict[str, str] = {}
    dr_sc_calcs: dict[str, dict[str, str]] = {}
    dr_base_f = _sc_param("基准", "marginal_debt_rate", "debt_rate")
    for sk in SCENARIO_KEYS:
        dv = _sc_param(sk, "marginal_debt_rate", "debt_rate")
        tv = _sc_param(sk, "tax_rate", "tax_rate")
        if dv is not None:
            dr_sc_vals[sk] = _fpct(dv, 2)
            kd_at = dv * (1.0 - tv) if tv is not None else None
            dr_sc_calcs[sk] = {
                "latex": (
                    rf"K_d = {_tex_pct(dv, 2)},\quad K_{{d,\text{{税后}}}} = {_tex_pct(dv, 2)} \times (1 - {_tex_pct(tv, 1)}) = {_tex_pct(kd_at, 2)}"
                    if kd_at is not None
                    else rf"K_d^{{(\text{{{sk}}})}} = {_tex_pct(dv, 2)}"
                ),
                "text": f"{sk}情景债务利率 = {_fpct(dv, 2)}" + (f"，税后债务成本 = {_fpct(kd_at, 2)}" if kd_at is not None else ""),
                "delta_vs_base": "" if sk == "基准" else _delta_label(dv, dr_base_f, "pct_pt"),
            }
        else:
            raw_v = _amap_sc("debt_rate").get(sk) or dr_m.get("base", "见 02_assumptions.md")
            dr_sc_vals[sk] = raw_v
            dr_sc_calcs[sk] = {"latex": rf"K_d^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景债务利率 = {raw_v}", "delta_vs_base": ""}

    add_metric(
        mid="debt_rate",
        name="债务利率（存量 / 边际再融资利率）",
        short_name="债务利率",
        category="折现率与桥接",
        node_type="assumption",
        layer=0,
        branch="dcf",
        aliases=["债务利率", "边际债务利率", "存量债利率", "税后债务成本"],
        definition="公司长期有息债务的税前利息成本；既用于计算 WACC 的税后债务成本，也用于股东回报模型的年度利息支出（存量→新增按 5 年过渡）。",
        formula="税后债务成本 Kd_after_tax = 税前债务利率 × (1 − 有效税率)",
        formula_latex=r"K_{d,\text{税后}} = K_d \times (1 - \tau)",
        current_value=dr_sc_vals["基准"],
        calculation=f"历史参考：{dr_m.get('historical', '见01_data')}；基准假设 = {dr_sc_vals['基准']}",
        sc_table=dr_sc_vals,
        scenario_values=dr_sc_vals,
        scenario_calculations=dr_sc_calcs,
        rationale=dr_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    wd_m = amap.get("target_debt_weight") or {}
    wd_sc_vals: dict[str, str] = {}
    wd_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        raw_wd = _amap_sc("target_debt_weight").get(sk) or wd_m.get("base", "")
        if not raw_wd and has_facts:
            # Back-solve implied target debt weight w_D from WACC, Ke, Kd, tax_rate
            wv_i = sc_map[sk].get("wacc")
            kv_i = sc_map[sk].get("ke")
            kdv_i = sc_map[sk].get("marginal_debt_rate")
            tv_i = sc_map[sk].get("tax_rate")
            if wv_i is not None and kv_i is not None and kdv_i is not None and tv_i is not None:
                denom_i = float(kv_i) - float(kdv_i) * (1.0 - float(tv_i))
                if denom_i > 1e-4:
                    wd_est = max(0.0, min(0.95, (float(kv_i) - float(wv_i)) / denom_i))
                    raw_wd = f"{wd_est * 100:.1f}%"
        wd_val = raw_wd or "见 02_assumptions.md"
        wd_sc_vals[sk] = wd_val
        wd_sc_calcs[sk] = {
            "latex": rf"w_D^{{(\text{{{sk}}})}} = \text{{{_tex_esc(wd_val)}}}",
            "text": f"{sk}情景 WACC 目标债务权重 w_D = {wd_val}",
            "delta_vs_base": "" if sk == "基准" else (
                "与基准持平" if _norm_cmp(wd_val) == _norm_cmp(wd_sc_vals.get("基准", wd_val)) else f"基准 {wd_sc_vals.get('基准', '')} → {wd_val}"
            ),
        }
    add_metric(
        mid="target_capital",
        name="目标债务权重（Target Debt Weight, w_D）",
        short_name="目标债务权重 w_D",
        category="折现率与桥接",
        node_type="assumption",
        layer=0,
        branch="dcf",
        aliases=["目标资本结构", "目标债务权重", "债务/总资本", "目标债务/总资本"],
        definition="在盲测条件下（不使用当前市值），基于同业 EV/EBIT 与公司目标负债估算的有息债务占总资本比例，用于 WACC 股债加权。",
        formula="目标债务权重 w_D = 目标有息负债 ÷ (目标有息负债 + 盲测股权价值)",
        formula_latex=r"w_D = \frac{D_{\text{目标}}}{D_{\text{目标}} + E_{\text{盲测}}}",
        current_value=wd_sc_vals["基准"],
        calculation=f"历史/盲测参考：{wd_m.get('historical', '同业 EV/EBIT 盲测')}；基准目标债务权重 = {wd_sc_vals['基准']}",
        sc_table=wd_sc_vals,
        scenario_values=wd_sc_vals,
        scenario_calculations=wd_sc_calcs,
        rationale=wd_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    tc_m = amap.get("target_lev") or {}
    tc_sc_vals = {
        sk: (
            f"{float(sc_map[sk]['target_debt_to_ebit']):.2f}x EBIT"
            if sc_map[sk].get("target_debt_to_ebit") is not None
            else (_amap_sc("target_lev").get(sk) or tc_m.get("base", "见 02_assumptions.md"))
        )
        for sk in SCENARIO_KEYS
    }
    tc_sc_calcs = {
        sk: {
            "latex": rf"(D / \text{{EBIT}})_{{\text{{目标}}}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(tc_sc_vals[sk])}}}",
            "text": f"{sk}情景目标有息负债倍数 = {tc_sc_vals[sk]}",
            "delta_vs_base": "" if sk == "基准" else (
                "与基准持平" if _norm_cmp(tc_sc_vals[sk]) == _norm_cmp(tc_sc_vals["基准"]) else f"基准 {tc_sc_vals['基准']} → {tc_sc_vals[sk]}"
            ),
        }
        for sk in SCENARIO_KEYS
    }
    add_metric(
        mid="target_leverage",
        name="目标杠杆倍数（Target Debt / EBIT）",
        short_name="目标杠杆倍数",
        category="折现率与桥接",
        node_type="assumption",
        layer=0,
        branch="irr",
        aliases=["目标负债倍数", "目标有息债务/营业利润", "目标有息负债/EBIT", "目标杠杆"],
        definition="在 10 年股东回报模型中，公司维持的目标有息债务与营业利润（EBIT）之比，用于推算每年的合理净借款额度与可分配现金。",
        formula="第 k 年期末目标有息债务 D_k = EBIT_k × 目标杠杆倍数；净借款 = D_k − D_{k-1}",
        formula_latex=r"D_k = \text{EBIT}_k \times (D/\text{EBIT})_{\text{目标}},\quad \Delta D_k = D_k - D_{k-1}",
        current_value=tc_sc_vals["基准"],
        calculation=f"历史参考：{tc_m.get('historical', '见01_data')}；基准目标杠杆 = {tc_sc_vals['基准']}",
        sc_table=tc_sc_vals,
        scenario_values=tc_sc_vals,
        scenario_calculations=tc_sc_calcs,
        rationale=tc_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    pay_m = amap.get("payout") or {}
    pay_sc_vals: dict[str, str] = {}
    pay_sc_calcs: dict[str, dict[str, str]] = {}
    pay_base_f = _sc_param("基准", "payout_ratio", "payout")
    for sk in SCENARIO_KEYS:
        pv = _sc_param(sk, "payout_ratio", "payout")
        if pv is not None:
            pay_sc_vals[sk] = _fpct(pv, 1)
            pay_sc_calcs[sk] = {
                "latex": rf"\text{{Payout}}^{{(\text{{{sk}}})}} = {_tex_pct(pv, 1)}",
                "text": f"{sk}情景分红比例 = {_fpct(pv, 1)}",
                "delta_vs_base": "" if sk == "基准" else _delta_label(pv, pay_base_f, "pct_pt"),
            }
        else:
            raw_v = _amap_sc("payout").get(sk) or pay_m.get("base", "见 02_assumptions.md")
            pay_sc_vals[sk] = raw_v
            pay_sc_calcs[sk] = {"latex": rf"\text{{Payout}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景分红比例 = {raw_v}", "delta_vs_base": ""}

    add_metric(
        mid="payout_ratio",
        name="分红比例（Payout Ratio）",
        short_name="分红比例",
        category="股东回报与辅助法",
        node_type="assumption",
        layer=0,
        branch="irr",
        aliases=["分红比例", "分红率"],
        definition="每年净利润中以现金股利直接派发给股东的比例；剩余可分配自由现金流则用于股票回购。",
        formula="年度分红金额 = 净利润 × 分红比例；每股分红 DPS = 分红金额 ÷ 当年平均股本",
        formula_latex=r"\text{Div}_k = \text{NI}_k \times \text{Payout},\quad \text{DPS}_k = \frac{\text{Div}_k}{\bar{N}_k}",
        current_value=pay_sc_vals["基准"],
        calculation=f"历史参考：{pay_m.get('historical', '见01_data')}；基准分红比例 = {pay_sc_vals['基准']}",
        sc_table=pay_sc_vals,
        scenario_values=pay_sc_vals,
        scenario_calculations=pay_sc_calcs,
        rationale=pay_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    sbc_m = amap.get("sbc") or {}
    sbc_sc_vals: dict[str, str] = {}
    sbc_sc_calcs: dict[str, dict[str, str]] = {}
    sbc_base_f = _sc_param("基准", "sbc_dilution_rate", "sbc")
    for sk in SCENARIO_KEYS:
        sv = _sc_param(sk, "sbc_dilution_rate", "sbc")
        if sv is not None:
            sbc_sc_vals[sk] = _fpct(sv, 2)
            sbc_sc_calcs[sk] = {
                "latex": rf"d_{{\text{{SBC}}}}^{{(\text{{{sk}}})}} = {_tex_pct(sv, 2)} / \text{{年}}",
                "text": f"{sk}情景年均 SBC 稀释率 = {_fpct(sv, 2)}",
                "delta_vs_base": "" if sk == "基准" else _delta_label(sv, sbc_base_f, "pct_pt"),
            }
        else:
            raw_v = _amap_sc("sbc").get(sk) or sbc_m.get("base", "见 02_assumptions.md")
            sbc_sc_vals[sk] = raw_v
            sbc_sc_calcs[sk] = {"latex": rf"d_{{\text{{SBC}}}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景 SBC 稀释率 = {raw_v}", "delta_vs_base": ""}

    add_metric(
        mid="sbc_dilution",
        name="年均股权激励稀释率（SBC Dilution）",
        short_name="SBC 年稀释率",
        category="股东回报与辅助法",
        node_type="assumption",
        layer=0,
        branch="irr",
        aliases=["年均股权激励稀释率", "股权激励稀释率", "SBC稀释率", "SBC稀释"],
        definition="公司每年因员工股票期权/RSU 归属导致总股本自然增加的比例，会抵消一部分股票回购带来的缩股效果。",
        formula="当年 SBC 新增股数 = 期初股本 × 年均稀释率",
        formula_latex=r"\Delta N_k^{\text{SBC}} = N_{k-1} \times d_{\text{SBC}}",
        current_value=sbc_sc_vals["基准"],
        calculation=f"历史参考：{sbc_m.get('historical', '见01_data')}；基准年稀释率 = {sbc_sc_vals['基准']}",
        sc_table=sbc_sc_vals,
        scenario_values=sbc_sc_vals,
        scenario_calculations=sbc_sc_calcs,
        rationale=sbc_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    pe_m = amap.get("exit_pe") or {}
    pe_sc_vals: dict[str, str] = {}
    pe_sc_calcs: dict[str, dict[str, str]] = {}
    pe_base_f = base_sc.get("exit_pe")
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        pe_v = sc.get("exit_pe")
        eps10_v = sc.get("eps10")
        tp_v = sc.get("term_price")
        if pe_v is not None:
            pe_sc_vals[sk] = f"{float(pe_v):.1f}x"
            pe_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} \text{{PE}}_{{10}}^{{(\text{{{sk}}})}} &= {float(pe_v):.1f}\text{{x}} \\ P_{{10}}^{{(\text{{{sk}}})}} &= \text{{EPS}}_{{10}} \times \text{{PE}}_{{10}} = {tcur}{_tex_num(eps10_v, 2)} \times {float(pe_v):.1f} = {tcur}{_tex_num(tp_v, 2)}/\text{{股}} \end{{aligned}}"
                    if (eps10_v is not None and tp_v is not None)
                    else rf"\text{{PE}}_{{10}}^{{(\text{{{sk}}})}} = {float(pe_v):.1f}\text{{x}}"
                ),
                "text": (
                    f"{sk}情景第 10 年 EPS {cur}{_fnum(eps10_v, 2)} × 退出 PE {float(pe_v):.1f}x = 第 10 年股价 {cur}{_fnum(tp_v, 2)}"
                    if (eps10_v is not None and tp_v is not None)
                    else f"{sk}情景第 10 年退出 PE = {float(pe_v):.1f}x"
                ),
                "delta_vs_base": "" if sk == "基准" else _delta_label(pe_v, pe_base_f, "mult"),
            }
        else:
            raw_v = _amap_sc("exit_pe").get(sk) or pe_m.get("base", "见 02_assumptions")
            pe_sc_vals[sk] = raw_v
            pe_sc_calcs[sk] = {"latex": rf"\text{{PE}}_{{10}}^{{(\text{{{sk}}})}} = \text{{{_tex_esc(raw_v)}}}", "text": f"{sk}情景退出 PE = {raw_v}", "delta_vs_base": ""}

    add_metric(
        mid="exit_pe",
        name="第 10 年合理退出 PE（Exit PE）",
        short_name="第10年退出 PE",
        category="股东回报与辅助法",
        node_type="assumption",
        layer=0,
        branch="irr",
        aliases=["第10年退出PE", "第10年合理退出PE", "退出PE", "期末PE", "第10年PE"],
        definition="在 10 年股东回报模型中，第 10 年末卖出股票时市场愿意给予的成熟期市盈率倍数；综合历史 PE 中位数、同业中位数与护城河衰减期锚定。",
        formula="第 10 年末预测股价 = 第 10 年预测 EPS × 第 10 年合理退出 PE",
        formula_latex=r"P_{10} = \text{EPS}_{10} \times \text{PE}_{10}",
        current_value=pe_sc_vals["基准"],
        calculation=pe_sc_calcs["基准"]["text"],
        sc_table=pe_sc_vals,
        scenario_values=pe_sc_vals,
        scenario_calculations=pe_sc_calcs,
        rationale=pe_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    cr_m = amap.get("cash_rate") or {}
    cr_sc_vals = {sk: _fpct(sc_map[sk].get("cash_interest_rate"), 2) if cash_int_active else "0%" for sk in SCENARIO_KEYS}
    cr_base_f = base_sc.get("cash_interest_rate")
    cr_sc_calcs = {
        sk: {
            "latex": rf"r_{{\text{{cash}}}}^{{(\text{{{sk}}})}} = {_tex_pct(sc_map[sk].get('cash_interest_rate'), 2)}",
            "text": f"{sk}情景现金及短投利息收益率 = {cr_sc_vals[sk]}",
            "delta_vs_base": "" if sk == "基准" else _delta_label(sc_map[sk].get("cash_interest_rate"), cr_base_f, "pct_pt"),
        }
        for sk in SCENARIO_KEYS
    }
    add_metric(
        mid="cash_interest_rate",
        name="现金及短投利息收益率",
        short_name="现金利息收益率",
        category="股东回报与辅助法",
        node_type="assumption",
        layer=0,
        branch="irr",
        aliases=["现金利息收益率", "短投收益率", "现金收益率"],
        definition="净现金/高现金企业在股东回报模型中，账面现金与有价证券每年产生的利息收入收益率（仅用于股东回报利润与回购测算，不重复计入 DCF）。",
        formula="年度现金利息收入 = 期初现金及有价证券 × 现金收益率",
        formula_latex=r"\text{InterestIncome}_k = \text{Cash}_{k-1} \times r_{\text{cash}}",
        current_value=cr_sc_vals["基准"],
        calculation=f"基准假设 = {cr_sc_vals['基准']}（{cr_m.get('rationale', '用于股东回报模型利息收入')}）",
        sc_table=cr_sc_vals if has_facts else {},
        scenario_values=cr_sc_vals,
        scenario_calculations=cr_sc_calcs,
        rationale=cr_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
        active=cash_int_active,
    )

    # ============================================================
    # Layer 1: 一级合成 (Ke, NOPAT, 永续再投资率, 总市值, 每股收益 EPS, 股息率)
    # ============================================================
    mcap_calc_m = float(price) * float(shares0) if (price is not None and shares0 is not None) else None
    mcap_val_str = mkt_snap.get("market_cap") or (
        f"{cur}{_fnum(mcap_calc_m, 0)}m" if mcap_calc_m is not None else "见 01_market.md"
    )
    mcap_tex = (
        rf"\text{{总市值}} = P_0 \times N_0 = {tcur}{_tex_num(price, 2)} \times {_tex_num(shares0, 1)}\text{{m 股}} = \mathbf{{{tcur}{_tex_num(mcap_calc_m, 1)}\text{{m}}}}"
        if mcap_calc_m is not None
        else ""
    )
    add_metric(
        mid="market_cap",
        name="总市值（Market Capitalization）",
        short_name="总市值",
        category="市场估值倍数",
        node_type="derived",
        layer=1,
        branch="aux",
        aliases=["总市值", "当前市值", "市值", "Market Cap"],
        definition="市场给予公司全部普通股股权的总定价；等于当前股价乘以总股本（阶段 1C/1D/2 物理隔离，不参与盲测假设）。",
        formula="总市值 = 当前股价 × 总股本",
        formula_latex=r"\text{Market Cap} = P_0 \times N_0",
        current_value=mcap_val_str,
        calculation=(
            f"当前股价 {cur}{_fnum(price, 2)} × 稀释股数 {_fnum(shares0, 1)}m = {cur}{_fnum(mcap_calc_m, 1)}m（01_market.md 快照：{mkt_snap.get('market_cap', mcap_val_str)}）"
            if mcap_calc_m is not None
            else "详见 01_market.md"
        ),
        inputs=[
            {"id": "current_price", "role": "估值日收盘价"},
            {"id": "shares0", "role": "稀释总股本"},
        ],
        scenario_calculations=_uniform_sc_calc(mcap_tex, f"总市值 = {mcap_val_str}"),
        source="01_market.md · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    eps0 = float(ni0) / float(shares0) if (ni0 is not None and shares0) else None
    eps_val_str = f"{cur}{_fnum(eps0, 2)}/股" if eps0 is not None else "见 01_data.md §4"
    eps_tex = (
        rf"\text{{EPS}}_0^{{\text{{norm}}}} = \frac{{\text{{NI}}_0^{{\text{{norm}}}}}}{{N_0}} = \frac{{{tcur}{_tex_num(ni0, 1)}\text{{m}}}}{{{_tex_num(shares0, 1)}\text{{m 股}}}} = \mathbf{{{tcur}{_tex_num(eps0, 2)}/\text{{股}}}}"
        if eps0 is not None
        else ""
    )
    add_metric(
        mid="eps",
        name="每股收益（Diluted EPS）",
        short_name="每股收益 EPS",
        category="市场估值倍数",
        node_type="derived",
        layer=1,
        branch="aux",
        aliases=["稀释EPS", "正常化EPS", "每股收益", "每股盈利", "EPS"],
        definition="归属于每股普通股的税后净利润；起点正常化 EPS 用于计算当前市盈率（PE），未来第 10 年预测 EPS 则是股东回报模型推算终期股价的核心基数。",
        formula="EPS = 归属普通股净利润 ÷ 稀释股数",
        formula_latex=r"\text{EPS} = \frac{\text{归属普通股净利润 (NI)}}{\text{加权稀释股数 }(N)}",
        current_value=eps_val_str,
        calculation=(
            f"起点正常化净利润 {cur}{_fnum(ni0, 1)}m ÷ 期初稀释股数 {_fnum(shares0, 1)}m 股 = {cur}{_fnum(eps0, 2)}/股"
            + (
                f"（基准情景第 10 年预测 EPS = {cur}{_fnum(base_sc.get('eps10'), 2)}/股）"
                if base_sc.get("eps10") is not None
                else ""
            )
            if eps0 is not None
            else "详见 01_data.md §4 正常化表"
        ),
        inputs=[
            {"id": "ni_pretax_norm", "role": "起点正常化净利润"},
            {"id": "shares0", "role": "期初稀释股数"},
        ],
        timeline=[
            *(
                [{"stage": "起点正常化 EPS (TTM)", "value": f"{cur}{_fnum(eps0, 2)}", "note": "正常化起点"}]
                if eps0 is not None
                else []
            ),
            *(
                [{"stage": "第 1 年 EPS (基准)", "value": f"{cur}{_fnum(yearly[0]['eps'], 2)}", "note": "股东回报模型"}]
                if yearly and yearly[0].get("eps") is not None
                else []
            ),
            *(
                [{"stage": "第 5 年 EPS (基准)", "value": f"{cur}{_fnum(yearly[4]['eps'], 2)}", "note": "前5年末"}]
                if len(yearly) >= 5 and yearly[4].get("eps") is not None
                else []
            ),
            *(
                [{"stage": "第 10 年 EPS (基准)", "value": f"{cur}{_fnum(base_sc.get('eps10'), 2)}", "note": "期末退出基数"}]
                if base_sc.get("eps10") is not None
                else []
            ),
        ],
        scenario_calculations=_uniform_sc_calc(eps_tex, f"起点正常化 EPS = {eps_val_str}"),
        source="01_data.md §4 & 03_valuation.md §1",
    )

    dy_str = mkt_snap.get("div_yield") or "见 01_market.md"
    dy_tex = (
        rf"\text{{股息率}} = \frac{{\text{{年化每股分红 DPS}}}}{{P_0}} = \mathbf{{\text{{{_tex_esc(dy_str)}}}}} \quad (P_0 = {tcur}{_tex_num(price, 2)})"
        if (mkt_snap.get("div_yield") and price is not None)
        else ""
    )
    add_metric(
        mid="dividend_yield",
        name="股息率与每股分红（Dividend Yield / DPS）",
        short_name="股息率 / DPS",
        category="市场估值倍数",
        node_type="derived",
        layer=1,
        branch="aux",
        aliases=["现金股息率", "平均股息率", "股息率", "每股分红", "DPS"],
        definition="每年派发给股东的每股现金股利占当前股价的比例，衡量股票的直接现金分红回报水平。",
        formula="股息率 = 年化每股现金分红 (DPS) ÷ 当前股价",
        formula_latex=r"\text{Dividend Yield} = \frac{\text{DPS}_{\text{年化}}}{P_0}",
        current_value=dy_str,
        calculation=(
            f"当前股息率 = {dy_str}"
            + (
                f"；基准情景未来 10 年预计累计每股分红 = {cur}{_fnum(base_sc.get('cum_dps'), 2)}/股"
                if base_sc.get("cum_dps") is not None
                else ""
            )
        ),
        inputs=[{"id": "current_price", "role": "当前买入价分母"}],
        scenario_calculations=_uniform_sc_calc(dy_tex, f"当前股息率 = {dy_str}"),
        source="01_market.md & 03_valuation.md §3",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    hist_tbl, hist_val, hist_calc, hist_scalars = _extract_hist_multiples_table(run_dir)
    peer_tbl, peer_val, peer_calc, peer_scalars = _extract_peer_multiples_table(run_dir)

    # Supplement individual multiple scalars from 03_facts.json['relative'] when available
    rel_items: list[dict[str, Any]] = list(facts.get("relative") or []) if has_facts else []

    def _find_rel_item(pattern: str) -> dict[str, Any] | None:
        for it in rel_items:
            if re.search(pattern, str(it.get("label", "")), re.IGNORECASE):
                return it
        return None

    rel_hist_pe = _find_rel_item(r"历史\s*P/?E")
    rel_peer_pe = _find_rel_item(r"同业.*P/?E")
    rel_peer_evebit = _find_rel_item(r"同业.*EV/EBIT")

    hist_pe_str = (
        f"{float(rel_hist_pe['multiple']):.2f}x"
        if (rel_hist_pe and rel_hist_pe.get("multiple") is not None)
        else hist_scalars.get("pe", "见 01_data.md §7")
    )
    add_metric(
        mid="hist_pe_med",
        name="历史 PE 中位数（10–11 年）",
        short_name="历史 PE 中位数",
        category="市场估值倍数",
        node_type="fact",
        layer=1,
        branch="aux",
        aliases=["历史PE中位数", "历史PE中位", "历史PE", "PE历史分位数", "PE历史分位", "历史估值中位数", "历史P/FCF中位数", "历史P/FCF"],
        definition="公司自身过去 10–11 个完整财年年末收盘价对应的市盈率（PE）中位数，用来衡量市场历史上通常给这家公司的估值水平。",
        formula="历史 PE 中位数 = median(FY_1 PE, FY_2 PE, ..., FY_n PE)",
        formula_latex=r"\text{PE}_{\text{hist,med}} = \operatorname{median}\!\left(\text{PE}_{\text{FY1}}, \dots, \text{PE}_{\text{FY}n}\right)",
        current_value=hist_pe_str,
        calculation=hist_calc,
        detail_table=hist_tbl,
        inputs=[],
        scenario_calculations=_uniform_sc_calc(
            rf"\text{{PE}}_{{\text{{hist,med}}}} = \mathbf{{\text{{{_tex_esc(hist_pe_str)}}}}}",
            hist_calc,
        ),
        source="01_data.md §7 · Yahoo Finance 年末价 × SEC 法定 EPS",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    peer_pe_str = (
        f"{float(rel_peer_pe['multiple']):.2f}x"
        if (rel_peer_pe and rel_peer_pe.get("multiple") is not None)
        else peer_scalars.get("fwd_pe", "见 01_data.md §7")
    )
    add_metric(
        mid="peer_fwd_pe_med",
        name="同业远期 PE 中位数",
        short_name="同业远期 PE 中位",
        category="市场估值倍数",
        node_type="fact",
        layer=1,
        branch="aux",
        aliases=["同业远期PE中位数", "同业远期PE中位", "同业远期PE", "同业PE中位数", "同业PE", "同业P/FCF中位数", "同业P/FCF"],
        definition="选取 3–5 家同行业可比公司在同一交易日的远期市盈率（Forward PE）中位数，用来衡量市场目前给同行的股权定价基准。",
        formula="同业远期 PE 中位数 = median(可比同业 Forward PE)",
        formula_latex=r"\text{PE}_{\text{peer,fwd}} = \operatorname{median}\!\left(\text{Forward PE}_{\text{同业}}\right)",
        current_value=peer_pe_str,
        calculation=peer_calc,
        detail_table=peer_tbl,
        inputs=[],
        scenario_calculations=_uniform_sc_calc(
            rf"\text{{PE}}_{{\text{{peer,fwd}}}} = \mathbf{{\text{{{_tex_esc(peer_pe_str)}}}}}",
            peer_calc,
        ),
        source="01_data.md §7 · Yahoo Finance 同日统一口径",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    peer_ev_ebit_str = (
        f"{float(rel_peer_evebit['multiple']):.2f}x"
        if (rel_peer_evebit and rel_peer_evebit.get("multiple") is not None)
        else peer_scalars.get("ev_ebit", "见 01_data.md §7")
    )
    add_metric(
        mid="peer_ev_ebit_med",
        name="同业 EV/EBIT 中位数",
        short_name="同业 EV/EBIT 中位",
        category="市场估值倍数",
        node_type="fact",
        layer=1,
        branch="aux",
        aliases=["同业EV/EBIT中位数", "同业EV/EBIT中位", "同业EV/EBIT", "同业EV/收入中位数", "同业EV/收入", "同业中位数", "同业倍数"],
        definition="选取 3–5 家可比同业在同一交易日的无杠杆企业价值倍数（EV/EBIT）中位数；因剔除了负债杠杆差异，通常比同业 PE 更适合横向可比估值。",
        formula="同业 EV/EBIT 中位数 = median(可比同业 EV ÷ EBIT)",
        formula_latex=r"(\text{EV/EBIT})_{\text{peer}} = \operatorname{median}\!\left(\text{EV/EBIT}_{\text{同业}}\right)",
        current_value=peer_ev_ebit_str,
        calculation=peer_calc,
        detail_table=peer_tbl,
        inputs=[],
        scenario_calculations=_uniform_sc_calc(
            rf"(\text{{EV/EBIT}})_{{\text{{peer}}}} = \mathbf{{\text{{{_tex_esc(peer_ev_ebit_str)}}}}}",
            peer_calc,
        ),
        source="01_data.md §7 · Yahoo Finance 同日统一口径",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    ke_sc_vals = _sc_dict("ke", lambda v: _fpct(v, 2)) if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    ke_base_f = base_sc.get("ke")
    ke_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        kv = sc_map[sk].get("ke")
        if kv is not None:
            ke_sc_calcs[sk] = {
                "latex": rf"K_e^{{(\text{{{sk}}})}} = R_f + \beta_{{\text{{adj}}}} \times \text{{ERP}} = \text{{{_tex_esc(rf_str)}}} + \beta_{{\text{{adj}}}} \times \text{{{_tex_esc(erp_str)}}} \implies \mathbf{{{_tex_pct(kv, 2)}}}",
                "text": f"{sk}情景股权资本成本 Ke = {_fpct(kv, 2)}",
                "delta_vs_base": "" if sk == "基准" else _delta_label(kv, ke_base_f, "pct_pt"),
            }
        else:
            ke_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="ke",
        name="股权资本成本（Cost of Equity, Ke）",
        short_name="股权资本成本 Ke",
        category="折现率与桥接",
        node_type="derived",
        layer=1,
        branch="dcf",
        aliases=["股权资本成本", "Ke"],
        definition="股东要求的最低年化回报率；按 CAPM 由无风险利率、Blume 平滑 Beta 与隐含 ERP 合成，用于计算 WACC 及财报日到估值日的股权价值滚动。",
        formula="Ke = Rf + Beta_adj × ERP",
        formula_latex=r"K_e = R_f + \beta_{\text{adj}} \times \text{ERP}",
        current_value=ke_sc_vals["基准"],
        calculation=ke_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "rf", "role": "无风险底座"},
            {"id": "beta", "role": "系统性波动系数"},
            {"id": "erp", "role": "市场风险溢价"},
        ],
        sc_table=ke_sc_vals if has_facts else {},
        scenario_values=ke_sc_vals,
        scenario_calculations=ke_sc_calcs,
        rationale=wk_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    nopat_inputs = [
        {"id": "ebit_norm", "role": "起点经营利润基数"},
        {"id": "ebit_growth", "role": "10年增速路径"},
        {"id": "tax_rate", "role": "扣除所得税"},
    ]
    if exog_active:
        nopat_inputs.append({"id": "exog_growth", "role": "非再投资增量"})

    nopat_sc_vals: dict[str, str] = {}
    nopat_sc_calcs: dict[str, dict[str, str]] = {}
    nopat_y10_base: float | None = None
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        g1 = _sc_param(sk, "g1", "ebit_growth", 0)
        g2 = _sc_param(sk, "g2", "ebit_growth", 1)
        tau = _sc_param(sk, "tax_rate", "tax_rate")
        y1_e = sc.get("y1_ebit")
        y10_e = sc.get("y10_ebit")
        if y1_e is None and ebit0 is not None and g1 is not None:
            y1_e = float(ebit0) * (1.0 + g1)
        if y10_e is None and ebit0 is not None and g1 is not None and g2 is not None:
            y10_e = float(ebit0) * ((1.0 + g1) ** 5) * ((1.0 + g2) ** 5)
        if y1_e is not None and y10_e is not None and tau is not None:
            n1 = float(y1_e) * (1.0 - tau)
            n10 = float(y10_e) * (1.0 - tau)
            if sk == "基准":
                nopat_y10_base = n10
            nopat_sc_vals[sk] = f"{cur}{_fnum(n1, 0)}m → {cur}{_fnum(n10, 0)}m"
            nopat_sc_calcs[sk] = {
                "latex": rf"\begin{{aligned}} \text{{(1) 第1年 EBIT}}_1 &= {_tex_num(ebit0, 1)} \times (1 + {_tex_pct(g1, 1)}) = {tcur}{_tex_num(y1_e, 1)}\text{{m}} \\ \text{{(2) 第1年 NOPAT}}_1 &= {_tex_num(y1_e, 1)} \times (1 - {_tex_pct(tau, 1)}) = {tcur}{_tex_num(n1, 1)}\text{{m}} \\ \text{{(3) 第10年 EBIT}}_{{10}} &= {_tex_num(ebit0, 1)} \times (1 + {_tex_pct(g1, 1)})^5 (1 + {_tex_pct(g2, 1)})^5 = {tcur}{_tex_num(y10_e, 1)}\text{{m}} \\ \text{{(4) 第10年 NOPAT}}_{{10}} &= {_tex_num(y10_e, 1)} \times (1 - {_tex_pct(tau, 1)}) = \mathbf{{{tcur}{_tex_num(n10, 1)}\text{{m}}}} \end{{aligned}}",
                "text": f"{sk}情景第 1 年 NOPAT {cur}{_fnum(n1, 1)}m → 第 10 年 NOPAT {cur}{_fnum(n10, 1)}m",
                "delta_vs_base": "",
            }
        else:
            nopat_sc_vals[sk] = "待阶段 3 计算"
            nopat_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}
    for sk in ("悲观", "乐观"):
        sc = sc_map[sk]
        g1 = _sc_param(sk, "g1", "ebit_growth", 0)
        g2 = _sc_param(sk, "g2", "ebit_growth", 1)
        tau = _sc_param(sk, "tax_rate", "tax_rate")
        y10_e = sc.get("y10_ebit")
        if y10_e is None and ebit0 is not None and g1 is not None and g2 is not None:
            y10_e = float(ebit0) * ((1.0 + g1) ** 5) * ((1.0 + g2) ** 5)
        if y10_e is not None and tau is not None and nopat_y10_base is not None:
            nopat_sc_calcs[sk]["delta_vs_base"] = "第10年 NOPAT " + _delta_label(float(y10_e) * (1.0 - tau), nopat_y10_base, "millions", cur)

    add_metric(
        mid="nopat",
        name="税后营业利润（NOPAT）",
        short_name="税后营业利润 NOPAT",
        category="盈利与现金流",
        node_type="derived",
        layer=1,
        branch="core",
        aliases=["税后营业利润", "税后EBIT", "NOPAT"],
        definition="不考虑资本结构（债务利息）影响时，主营业务每年产生的纯税后经营利润。",
        formula="NOPAT_k = EBIT_k × (1 − 有效税率)，其中 EBIT_k 按前/后 5 年增长率逐年复利推演",
        formula_latex=r"\text{NOPAT}_k = \text{EBIT}_k \times (1 - \tau),\quad \text{EBIT}_k = \text{EBIT}_{k-1}(1 + g_k)",
        current_value=nopat_sc_vals["基准"],
        calculation=nopat_sc_calcs["基准"]["text"],
        inputs=nopat_inputs,
        sc_table=nopat_sc_vals if has_facts else {},
        scenario_values=nopat_sc_vals,
        scenario_calculations=nopat_sc_calcs,
        source="03_model.py (Route A DCF)",
    )

    add_metric(
        mid="terminal_reinvestment",
        name="永续再投资率（Terminal Reinvestment Rate）",
        short_name="永续再投资率",
        category="盈利与现金流",
        node_type="derived",
        layer=1,
        branch="dcf",
        aliases=["永续再投资率", "永续期再投资率"],
        definition="第 11 年进入永续稳态后，为维持永续增长率 g 所需的长期资本再投资比例。",
        formula="永续再投资率 = 永续增长率 (g) ÷ 永续期 ROIIC",
        formula_latex=r"\text{RI}_\infty = \frac{g}{\text{ROIIC}_\infty},\quad \text{永续现金转化率} = 1 - \text{RI}_\infty",
        current_value=ri_term_sc_vals["基准"],
        calculation=ri_term_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "g_term", "role": "永续名义增速"},
            {"id": "roiic", "role": "永续期资本回报率"},
        ],
        sc_table=ri_term_sc_vals if has_facts else {},
        scenario_values=ri_term_sc_vals,
        scenario_calculations=ri_term_sc_calcs,
        source="03_model.py (Route A 终值公式)",
    )

    # ============================================================
    # Layer 2: 核心驱动 (WACC, FCFF, 年均净缩股) + 市场估值倍数 (PE, P/FCF, EV/EBIT)
    # ============================================================
    norm_pe_calc = float(price) / eps0 if (price is not None and eps0 and eps0 > 0) else None
    pe_ttm_str = mkt_snap.get("pe_ttm")
    pe_fwd_str = mkt_snap.get("pe_fwd")
    pe_display = pe_ttm_str or (f"{norm_pe_calc:.2f}x" if norm_pe_calc is not None else "见 01_market.md")
    pe_tex_lines: list[str] = []
    if norm_pe_calc is not None and eps0 is not None and price is not None:
        pe_tex_lines.append(
            rf"\text{{正常化 PE}} &= \frac{{P_0}}{{\text{{EPS}}_0^{{\text{{norm}}}}}} = \frac{{{tcur}{_tex_num(price, 2)}}}{{{tcur}{_tex_num(eps0, 2)}}} = \mathbf{{{norm_pe_calc:.2f}\text{{x}}}}"
        )
    if pe_ttm_str:
        pe_tex_lines.append(rf"\text{{市场快照 TTM PE (GAAP)}} &= \text{{{_tex_esc(pe_ttm_str)}}}")
    if pe_fwd_str:
        pe_tex_lines.append(rf"\text{{市场一致远期 PE}} &= \text{{{_tex_esc(pe_fwd_str)}}}")
    pe_calc_tex = (r"\begin{aligned} " + r" \\ ".join(pe_tex_lines) + r" \end{aligned}") if pe_tex_lines else ""

    add_metric(
        mid="pe_ratio",
        name="市盈率（PE / P/E Ratio）",
        short_name="市盈率 PE",
        category="市场估值倍数",
        node_type="derived",
        layer=2,
        branch="aux",
        aliases=["市盈率", "静态PE", "动态PE", "滚动PE", "TTM PE", "远期PE", "P/E", "PE"],
        definition="衡量投资者为每 1 元净利润支付的价格倍数（静态回本年数）；区分 GAAP 报告口径（TTM PE）、剔除一次性损益的正常化 PE，以及预期远期 PE。",
        formula="PE = 当前股价 ÷ 每股收益 (EPS) = 总市值 ÷ 净利润",
        formula_latex=r"\text{PE} = \frac{P_0}{\text{EPS}} = \frac{\text{总市值}}{\text{净利润}}",
        current_value=pe_display,
        calculation=(
            f"市场快照 TTM PE = {pe_ttm_str or 'N/A'}"
            + (f"；远期 PE = {pe_fwd_str}" if pe_fwd_str else "")
            + (f"；按起点正常化 EPS {cur}{_fnum(eps0, 2)} 计，正常化 PE = {norm_pe_calc:.2f}x" if norm_pe_calc is not None else "")
        ),
        inputs=[
            {"id": "current_price", "role": "当前股价分子"},
            {"id": "eps", "role": "每股收益分母"},
        ],
        scenario_calculations=_uniform_sc_calc(pe_calc_tex, f"当前 PE = {pe_display}"),
        source="01_market.md & 01_data.md §7 · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    # PEG / PEGY growth-adjusted multiple node (Layer 2, aux branch)
    peg_info = (facts.get("peg") or {}) if has_facts else {}
    cur_peg = peg_info.get("current_peg")
    cur_pegy = peg_info.get("current_pegy")
    peg_y1_eps = peg_info.get("base_y1_eps")
    peg_fwd_pe = peg_info.get("current_fwd_pe")
    peg_g5 = peg_info.get("eps_cagr_5y")
    peg_div_y = peg_info.get("fwd_div_yield")
    peg1_ps = peg_info.get("peg1_implied_ps")
    pegy1_ps = peg_info.get("pegy1_implied_ps")
    peg_disp = (
        f"PEG {cur_peg:.2f}x" + (f" / PEGY {cur_pegy:.2f}x" if cur_pegy is not None and (peg_div_y or 0) >= 0.005 else "")
        if cur_peg is not None
        else "待阶段 3 计算"
    )
    peg_tex_lines: list[str] = []
    if cur_peg is not None and peg_fwd_pe is not None and peg_g5 is not None and peg_y1_eps is not None:
        g5_pct = peg_g5 * 100.0
        peg_tex_lines.append(
            rf"\text{{当前 PEG}} &= \frac{{\text{{远期 PE}}}}{{g_{{\text{{EPS,5Y}}}} \times 100}} = \frac{{{peg_fwd_pe:.2f}}}{{{g5_pct:.1f}}} = \mathbf{{{cur_peg:.2f}\text{{x}}}}"
        )
        if peg1_ps is not None:
            peg_tex_lines.append(
                rf"V_{{\text{{PEG=1.0}}}} &= \text{{EPS}}_1 \times {g5_pct:.2f} = {tcur}{_tex_num(peg_y1_eps, 2)} \times {g5_pct:.2f} = \mathbf{{{tcur}{_tex_num(peg1_ps, 2)}}}"
            )
        if cur_pegy is not None and peg_div_y is not None and peg_div_y >= 0.005 and pegy1_ps is not None:
            dy_pct = peg_div_y * 100.0
            peg_tex_lines.append(
                rf"\text{{当前 PEGY}} &= \frac{{{peg_fwd_pe:.2f}}}{{{g5_pct:.1f} + {dy_pct:.2f}}} = \mathbf{{{cur_pegy:.2f}\text{{x}}}},\quad V_{{\text{{PEGY=1.0}}}} = \mathbf{{{tcur}{_tex_num(pegy1_ps, 2)}}}"
            )
    peg_calc_tex = (r"\begin{aligned} " + r" \\ ".join(peg_tex_lines) + r" \end{aligned}") if peg_tex_lines else ""
    peg_calc_text = (
        f"当前远期 PE {peg_fwd_pe:.2f}x（现价 ÷ 基准 Y1 预期 EPS {cur}{_fnum(peg_y1_eps, 2)}）÷ 基准前 5 年 EPS 增速 {peg_g5*100:.1f}% = PEG {cur_peg:.2f}x；PEG=1.0x 隐含价 {cur}{_fnum(peg1_ps, 2)}"
        + (f"；计入股息率 {peg_div_y*100:.2f}% 后 PEGY = {cur_pegy:.2f}x，PEGY=1.0x 隐含价 {cur}{_fnum(pegy1_ps, 2)}" if (cur_pegy is not None and (peg_div_y or 0) >= 0.005 and pegy1_ps is not None) else "")
        if cur_peg is not None and peg_fwd_pe is not None and peg_g5 is not None
        else "需阶段 3 完成基准 5 年 EPS 增速预测后自动生成。"
    )
    add_metric(
        mid="peg_ratio",
        name="市盈增长比（PEG / PEGY）",
        short_name="PEG / PEGY",
        category="市场估值倍数",
        node_type="derived",
        layer=2,
        branch="aux",
        aliases=["PEGY 1.0x基准", "PEGY 1.0x", "PEGY", "PEG 1.0x基准", "PEG 1.0x", "市盈增长比", "PEG"],
        definition="彼得·林奇提出的成长匹配估值指标：用远期 PE 除以未来 5 年预期 EPS 年化增速（百分点）；PEG ≈ 1.0 通常代表估值与成长性大致匹配，<1 偏便宜，>2 偏贵。对高分红成熟股可进一步看计入股息率的 PEGY。",
        formula="PEG = 当前远期 PE ÷ (前5年预期 EPS CAGR × 100)；PEGY = 当前远期 PE ÷ (前5年 EPS CAGR% + 股息率%)",
        formula_latex=r"\text{PEG} = \frac{\text{PE}_{\text{fwd}}}{g_{\text{EPS,5Y}}(\%)},\quad \text{PEGY} = \frac{\text{PE}_{\text{fwd}}}{g_{\text{EPS,5Y}}(\%) + \text{股息率}(\%)}",
        current_value=peg_disp,
        calculation=peg_calc_text,
        inputs=[
            {"id": "current_price", "role": "当前股价分子"},
            {"id": "eps", "role": "每股收益基准"},
            {"id": "ebit_growth", "role": "驱动前 5 年 EPS 增速分母"},
            {"id": "dividend_yield", "role": "PEGY 股息率项"},
        ],
        couplings=[
            {"id": "pe_ratio", "role": "远期 PE 分子关联"},
        ],
        scenario_calculations=_uniform_sc_calc(peg_calc_tex, peg_calc_text),
        source="03_model.py (valuation_core.py) → 03_facts.json",
    )

    pfcf_str = mkt_snap.get("p_fcf") or "见 01_market.md"
    fcfy_str = mkt_snap.get("fcf_yield") or ""
    pfcf_tex = (
        rf"\begin{{aligned}} \text{{P/FCF}} &= \frac{{\text{{总市值}}}}{{\text{{TTM FCF}}}} = \mathbf{{\text{{{_tex_esc(pfcf_str)}}}}} \\ \text{{FCF 收益率}} &= \frac{{1}}{{\text{{P/FCF}}}} = \mathbf{{\text{{{_tex_esc(fcfy_str)}}}}} \end{{aligned}}"
        if (mkt_snap.get("p_fcf") and fcfy_str)
        else (rf"\text{{P/FCF}} = \mathbf{{\text{{{_tex_esc(pfcf_str)}}}}}" if mkt_snap.get("p_fcf") else "")
    )
    add_metric(
        mid="p_fcf",
        name="市现率（P/FCF）与自由现金流收益率",
        short_name="市现率 P/FCF",
        category="市场估值倍数",
        node_type="derived",
        layer=2,
        branch="aux",
        aliases=["市现率", "核心现金流收益率", "自由现金流收益率", "FCF收益率", "P/FCF"],
        definition="总市值相对 TTM 自由现金流（FCF = 经营现金流 − 资本开支）的倍数；其倒数即自由现金流收益率。注意：处于资本开支高峰期的企业，当前 P/FCF 会阶段性偏高。",
        formula="P/FCF = 总市值 ÷ TTM FCF；自由现金流收益率 = TTM FCF ÷ 总市值 = 1 ÷ (P/FCF)",
        formula_latex=r"\text{P/FCF} = \frac{\text{总市值}}{\text{FCF}_{\text{TTM}}},\quad \text{FCF Yield} = \frac{\text{FCF}_{\text{TTM}}}{\text{总市值}} = \frac{1}{\text{P/FCF}}",
        current_value=f"{pfcf_str}" + (f" ({fcfy_str})" if fcfy_str else ""),
        calculation=(
            f"当前 P/FCF = {pfcf_str}" + (f"，对应核心自由现金流收益率 = {fcfy_str}" if fcfy_str else "")
        ),
        inputs=[{"id": "market_cap", "role": "总市值分子"}],
        scenario_calculations=_uniform_sc_calc(pfcf_tex, f"当前 P/FCF = {pfcf_str}"),
        source="01_market.md & 01_data.md §7",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    mkt_ev_m = (
        mcap_calc_m + float(nd or 0.0) - float(non_op or 0.0)
        if mcap_calc_m is not None
        else None
    )
    ev_ebit_calc = mkt_ev_m / float(ebit0) if (mkt_ev_m is not None and ebit0 and float(ebit0) > 0) else None
    ev_ebit_str = f"{ev_ebit_calc:.2f}x" if ev_ebit_calc is not None else "见 01_data.md §7"
    ev_ebit_tex = (
        rf"\begin{{aligned}} \text{{市场隐含 EV}} &= \text{{总市值}} + \text{{净负债}} - \text{{非经营资产}} \\ &= {_tex_num(mcap_calc_m, 1)} + ({_tex_num(nd or 0.0, 1)}) - {_tex_num(non_op or 0.0, 1)} = {tcur}{_tex_num(mkt_ev_m, 1)}\text{{m}} \\ \text{{当前 EV/EBIT}} &= \frac{{{_tex_num(mkt_ev_m, 1)}}}{{{_tex_num(ebit0, 1)}}} = \mathbf{{{ev_ebit_calc:.2f}\text{{x}}}} \end{{aligned}}"
        if ev_ebit_calc is not None
        else ""
    )
    add_metric(
        mid="ev_ebit",
        name="企业价值倍数（EV/EBIT）",
        short_name="企业价值倍数 EV/EBIT",
        category="市场估值倍数",
        node_type="derived",
        layer=2,
        branch="aux",
        aliases=["企业价值倍数", "EV/EBIT"],
        definition="剔除资本结构（现金/负债差异）与税率干扰后的核心经营估值倍数，最适合跨公司横向比较经营资产的定价高低。",
        formula="EV/EBIT = (总市值 + 净负债 − 非经营资产) ÷ 正常化营业利润 (EBIT)",
        formula_latex=r"\text{EV/EBIT} = \frac{\text{总市值} + \text{净负债} - \text{非经营资产}}{\text{EBIT}_0^{\text{norm}}}",
        current_value=ev_ebit_str,
        calculation=(
            f"市场隐含 EV {cur}{_fnum(mkt_ev_m, 1)}m ÷ 起点正常化 EBIT {cur}{_fnum(ebit0, 1)}m = {ev_ebit_calc:.2f}x"
            if ev_ebit_calc is not None
            else "详见 01_data.md §7 同业表"
        ),
        inputs=[
            {"id": "market_cap", "role": "当前股权市值"},
            {"id": "net_debt", "role": "加回净负债/扣净现金"},
            {"id": "ebit_norm", "role": "正常化 EBIT 分母"},
        ],
        scenario_calculations=_uniform_sc_calc(ev_ebit_tex, f"当前 EV/EBIT = {ev_ebit_str}"),
        source="01_market.md & 01_data.md §7",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    wacc_sc_vals = _sc_dict("wacc", lambda v: _fpct(v, 2)) if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    wacc_base_f = base_sc.get("wacc")
    wacc_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        wv = sc_map[sk].get("wacc")
        kv = sc_map[sk].get("ke")
        dv = _sc_param(sk, "marginal_debt_rate", "debt_rate")
        tv = _sc_param(sk, "tax_rate", "tax_rate")
        if wv is not None:
            kd_at = dv * (1.0 - tv) if (dv is not None and tv is not None) else None
            if kv is not None and kd_at is not None and abs(float(kv) - kd_at) > 1e-6:
                wd_imp = max(0.0, min(1.0, (float(kv) - float(wv)) / (float(kv) - kd_at)))
                we_imp = 1.0 - wd_imp
                wacc_tex = (
                    rf"\begin{{aligned}} K_{{d,\text{{税后}}}} &= {_tex_pct(dv, 2)} \times (1 - {_tex_pct(tv, 1)}) = {_tex_pct(kd_at, 2)} \\ "
                    rf"\text{{WACC}}^{{(\text{{{sk}}})}} &= K_e \cdot w_E + K_{{d,\text{{税后}}}} \cdot w_D \\ "
                    rf"&= {_tex_pct(kv, 2)} \times {_tex_pct(we_imp, 1)} + {_tex_pct(kd_at, 2)} \times {_tex_pct(wd_imp, 1)} = \mathbf{{{_tex_pct(wv, 2)}}} \end{{aligned}}"
                )
            else:
                wacc_tex = rf"\text{{WACC}}^{{(\text{{{sk}}})}} = \mathbf{{{_tex_pct(wv, 2)}}} \quad (K_e = {_tex_pct(kv, 2)})"
            wacc_sc_calcs[sk] = {
                "latex": wacc_tex,
                "text": f"{sk}情景 WACC = {_fpct(wv, 2)}（Ke = {_fpct(kv, 2)}）",
                "delta_vs_base": "" if sk == "基准" else _delta_label(wv, wacc_base_f, "pct_pt"),
            }
        else:
            wacc_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="wacc",
        name="加权平均资本成本（WACC）",
        short_name="加权资本成本 WACC",
        category="折现率与桥接",
        node_type="derived",
        layer=2,
        branch="dcf",
        aliases=["WACC", "折现率"],
        definition="股权成本与税后债务成本按目标资本结构的加权平均，用作 DCF 折现企业自由现金流 FCFF 的折现率。",
        formula="WACC = Ke × (1 − 目标债务权重) + 债务利率 × (1 − 税率) × 目标债务权重",
        formula_latex=r"\text{WACC} = K_e \cdot (1 - w_D) + K_d \cdot (1 - \tau) \cdot w_D",
        current_value=wacc_sc_vals["基准"],
        calculation=wacc_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "ke", "role": "股权资本成本"},
            {"id": "debt_rate", "role": "税前债务利率"},
            {"id": "tax_rate", "role": "税盾效应"},
            {"id": "target_capital", "role": "目标股债权重"},
        ],
        sc_table=wacc_sc_vals if has_facts else {},
        scenario_values=wacc_sc_vals,
        scenario_calculations=wacc_sc_calcs,
        rationale=wk_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    fcff_sc_vals: dict[str, str] = {}
    fcff_sc_calcs: dict[str, dict[str, str]] = {}
    pv_fcff_base_f = base_sc.get("pv_fcff")
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        g1 = _sc_param(sk, "g1", "ebit_growth", 0)
        g2 = _sc_param(sk, "g2", "ebit_growth", 1)
        tau = _sc_param(sk, "tax_rate", "tax_rate")
        r1 = _sc_param(sk, "ri1", "reinv", 0)
        r2 = _sc_param(sk, "ri2", "reinv", 1)
        y1_f = sc.get("y1_fcff")
        y10_f = sc.get("y10_fcff")
        if y1_f is None and sk == "基准" and yearly:
            y1_f = yearly[0].get("core_cf")
        if y10_f is None and sk == "基准" and len(yearly) >= 10:
            y10_f = yearly[9].get("core_cf")
        if y1_f is None and ebit0 is not None and g1 is not None and tau is not None and r1 is not None:
            y1_f = float(ebit0) * (1.0 + g1) * (1.0 - tau) * (1.0 - r1)
        if y10_f is None and ebit0 is not None and g1 is not None and g2 is not None and tau is not None and r2 is not None:
            y10_f = float(ebit0) * ((1.0 + g1) ** 5) * ((1.0 + g2) ** 5) * (1.0 - tau) * (1.0 - r2)
        pv_f = sc.get("pv_fcff")
        wv = sc.get("wacc")
        if y1_f is not None and y10_f is not None:
            fcff_sc_vals[sk] = f"{cur}{_fnum(y1_f, 0)}m → {cur}{_fnum(y10_f, 0)}m"
            fcff_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} \text{{(1) 第1年 FCFF}}_1 &= \text{{NOPAT}}_1 \times (1 - {_tex_pct(r1, 1)}) = {tcur}{_tex_num(y1_f, 1)}\text{{m}} \\ "
                    rf"\text{{(2) 第10年 FCFF}}_{{10}} &= \text{{NOPAT}}_{{10}} \times (1 - {_tex_pct(r2, 1)}) = {tcur}{_tex_num(y10_f, 1)}\text{{m}} \\ "
                    rf"\text{{(3) 10年折现现值合计}} &= \sum_{{k=1}}^{{10}} \frac{{\text{{FCFF}}_k}}{{(1 + {_tex_pct(wv, 2)})^{{k-0.5}}}} = \mathbf{{{tcur}{_tex_num(pv_f, 1)}\text{{m}}}} \end{{aligned}}"
                    if (pv_f is not None and wv is not None)
                    else rf"\text{{FCFF}}_1 = {tcur}{_tex_num(y1_f, 1)}\text{{m}},\quad \text{{FCFF}}_{{10}} = {tcur}{_tex_num(y10_f, 1)}\text{{m}}"
                ),
                "text": f"{sk}情景第 1 年 FCFF {cur}{_fnum(y1_f, 1)}m → 第 10 年 {cur}{_fnum(y10_f, 1)}m；10 年折现现值合计 {cur}{_fnum(pv_f, 1)}m",
                "delta_vs_base": "" if sk == "基准" else ("10年现值 " + _delta_label(pv_f, pv_fcff_base_f, "millions", cur)),
            }
        else:
            fcff_sc_vals[sk] = "待阶段 3 计算"
            fcff_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    y1_fcff = yearly[0]["core_cf"] if yearly else None
    y10_fcff = yearly[9]["core_cf"] if len(yearly) >= 10 else None
    add_metric(
        mid="fcff",
        name="企业自由现金流（FCFF / 核心现金流）",
        short_name="自由现金流 FCFF",
        category="盈利与现金流",
        node_type="derived",
        layer=2,
        branch="dcf",
        aliases=["核心现金流FCFF", "核心FCFF", "核心现金流", "自由现金流", "FCFF", "FCF"],
        definition="归属于全体资本提供者（股东+债权人）的可自由支配现金流；DCF 模型按 WACC 对未来 10 年 FCFF 折现。",
        formula="FCFF = NOPAT × (1 − 再投资率)",
        formula_latex=r"\text{FCFF}_k = \text{NOPAT}_k \times (1 - \text{RI}_k),\quad \text{PV}_{\text{FCFF}} = \sum_{k=1}^{10} \frac{\text{FCFF}_k}{(1 + \text{WACC})^{k - 0.5}}",
        current_value=fcff_sc_vals["基准"],
        calculation=fcff_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "nopat", "role": "税后经营利润"},
            {"id": "reinvestment_rate", "role": "扣除净再投资"},
        ],
        timeline=[
            *(
                [{"stage": "第 1 年 (基准)", "value": f"{cur}{_fnum(y1_fcff, 1)}m", "note": "折现现值 " + _fnum(yearly[0].get("dcf_pv"), 1) + "m"}]
                if y1_fcff is not None
                else []
            ),
            *(
                [{"stage": "第 5 年 (基准)", "value": f"{cur}{_fnum(yearly[4]['core_cf'], 1)}m", "note": "前5年末"}]
                if len(yearly) >= 5
                else []
            ),
            *(
                [{"stage": "第 10 年 (基准)", "value": f"{cur}{_fnum(y10_fcff, 1)}m", "note": "折现现值 " + _fnum(yearly[9].get("dcf_pv"), 1) + "m"}]
                if y10_fcff is not None
                else []
            ),
        ],
        sc_table=fcff_sc_vals if has_facts else {},
        scenario_values=fcff_sc_vals,
        scenario_calculations=fcff_sc_calcs,
        source="03_model.py → 03_valuation.md §1",
    )

    shrink_inputs = [
        {"id": "nopat", "role": "经营现金来源"},
        {"id": "reinvestment_rate", "role": "扣除再投资"},
        {"id": "target_leverage", "role": "目标杠杆净借款"},
        {"id": "payout_ratio", "role": "先付现金分红"},
        {"id": "sbc_dilution", "role": "股权激励增发"},
        {"id": "shares0", "role": "起始股本"},
        {"id": "current_price", "role": "回购路径起点价"},
    ]
    if cash_int_active:
        shrink_inputs.append({"id": "cash_interest_rate", "role": "账面现金利息"})

    sh_sc_vals = _sc_dict("net_share_shrink_end", lambda v: _fpct(v, 2)) if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    sh_base_f = base_sc.get("net_share_shrink_end")
    sh_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        sv = sc_map[sk].get("net_share_shrink_end")
        if sv is not None and shares0 is not None:
            n10_est = float(shares0) * ((1.0 - float(sv)) ** 10)
            sh_sc_calcs[sk] = {
                "latex": rf"\begin{{aligned}} N_{{10}}^{{(\text{{{sk}}})}} &\approx {_tex_num(shares0, 1)}\text{{m}} \times (1 - {_tex_pct(sv, 2)})^{{10}} = {_tex_num(n10_est, 1)}\text{{m 股}} \\ \text{{年均净缩股率}} &= 1 - \left(\frac{{N_{{10}}}}{{N_0}}\right)^{{1/10}} = \mathbf{{{_tex_pct(sv, 2)}}} \end{{aligned}}",
                "text": f"{sk}情景 10 年年均净缩股 = {_fpct(sv, 2)}（股本由 {_fnum(shares0, 1)}m 股降至约 {_fnum(n10_est, 1)}m 股）",
                "delta_vs_base": "" if sk == "基准" else _delta_label(sv, sh_base_f, "pct_pt"),
            }
        else:
            sh_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="net_share_shrink",
        name="年均净股本缩减率 & 回购缩股",
        short_name="年均净缩股",
        category="股东回报与辅助法",
        node_type="derived",
        layer=2,
        branch="irr",
        aliases=["年均净股本缩减率", "年均净缩股", "净股本缩减率", "净缩股", "回购缩股"],
        definition="扣除股权激励（SBC）新增股数后，公司通过持续回购股票使总股本每年净减少的比例；直接抬升单股 EPS。",
        formula="期末股本 = 期初股本 − (回购金额 ÷ 年中线性插值股价) + 增发股数 + SBC稀释股数；年均净缩股 = 1 − (第10年股本 ÷ 期初股本)^(1/10)",
        formula_latex=r"\begin{aligned} N_k &= N_{k-1} - \frac{\text{回购额}_k}{P_{k}^{\text{mid}}} + \Delta N_k^{\text{增发}} + N_{k-1} \cdot d_{\text{SBC}} \\ r_{\text{缩股}} &= 1 - \left(\frac{N_{10}}{N_0}\right)^{1/10} \end{aligned}",
        current_value=sh_sc_vals["基准"],
        calculation=sh_sc_calcs["基准"]["text"],
        inputs=shrink_inputs,
        couplings=[{"id": "exit_pe", "role": "第10年股价迭代耦合"}],
        sc_table=sh_sc_vals if has_facts else {},
        scenario_values=sh_sc_vals,
        scenario_calculations=sh_sc_calcs,
        source="03_model.py（股东回报模型）",
    )

    # ============================================================
    # Layer 3: 永续终值 & 股东回报 IRR & 三项辅助/交叉估值
    # ============================================================
    tv_sc_vals = _sc_dict("pv_tv", lambda v: f"{cur}{_fnum(v, 1)}m") if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    pv_tv_base_f = base_sc.get("pv_tv")
    tv_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        pv_tv = sc.get("pv_tv")
        ev_v = sc.get("ev")
        tv_sh = sc.get("tv_share")
        wv = sc.get("wacc")
        gv = sc.get("g_term")
        y11_f = sc.get("y11_fcff")
        tv10_v = sc.get("tv10")
        if tv10_v is None and pv_tv is not None and wv is not None:
            tv10_v = float(pv_tv) * ((1.0 + float(wv)) ** 10)
        if y11_f is None and tv10_v is not None and wv is not None and gv is not None:
            y11_f = float(tv10_v) * (float(wv) - float(gv))
        if pv_tv is not None and ev_v is not None and wv is not None and gv is not None:
            tv_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} \text{{(1) 第10年末终值 TV}}_{{10}} &= \frac{{\text{{FCFF}}_{{11}}}}{{\text{{WACC}} - g}} = \frac{{{_tex_num(y11_f, 1)}}}{{{_tex_pct(wv, 2)} - {_tex_pct(gv, 2)}}} = {tcur}{_tex_num(tv10_v, 1)}\text{{m}} \\ "
                    rf"\text{{(2) 折现至起点 PV}}(\text{{TV}}_{{10}}) &= \frac{{{_tex_num(tv10_v, 1)}}}{{(1 + {_tex_pct(wv, 2)})^{{10}}}} = \mathbf{{{tcur}{_tex_num(pv_tv, 1)}\text{{m}}}} \\ "
                    rf"\text{{(3) 终值占 EV 比例}} &= \frac{{{_tex_num(pv_tv, 1)}}}{{{_tex_num(ev_v, 1)}}} = \mathbf{{{_tex_pct(tv_sh, 1)}}} \end{{aligned}}"
                ),
                "text": f"{sk}情景终值现值 {cur}{_fnum(pv_tv, 1)}m ÷ EV {cur}{_fnum(ev_v, 1)}m = {_fpct(tv_sh, 1)}",
                "delta_vs_base": "" if sk == "基准" else ("终值现值 " + _delta_label(pv_tv, pv_tv_base_f, "millions", cur)),
            }
        else:
            tv_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="terminal_value",
        name="永续终值现值（PV of Terminal Value）",
        short_name="永续终值现值",
        category="增长与估值防线",
        node_type="derived",
        layer=3,
        branch="dcf",
        aliases=["终值占比", "终值现值", "永续终值", "终值", "TV_10", "TV"],
        definition="代表第 11 年至永续全部自由现金流打包折现回预测起点的现值；其占企业价值 EV 的比例越高，估值对 WACC 与永续 g 越敏感。",
        formula="TV_10 = 第 11 年 FCFF ÷ (WACC − g)；终值现值 PV(TV_10) = TV_10 ÷ (1 + WACC)^10",
        formula_latex=r"\begin{aligned} \text{TV}_{10} &= \frac{\text{FCFF}_{11}}{\text{WACC} - g} = \frac{\text{EBIT}_{10}(1+g)(1-\tau)(1-\text{RI}_\infty)}{\text{WACC} - g} \\ \text{PV}(\text{TV}_{10}) &= \frac{\text{TV}_{10}}{(1 + \text{WACC})^{10}} \end{aligned}",
        current_value=tv_sc_vals["基准"],
        calculation=tv_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "fcff", "role": "第10年现金流基数"},
            {"id": "terminal_reinvestment", "role": "第11年永续再投资"},
            {"id": "wacc", "role": "折现率分母"},
            {"id": "g_term", "role": "永续增速分子/分母"},
        ],
        sc_table=tv_sc_vals if has_facts else {},
        scenario_values=tv_sc_vals,
        scenario_calculations=tv_sc_calcs,
        source="03_model.py → 03_valuation.md §2",
    )

    ret_prices_base = buy_prices.get("return_prices") or {}
    irr_inputs = [
        {"id": "nopat", "role": "10年盈利基数"},
        {"id": "debt_rate", "role": "债务利息扣减"},
        {"id": "payout_ratio", "role": "逐年每股分红"},
        {"id": "net_share_shrink", "role": "第10年股本与EPS"},
        {"id": "exit_pe", "role": "第10年退出倍数"},
        {"id": "current_price", "role": "期初买入成本"},
    ]
    if cash_int_active:
        irr_inputs.append({"id": "cash_interest_rate", "role": "现金利息增厚净利"})

    irr_sc_vals = _sc_dict("irr", lambda v: _fpct(v, 2)) if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    irr_base_f = base_sc.get("irr")
    irr_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        irr_v = sc.get("irr")
        eps10_v = sc.get("eps10")
        pe_v = sc.get("exit_pe")
        tp_v = sc.get("term_price")
        cdps_v = sc.get("cum_dps")
        rp_map = sc.get("buy_prices_by_return") or (ret_prices_base if sk == "基准" else {})
        if irr_v is not None and price is not None:
            t_hor = 10.0 - float(s_val or 0.0)
            rp_line = ""
            if rp_map:
                rp_line = (
                    rf" \\ \text{{(3) 10\%/12\%/15\% 最高买价}} &= {tcur}{_tex_num(rp_map.get('10%'), 2)} \;/\; {tcur}{_tex_num(rp_map.get('12%'), 2)} \;/\; {tcur}{_tex_num(rp_map.get('15%'), 2)}"
                )
            irr_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} \text{{(1) 第10年末股价 }} P_{{10}} &= \text{{EPS}}_{{10}} \times \text{{PE}}_{{10}} = {tcur}{_tex_num(eps10_v, 2)} \times {float(pe_v or 0):.1f} = {tcur}{_tex_num(tp_v, 2)} \\ "
                    rf"\text{{(2) 解折现方程 }} {tcur}{_tex_num(price, 2)} &= \sum_{{k=1}}^{{10}} \frac{{\text{{DPS}}_k}}{{(1+\text{{IRR}})^{{t_k}}}} + \frac{{{_tex_num(tp_v, 2)}}}{{(1+\text{{IRR}})^{{{t_hor:.2f}}}}} \quad (\sum \text{{DPS}} = {tcur}{_tex_num(cdps_v, 2)}) \\ "
                    rf"&\implies \text{{IRR}}^{{(\text{{{sk}}})}} = \mathbf{{{_tex_pct(irr_v, 2)}}}{rp_line} \end{{aligned}}"
                ),
                "text": f"{sk}情景现价 {cur}{_fnum(price, 2)} 买入，10 年累计分红 {cur}{_fnum(cdps_v, 2)} + 第 10 年股价 {cur}{_fnum(tp_v, 2)} → IRR = {_fpct(irr_v, 2)}",
                "delta_vs_base": "" if sk == "基准" else _delta_label(irr_v, irr_base_f, "pct_pt"),
            }
        else:
            irr_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="irr",
        name="10 年年化总回报率（IRR）",
        short_name="10年预期 IRR",
        category="股东回报与辅助法",
        node_type="derived",
        layer=3,
        branch="irr",
        aliases=["年化总回报IRR", "年化总回报", "10年IRR", "现价IRR", "IRR"],
        definition="以当前股价买入并持有 10 年，综合期间全部每股分红与第 10 年末卖出股价算出的年化复合收益率。",
        formula="当前股价 P₀ = Σ[每股分红_k ÷ (1 + IRR)^t_k] + 第 10 年末股价 P₁₀ ÷ (1 + IRR)^(10 − s)",
        formula_latex=r"P_0 = \sum_{k=1}^{10} \frac{\text{DPS}_k}{(1 + \text{IRR})^{t_k}} + \frac{P_{10}}{(1 + \text{IRR})^{10 - s}}",
        current_value=irr_sc_vals["基准"],
        calculation=irr_sc_calcs["基准"]["text"],
        inputs=irr_inputs,
        sc_table=irr_sc_vals if has_facts else {},
        scenario_values=irr_sc_vals,
        scenario_calculations=irr_sc_calcs,
        source="03_model.py（10年股东回报模型）→ 03_valuation.md §3 & §5.1",
    )

    rev_g = facts.get("reverse_g")
    rev_val_str = _fpct(rev_g, 2) if (has_facts and rev_g is not None) else "待阶段 3 计算"
    rev_tex = (
        rf"\text{{求解 }} V_{{\text{{DCF}}}}(g_{{1\text{{-}}10}} = g,\; \text{{RI}}_k = \tfrac{{g}}{{\text{{ROIIC}}_k}}) = P_0 = {tcur}{_tex_num(price, 2)} \implies g^* = \mathbf{{{_tex_pct(rev_g, 2)}}}"
        if (has_facts and rev_g is not None and price is not None)
        else ""
    )
    add_metric(
        mid="reverse_dcf",
        name="反向估值（市场隐含增长率）",
        short_name="反向估值隐含 g",
        category="增长与估值防线",
        node_type="derived",
        layer=3,
        branch="aux",
        aliases=["反向估值", "隐含10年统一营业利润增长", "隐含增长率"],
        definition="倒推当前市场股价隐含了未来 10 年多高的统一营业利润增速，用来判断市场预期是否透支。",
        formula="用 brentq 数值求解 g，使 DCF(未来 10 年统一增速 g，再投资率随 ROIIC 联动) = 当前股价",
        formula_latex=r"\text{Find } g^* \text{ s.t. } V_{\text{DCF}}\!\left(g_{1\text{-}10} = g^*,\; \text{RI}_k = \frac{g^* - g_{\text{exog}}}{\text{ROIIC}_k}\right) = P_0",
        current_value=rev_val_str,
        calculation=(
            f"使估值日 DCF 每股价值恰好等于当前股价 {cur}{_fnum(price, 2)} 的 10 年统一 EBIT 增速 = {_fpct(rev_g, 2)}（代回误差 < $0.01）"
            if (has_facts and rev_g is not None)
            else "待阶段 3 运行模型后生成"
        ),
        scenario_calculations=_uniform_sc_calc(rev_tex, f"当前股价隐含 10 年统一 EBIT 增速 = {rev_val_str}"),
        inputs=[
            {"id": "current_price", "role": "目标反推股价"},
            {"id": "ebit_norm", "role": "起点 EBIT"},
            {"id": "wacc", "role": "基准折现率"},
            {"id": "roiic", "role": "再投资率联动"},
            {"id": "g_term", "role": "基准永续增速"},
            {"id": "net_debt", "role": "股权桥接"},
            {"id": "shares0", "role": "稀释股数"},
            {"id": "ke", "role": "滚动至估值日"},
        ],
        source="03_model.py → 03_valuation.md §5",
    )

    eb_summary = _extract_equity_bond_summary(run_dir)
    eb_val_str = eb_summary or ("见 03_valuation.md §5.2" if has_facts else "待阶段 3 计算")
    eb_tex = (
        rf"\text{{税前盈利收益率（起点}} \to \text{{第10年）}} = \text{{{_tex_esc(eb_val_str)}}} \quad (\text{{对比 AAA 债 }} \text{{{_tex_esc(aaa_str)}}})"
        if eb_summary
        else ""
    )
    eb_tables = _extract_section_tables(run_dir / "03_valuation.md", r"5\.2|股权债券")
    eb_detail = (
        {
            "title": "股权债券法 3 期对照表（含等效债券资本化价值，来自 03_valuation.md §5.2）",
            "headers": eb_tables[0]["headers"],
            "rows": eb_tables[0]["rows"],
        }
        if eb_tables
        else None
    )
    add_metric(
        mid="equity_bond",
        name="税前盈利收益率（股权债券法）",
        short_name="税前盈利收益率",
        category="股东回报与辅助法",
        node_type="derived",
        layer=3,
        branch="aux",
        aliases=["股权债券法", "股权债券", "税前盈利收益率", "税前收益率"],
        definition="巴菲特经典的「股票即息票递增的长期债券」指标：用每股税前利润除以当前股价，衡量当前及未来第 5/10 年的税前盈利收益率并与 AAA 优质公司债比较。",
        formula="税前盈利收益率 = (税前利润 EBT_k ÷ 股本 N_k) ÷ 当前股价 P₀；等效债券资本化价值见下方明细表",
        formula_latex=r"y_{\text{pretax},k} = \frac{\text{EBT}_k / N_k}{P_0},\quad \text{超额利差}_k = y_{\text{pretax},k} - y_{\text{AAA}}",
        current_value=eb_val_str,
        calculation="分别计算当前、第 5 年、第 10 年的税前盈利收益率及相对 AAA 债超额利差；注意该法不扣除资本开支与终值风险，仅作辅助交叉验证。",
        scenario_calculations=_uniform_sc_calc(eb_tex, f"税前盈利收益率（当前 → 第10年）= {eb_val_str}"),
        inputs=[
            {"id": "ebt_norm", "role": "起点税前利润"},
            {"id": "ebit_growth", "role": "第5/10年增长推演"},
            {"id": "shares0", "role": "每股摊薄"},
            {"id": "current_price", "role": "买入成本分母"},
            {"id": "aaa_yield", "role": "AAA 债利差基准"},
        ],
        detail_table=eb_detail,
        source="03_valuation.md §5.2 · FRED AAA 优质公司债",
        url="https://fred.stlouisfed.org/series/BAMLC0A1CAAAEY",
    )

    # ---- Split Relative Valuation into Clean Single-Formula Nodes + Clean Summary Table ----
    rel_pe_rows: list[list[str]] = []
    rel_pe_vals: list[float] = []
    for it in (rel_hist_pe, rel_peer_pe):
        if it and it.get("implied_ps") is not None:
            v_ps = float(it["implied_ps"])
            rel_pe_vals.append(v_ps)
            vs_p = f"{float(it['vs_price_pct']) * 100:+.1f}%" if it.get("vs_price_pct") is not None else "—"
            rel_pe_rows.append([
                str(it.get("label", "")),
                f"{cur}{_fnum(it.get('metric'), 2)}/股",
                f"{float(it['multiple']):.2f}x",
                f"{cur}{v_ps:,.2f}",
                vs_p,
            ])
    rel_pe_val_str = (
        f"{cur}{min(rel_pe_vals):,.2f}–{cur}{max(rel_pe_vals):,.2f}"
        if len(rel_pe_vals) >= 2
        else (f"{cur}{rel_pe_vals[0]:,.2f}" if rel_pe_vals else "待阶段 3 计算")
    )
    rel_pe_tex_lines: list[str] = []
    if rel_hist_pe and rel_hist_pe.get("implied_ps") is not None:
        rel_pe_tex_lines.append(
            rf"V_{{\text{{历史PE}}}} &= {tcur}{_tex_num(rel_hist_pe.get('metric'), 2)} \times {float(rel_hist_pe['multiple']):.2f}\text{{x}} = \mathbf{{{tcur}{_tex_num(rel_hist_pe['implied_ps'], 2)}}}"
        )
    if rel_peer_pe and rel_peer_pe.get("implied_ps") is not None:
        rel_pe_tex_lines.append(
            rf"V_{{\text{{同业PE}}}} &= {tcur}{_tex_num(rel_peer_pe.get('metric'), 2)} \times {float(rel_peer_pe['multiple']):.2f}\text{{x}} = \mathbf{{{tcur}{_tex_num(rel_peer_pe['implied_ps'], 2)}}}"
        )
    rel_pe_tex = (
        r"\begin{aligned} " + r" \\ ".join(rel_pe_tex_lines) + r" \end{aligned}"
        if rel_pe_tex_lines
        else ""
    )
    add_metric(
        mid="rel_pe_val",
        name="PE 隐含价值（历史 / 同业 PE 倍数）",
        short_name="PE 隐含价值",
        category="市场估值倍数",
        node_type="derived",
        layer=2,
        branch="aux",
        aliases=["PE隐含价值", "历史PE隐含价值", "同业PE隐含价值"],
        definition="分别用目标公司每股收益（EPS）乘以自身历史 PE 中位数与可比同业远期 PE 中位数，测算市场按盈利倍数定价时的隐含股价。",
        formula="PE 隐含价值 = 每股收益 EPS × 参考 PE 中位数（历史 PE 中位 / 同业远期 PE 中位）",
        formula_latex=r"V_{\text{PE}} = \text{EPS} \times \text{PE}_{\text{hist,med}},\quad V_{\text{peer,PE}} = \text{EPS}_1 \times \text{PE}_{\text{peer,fwd}}",
        current_value=rel_pe_val_str,
        calculation=f"历史/同业 PE 倍数隐含每股价值 = {rel_pe_val_str}",
        scenario_calculations=_uniform_sc_calc(rel_pe_tex, f"PE 隐含每股价值 = {rel_pe_val_str}"),
        inputs=[
            {"id": "eps", "role": "每股盈利基数"},
            {"id": "hist_pe_med", "role": "自身历史 PE 锚"},
            {"id": "peer_fwd_pe_med", "role": "可比同业远期 PE 锚"},
        ],
        detail_table=(
            {
                "title": "PE 倍数隐含每股价值明细（来自 03_facts.json）",
                "headers": ["参考口径", "所用 EPS 基数", "参考 PE 倍数", "隐含每股价值", "相对现价"],
                "rows": rel_pe_rows,
            }
            if rel_pe_rows
            else None
        ),
        source="01_data.md §7 & 03_valuation.md §5.3",
    )

    ev_ebit_imp_ps = float(rel_peer_evebit["implied_ps"]) if (rel_peer_evebit and rel_peer_evebit.get("implied_ps") is not None) else None
    rel_evebit_val_str = f"{cur}{ev_ebit_imp_ps:,.2f}" if ev_ebit_imp_ps is not None else "待阶段 3 计算"
    rel_evebit_tex = (
        rf"\begin{{aligned}} \text{{隐含 EV}} &= {tcur}{_tex_num(rel_peer_evebit.get('metric'), 1)}\text{{m}} \times {float(rel_peer_evebit['multiple']):.2f}\text{{x}} = {tcur}{_tex_num(rel_peer_evebit.get('implied_ev'), 1)}\text{{m}} \\ "
        rf"V_{{\text{{EV/EBIT}}}} &= \frac{{{_tex_num(rel_peer_evebit.get('implied_ev'), 1)} - {_tex_num(nd, 1)}}}{{{_tex_num(shares0, 1)}}} = \mathbf{{{tcur}{_tex_num(ev_ebit_imp_ps, 2)}}} \end{{aligned}}"
        if (rel_peer_evebit and ev_ebit_imp_ps is not None and shares0)
        else ""
    )
    add_metric(
        mid="rel_ev_ebit_val",
        name="EV/EBIT 隐含价值（同业无杠杆倍数）",
        short_name="EV/EBIT 隐含价值",
        category="市场估值倍数",
        node_type="derived",
        layer=2,
        branch="aux",
        aliases=["EV/EBIT隐含价值", "同业EV/EBIT隐含价值"],
        definition="用正常化营业利润（EBIT）乘以可比同业 EV/EBIT 中位数得出隐含企业价值，扣除净负债并除以总股本得到的无杠杆横向估值；因剔除了资本结构差异，通常比同业 PE 更稳健。",
        formula="EV/EBIT 隐含价值 = (正常化 EBIT × 同业 EV/EBIT 中位数 − 净负债 + 非经营资产) ÷ 稀释股数",
        formula_latex=r"V_{\text{EV/EBIT}} = \frac{\text{EBIT}_0 \times (\text{EV/EBIT})_{\text{peer}} - \text{净负债} + \text{非经营资产}}{N_0}",
        current_value=rel_evebit_val_str,
        calculation=(
            f"同业 EV/EBIT 中位数 {float(rel_peer_evebit['multiple']):.2f}x → 隐含 EV {cur}{_fnum(rel_peer_evebit.get('implied_ev'), 1)}m → 股权桥接后每股 {rel_evebit_val_str}"
            if (rel_peer_evebit and ev_ebit_imp_ps is not None)
            else "待阶段 3 运行模型后生成"
        ),
        scenario_calculations=_uniform_sc_calc(rel_evebit_tex, f"同业 EV/EBIT 隐含每股价值 = {rel_evebit_val_str}"),
        inputs=[
            {"id": "ebit_norm", "role": "正常化 EBIT 基数"},
            {"id": "peer_ev_ebit_med", "role": "同业 EV/EBIT 中位数"},
            {"id": "net_debt", "role": "EV→股权桥接"},
            {"id": "shares0", "role": "换算每股"},
        ],
        source="01_data.md §7 & 03_valuation.md §5.3",
    )

    rel_summary = _extract_relative_val_summary(run_dir, facts if has_facts else None)
    rel_val_str = rel_summary or ("见 03_valuation.md §5.3" if has_facts else "待阶段 3 计算")
    rel_all_rows: list[list[str]] = []
    for it in rel_items:
        lbl = str(it.get("label", ""))
        mult = it.get("multiple")
        met = it.get("metric")
        imp = it.get("implied_ps")
        vs_p = it.get("vs_price_pct")
        kind = str(it.get("kind", ""))
        if imp is None:
            rel_all_rows.append([lbl, "—", "N/A", "N/A", "样本不足/缺失"])
            continue
        met_s = f"{cur}{_fnum(met, 1)}m" if kind == "ev" else f"{cur}{_fnum(met, 2)}/股"
        mult_s = f"{float(mult):.2f}x" if mult is not None else "—"
        vs_s = f"{float(vs_p) * 100:+.1f}%" if vs_p is not None else "—"
        rel_all_rows.append([lbl, met_s, mult_s, f"{cur}{float(imp):,.2f}", vs_s])

    rel_tex = (
        rf"V_{{\text{{全部相对估值区间}}}} = \text{{{_tex_esc(rel_val_str)}}}\quad (\text{{详见下方逐项拆解表与 3B 采信裁决}})"
        if rel_summary
        else ""
    )
    add_metric(
        mid="relative_val",
        name="相对估值汇总对比（总览表）",
        short_name="相对估值汇总",
        category="股东回报与辅助法",
        node_type="derived",
        layer=3,
        branch="aux",
        aliases=["相对估值法", "相对估值"],
        definition="汇总展示历史 PE、同业远期 PE、历史/同业 P/FCF、同业 EV/EBIT、EV/收入与 PEG/PEGY 全部子倍数的隐含股价对比；单一公式计算请点击下方「PE 隐含价值」或「EV/EBIT 隐含价值」卡片。",
        formula="汇总对比卡片（非单一公式）：包含股权倍数（PE / P-FCF）、企业价值倍数（EV/EBIT / EV-收入）与成长倍数（PEG / PEGY）三组独立测算",
        formula_latex=r"\text{相对估值总览} = \left\{V_{\text{PE}},\; V_{\text{EV/EBIT}},\; V_{\text{P/FCF}},\; V_{\text{PEG=1}}\right\}",
        current_value=rel_val_str,
        calculation="区间跨度大通常因为部分子倍数在当前周期或同业结构下失真（如 Capex 峰期的 P/FCF）；请结合下方逐项明细表与 03b_critique.md 辨别哪些有效、哪些弃用。",
        scenario_calculations=_uniform_sc_calc(rel_tex, f"相对估值全部子项区间 = {rel_val_str}"),
        inputs=[
            {"id": "rel_pe_val", "role": "股权倍数：PE 隐含价"},
            {"id": "rel_ev_ebit_val", "role": "无杠杆倍数：EV/EBIT 隐含价"},
        ],
        detail_table=(
            {
                "title": "相对估值全部子倍数逐项拆解（来自 03_facts.json）",
                "headers": ["子方法 / 倍数口径", "所用经营基数", "参考倍数", "隐含每股价值", "相对现价"],
                "rows": rel_all_rows,
            }
            if rel_all_rows
            else None
        ),
        source="01_data.md §7 & 03_valuation.md §5.3 · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    # ============================================================
    # Layer 4: 企业价值 EV
    # ============================================================
    ev_sc_vals = _sc_dict("ev", lambda v: f"{cur}{_fnum(v, 1)}m") if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    ev_base_f = base_sc.get("ev")
    ev_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        pv_f = sc.get("pv_fcff")
        pv_t = sc.get("pv_tv")
        ev_v = sc.get("ev")
        tv_sh = sc.get("tv_share")
        if ev_v is not None and pv_f is not None and pv_t is not None:
            fcff_sh = 1.0 - float(tv_sh) if tv_sh is not None else (float(pv_f) / float(ev_v) if ev_v else 0.0)
            ev_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} \text{{EV}}^{{(\text{{{sk}}})}} &= \text{{PV}}(\text{{FCFF}}_{{1\text{{-}}10}}) + \text{{PV}}(\text{{TV}}_{{10}}) \\ "
                    rf"&= {tcur}{_tex_num(pv_f, 1)}\text{{m}} + {tcur}{_tex_num(pv_t, 1)}\text{{m}} = \mathbf{{{tcur}{_tex_num(ev_v, 1)}\text{{m}}}} \\ "
                    rf"\text{{结构占比}} &= \text{{预测期 }}{_tex_pct(fcff_sh, 1)} + \text{{终值 }}{_tex_pct(tv_sh, 1)} \end{{aligned}}"
                ),
                "text": f"{sk}情景预测期现值 {_fnum(pv_f, 1)}m + 终值现值 {_fnum(pv_t, 1)}m = EV {cur}{_fnum(ev_v, 1)}m（终值占 {_fpct(tv_sh, 1)}）",
                "delta_vs_base": "" if sk == "基准" else _delta_label(ev_v, ev_base_f, "millions", cur),
            }
        else:
            ev_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="ev",
        name="企业价值（Enterprise Value, EV）",
        short_name="企业价值 EV",
        category="折现率与桥接",
        node_type="derived",
        layer=4,
        branch="dcf",
        aliases=["企业价值", "隐含EV", "EV"],
        definition="公司全部核心经营业务的总价值（不含非经营性现金与债务归属划分）。",
        formula="EV = 前 10 年 FCFF 折现现值 + 第 10 年永续终值现值",
        formula_latex=r"\text{EV} = \sum_{k=1}^{10} \frac{\text{FCFF}_k}{(1 + \text{WACC})^{k - 0.5}} + \frac{\text{TV}_{10}}{(1 + \text{WACC})^{10}}",
        current_value=ev_sc_vals["基准"],
        calculation=ev_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "fcff", "role": "前10年自由现金流"},
            {"id": "wacc", "role": "折现率"},
            {"id": "terminal_value", "role": "永续终值现值"},
        ],
        sc_table=ev_sc_vals if has_facts else {},
        scenario_values=ev_sc_vals,
        scenario_calculations=ev_sc_calcs,
        source="03_model.py → 03_valuation.md §2",
    )

    # ============================================================
    # Layer 5: 估值日股权价值与每股内在价值 (DCF)
    # ============================================================
    eq_sc_vals = _sc_dict("per_share", lambda v: f"{cur}{_fnum(v, 2)}/股") if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    ps_base_f = base_sc.get("per_share")
    eq_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        ev_v = sc.get("ev")
        eq_val = sc.get("eq_val")
        ps_v = sc.get("per_share")
        ke_v = sc.get("ke")
        if ev_v is not None and eq_val is not None and ps_v is not None and shares0 is not None:
            nd_f = float(nd or 0.0)
            non_op_f = float(non_op or 0.0)
            eq0_v = sc.get("eq0")
            if eq0_v is None:
                eq0_v = float(ev_v) - nd_f + non_op_f
            s_f = float(s_val or 0.0)
            ke_f = float(ke_v or 0.0)
            eq_rolled = float(eq0_v) * ((1.0 + ke_f) ** s_f)
            div_ded = sc.get("div_deduction_total")
            if div_ded is None:
                div_ded = max(0.0, eq_rolled - float(eq_val))
            nd_sign = f"- {_tex_num(nd_f, 1)}" if nd_f >= 0 else f"- (-{_tex_num(abs(nd_f), 1)})"
            eq_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} "
                    rf"\text{{(1) 财报日股权价值 }} E_0 &= \text{{EV}} - \text{{净负债}} + \text{{非经营资产}} \\ "
                    rf"&= {_tex_num(ev_v, 1)} {nd_sign} + {_tex_num(non_op_f, 1)} = {tcur}{_tex_num(eq0_v, 1)}\text{{m}} \\ "
                    rf"\text{{(2) 滚动至估值日（}} s = \tfrac{{{s_days}}}{{365}} = {s_f:.4f}\text{{ 年）}} &= {_tex_num(eq0_v, 1)} \times (1 + {_tex_pct(ke_f, 2)})^{{{s_f:.4f}}} = {tcur}{_tex_num(eq_rolled, 1)}\text{{m}} \\ "
                    rf"\text{{(3) 扣除期间已付分红滚动额}} &= {_tex_num(eq_rolled, 1)} - {_tex_num(div_ded, 1)} = {tcur}{_tex_num(eq_val, 1)}\text{{m}} \\ "
                    rf"\text{{(4) 每股内在价值}} &= \frac{{{tcur}{_tex_num(eq_val, 1)}\text{{m}}}}{{{_tex_num(shares0, 1)}\text{{m 股}}}} = \mathbf{{{tcur}{_tex_num(ps_v, 2)}/\text{{股}}}} "
                    rf"\end{{aligned}}"
                ),
                "text": (
                    f"{sk}情景：财报日股权价值 {cur}{_fnum(eq0_v, 1)}m → 按 Ke {_fpct(ke_f, 2)} 滚动（{start_date} → {price_date} = {s_f:.4f} 年）得 {cur}{_fnum(eq_rolled, 1)}m"
                    f" → 扣除期间分红 {cur}{_fnum(div_ded, 1)}m 得 {cur}{_fnum(eq_val, 1)}m ÷ {_fnum(shares0, 1)}m 股 = {cur}{_fnum(ps_v, 2)}/股"
                ),
                "delta_vs_base": "" if sk == "基准" else _delta_label(ps_v, ps_base_f, "currency", cur),
            }
        else:
            eq_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="equity_value",
        name="估值日股权价值与每股内在价值",
        short_name="每股内在价值 (DCF)",
        category="折现率与桥接",
        node_type="derived",
        layer=5,
        branch="dcf",
        aliases=["估值日股权价值", "财报日股权价值", "股权价值", "每股内在价值", "每股价值"],
        definition="将财报日股权价值按股权资本成本 Ke 滚动至最新交易日并扣除期间已付分红后，除以总股本得到的每股内在价值。",
        formula="估值日股权价值 = (EV − 净负债 + 非经营资产) × (1 + Ke)^s − 期间已付分红滚动额；每股内在价值 = 估值日股权价值 ÷ 股本",
        formula_latex=r"\begin{aligned} E_{\text{val}} &= \left(\text{EV} - \text{净负债} + \text{非经营资产}\right)\cdot(1 + K_e)^{s} - \text{期间已付分红滚动额} \\ V_{\text{per share}} &= \frac{E_{\text{val}}}{N_0} \end{aligned}",
        current_value=eq_sc_vals["基准"],
        calculation=eq_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "ev", "role": "核心经营企业价值"},
            {"id": "net_debt", "role": "扣除净负债/加非经营资产"},
            {"id": "ke", "role": "滚动 s 年至估值日"},
            {"id": "shares0", "role": "除以稀释股数"},
        ],
        sc_table=_sc_dict("per_share", lambda v: f"{cur}{_fnum(v, 2)}"),
        scenario_values=eq_sc_vals,
        scenario_calculations=eq_sc_calcs,
        source="03_model.py → 03_valuation.md §2",
    )

    # ============================================================
    # Layer 6: 安全边际与防线价
    # ============================================================
    mos_sc_vals = _sc_dict("current_mos", lambda v: f"当前 {_fpct(v, 1)}") if has_facts else {k: "待阶段 3 计算" for k in SCENARIO_KEYS}
    mos_base_f = base_sc.get("current_mos")
    mos_sc_calcs: dict[str, dict[str, str]] = {}
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        ps_v = sc.get("per_share")
        cmos = sc.get("current_mos")
        if ps_v is not None and price is not None and cmos is not None:
            p20 = float(ps_v) * 0.80
            p30 = float(ps_v) * 0.70
            p40 = float(ps_v) * 0.60
            mos_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} \text{{当前安全边际}}^{{(\text{{{sk}}})}} &= 1 - \frac{{P_0}}{{V}} = 1 - \frac{{{_tex_num(price, 2)}}}{{{_tex_num(ps_v, 2)}}} = \mathbf{{{_tex_pct(cmos, 1)}}} \\ "
                    rf"\text{{20\% / 30\% / 40\% 防线价}} &= {tcur}{_tex_num(p20, 2)} \;/\; {tcur}{_tex_num(p30, 2)} \;/\; {tcur}{_tex_num(p40, 2)} \end{{aligned}}"
                ),
                "text": f"{sk}情景：1 − {cur}{_fnum(price, 2)} ÷ {cur}{_fnum(ps_v, 2)} = {_fpct(cmos, 1)}；20%/30%/40% 防线 = {cur}{_fnum(p20, 2)} / {cur}{_fnum(p30, 2)} / {cur}{_fnum(p40, 2)}",
                "delta_vs_base": "" if sk == "基准" else _delta_label(cmos, mos_base_f, "pct_pt"),
            }
        else:
            mos_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    t_ret_num = float(buy_prices.get("target_return_pct") or 10.0)
    t_mos_num = float(buy_prices.get("margin_of_safety_pct") or 30.0)
    t_ret = f"{t_ret_num:g}%"
    t_mos = f"{t_mos_num:g}%"
    t_ret_tex = f"{t_ret_num:g}" + r"\%"
    t_mos_tex = f"{t_mos_num:g}" + r"\%"

    add_metric(
        mid="margin_of_safety",
        name="当前安全边际（Margin of Safety）",
        short_name="当前安全边际",
        category="增长与估值防线",
        node_type="derived",
        layer=6,
        branch="decision",
        aliases=["当前安全边际", "安全边际"],
        definition="衡量当前市场股价较基准每股内在价值的折价百分比；正值表示现价低于内在价值，负值表示现价高于内在价值。",
        formula="当前安全边际 MoS = 1 − 当前股价 ÷ 每股内在价值",
        formula_latex=r"\text{MoS} = 1 - \frac{P_0}{V_{\text{per share}}}",
        current_value=mos_sc_vals["基准"],
        calculation=mos_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "equity_value", "role": "每股内在价值"},
            {"id": "current_price", "role": "对比当前市场价"},
        ],
        sc_table=_sc_dict("current_mos", lambda v: _fpct(v, 1)),
        scenario_values=mos_sc_vals,
        scenario_calculations=mos_sc_calcs,
        source="03_model.py → 03_valuation.md §3 & §4",
    )

    mos_bp_sc_vals: dict[str, str] = {}
    mos_bp_sc_calcs: dict[str, dict[str, str]] = {}
    mos_bp_base_f = (buy_prices.get("mos_prices") or {}).get(t_mos)
    for sk in SCENARIO_KEYS:
        ps_v = sc_map[sk].get("per_share")
        mos_p = (buy_prices.get("mos_prices") or {}).get(t_mos) if sk == "基准" else (
            float(ps_v) * (1.0 - t_mos_num / 100.0) if ps_v is not None else None
        )
        if mos_p is not None and ps_v is not None:
            p20 = float(ps_v) * 0.80
            p30 = float(ps_v) * 0.70
            p40 = float(ps_v) * 0.60
            mos_bp_sc_vals[sk] = f"{cur}{_fnum(mos_p, 2)}"
            mos_bp_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} P_{{\text{{MoS}}}}^{{(\text{{{sk}}})}}({t_mos_tex}) &= V_{{\text{{per share}}}} \times (1 - {t_mos_tex}) = {tcur}{_tex_num(ps_v, 2)} \times {1.0 - t_mos_num / 100.0:.2f} = \mathbf{{{tcur}{_tex_num(mos_p, 2)}}} \\ "
                    rf"\text{{20\% / 30\% / 40\% 防线}} &= {tcur}{_tex_num(p20, 2)} \;/\; {tcur}{_tex_num(p30, 2)} \;/\; {tcur}{_tex_num(p40, 2)} \end{{aligned}}"
                ),
                "text": f"{sk}情景 {t_mos} 安全边际买价 = {cur}{_fnum(mos_p, 2)}（20%/30%/40% 防线：{cur}{_fnum(p20, 2)} / {cur}{_fnum(p30, 2)} / {cur}{_fnum(p40, 2)}）",
                "delta_vs_base": "" if sk == "基准" else _delta_label(mos_p, mos_bp_base_f, "currency", cur),
            }
        else:
            mos_bp_sc_vals[sk] = "待阶段 3 计算"
            mos_bp_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="mos_buy_price",
        name=f"安全边际买价（{t_mos} 防线）",
        short_name="安全边际买价",
        category="增长与估值防线",
        node_type="derived",
        layer=6,
        branch="decision",
        aliases=["安全边际价格", "安全边际买价", "防线价格", "防线"],
        definition=f"在 DCF 每股内在价值基础上预留 {t_mos} 安全折扣后对应的最高买入价，用来防范基本面预测看错的下行风险。",
        formula=f"{t_mos} 安全边际买价 = 每股内在价值 × (1 − {t_mos})",
        formula_latex=rf"P_{{\text{{MoS}}}}({t_mos_tex}) = V_{{\text{{per share}}}} \times (1 - {t_mos_tex})",
        current_value=mos_bp_sc_vals["基准"],
        calculation=mos_bp_sc_calcs["基准"]["text"],
        inputs=[{"id": "equity_value", "role": "DCF 每股内在价值"}],
        sc_table=mos_bp_sc_vals if has_facts else {},
        scenario_values=mos_bp_sc_vals,
        scenario_calculations=mos_bp_sc_calcs,
        source="03_model.py → 03_valuation.md §4",
    )

    ret_bp_sc_vals: dict[str, str] = {}
    ret_bp_sc_calcs: dict[str, dict[str, str]] = {}
    ret_bp_base_f = ret_prices_base.get(t_ret)
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        rp_map = sc.get("buy_prices_by_return") or (ret_prices_base if sk == "基准" else {})
        ret_p = rp_map.get(t_ret)
        tp_v = sc.get("term_price")
        cdps_v = sc.get("cum_dps")
        if ret_p is not None:
            t_hor = 10.0 - float(s_val or 0.0)
            ret_bp_sc_vals[sk] = f"{cur}{_fnum(ret_p, 2)}"
            ret_bp_sc_calcs[sk] = {
                "latex": (
                    rf"\begin{{aligned}} P_{{\text{{buy}}}}^{{(\text{{{sk}}})}}({t_ret_tex}) &= \sum_{{k=1}}^{{10}} \frac{{\text{{DPS}}_k}}{{(1 + {t_ret_tex})^{{t_k}}}} + \frac{{{_tex_num(tp_v, 2)}}}{{(1 + {t_ret_tex})^{{{t_hor:.2f}}}}} = \mathbf{{{tcur}{_tex_num(ret_p, 2)}}} \\ "
                    rf"\text{{10\% / 12\% / 15\% 买价}} &= {tcur}{_tex_num(rp_map.get('10%'), 2)} \;/\; {tcur}{_tex_num(rp_map.get('12%'), 2)} \;/\; {tcur}{_tex_num(rp_map.get('15%'), 2)} \end{{aligned}}"
                ),
                "text": f"{sk}情景 {t_ret} 目标年化回报最高买价 = {cur}{_fnum(ret_p, 2)}（累计分红 {cur}{_fnum(cdps_v, 2)}，第10年末价 {cur}{_fnum(tp_v, 2)}）",
                "delta_vs_base": "" if sk == "基准" else _delta_label(ret_p, ret_bp_base_f, "currency", cur),
            }
        else:
            ret_bp_sc_vals[sk] = "待阶段 3 计算"
            ret_bp_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="return_buy_price",
        name=f"目标回报最高买价（{t_ret} IRR）",
        short_name="目标回报买价",
        category="股东回报与辅助法",
        node_type="derived",
        layer=6,
        branch="irr",
        aliases=["目标回报买价", "最高买入价", "收益率买入价", "目标回报"],
        definition=f"在 10 年股东回报模型中，将未来 10 年每股分红与第 10 年末卖出股价直接按目标年化收益率（{t_ret}）折现回今日得出的最高买入价。",
        formula=f"目标回报最高买价 P_buy({t_ret}) = Σ[每股分红_k ÷ (1 + {t_ret})^t_k] + 第 10 年末股价 P₁₀ ÷ (1 + {t_ret})^(10 − s)",
        formula_latex=rf"P_{{\text{{buy}}}}({t_ret_tex}) = \sum_{{k=1}}^{{10}} \frac{{\text{{DPS}}_k}}{{(1 + {t_ret_tex})^{{t_k}}}} + \frac{{P_{{10}}}}{{(1 + {t_ret_tex})^{{10 - s}}}}",
        current_value=ret_bp_sc_vals["基准"],
        calculation=ret_bp_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "irr", "role": "10年股东回报路径"},
            {"id": "payout_ratio", "role": "逐年每股分红 DPS"},
            {"id": "exit_pe", "role": "第10年退出股价 P₁₀"},
            {"id": "net_share_shrink", "role": "股本缩减增厚 EPS"},
        ],
        sc_table=ret_bp_sc_vals if has_facts else {},
        scenario_values=ret_bp_sc_vals,
        scenario_calculations=ret_bp_sc_calcs,
        source="03_model.py（10年股东回报模型）→ 03_valuation.md §4",
    )

    # ============================================================
    # Layer 7: 最终买入价上限
    # ============================================================

    cap_sc_vals: dict[str, str] = {}
    cap_sc_calcs: dict[str, dict[str, str]] = {}
    cap_base_f = buy_prices.get("buy_cap")
    for sk in SCENARIO_KEYS:
        sc = sc_map[sk]
        ps_v = sc.get("per_share")
        mos_p = (buy_prices.get("mos_prices") or {}).get(t_mos) if sk == "基准" else (float(ps_v) * (1.0 - t_mos_num / 100.0) if ps_v is not None else None)
        rp_map = sc.get("buy_prices_by_return") or (ret_prices_base if sk == "基准" else {})
        ret_p = rp_map.get(t_ret)
        cap_v = buy_prices.get("buy_cap") if sk == "基准" else (
            min(float(mos_p), float(ret_p))
            if (mos_p is not None and ret_p is not None)
            else mos_p
        )
        if cap_v is not None:
            cap_sc_vals[sk] = f"{cur}{_fnum(cap_v, 2)}"
            if ret_p is not None and mos_p is not None:
                cap_sc_calcs[sk] = {
                    "latex": (
                        rf"\begin{{aligned}} P_{{\text{{买上限}}}}^{{(\text{{{sk}}})}} &= \min\!\left(P_{{\text{{回报}}}}({t_ret_tex}),\; P_{{\text{{安全边际}}}}({t_mos_tex})\right) \\ "
                        rf"&= \min\!\left({tcur}{_tex_num(ret_p, 2)},\; {tcur}{_tex_num(mos_p, 2)}\right) = \mathbf{{{tcur}{_tex_num(cap_v, 2)}}} \end{{aligned}}"
                    ),
                    "text": f"{sk}情景：min({t_ret} 目标回报买价 {cur}{_fnum(ret_p, 2)}, {t_mos} 安全边际价 {cur}{_fnum(mos_p, 2)}) = {cur}{_fnum(cap_v, 2)}",
                    "delta_vs_base": "" if sk == "基准" else _delta_label(cap_v, cap_base_f, "currency", cur),
                }
            else:
                cap_sc_calcs[sk] = {
                    "latex": rf"P_{{\text{{安全边际}}}}^{{(\text{{{sk}}})}}({t_mos_tex}) = {tcur}{_tex_num(ps_v, 2)} \times (1 - {t_mos_tex}) = \mathbf{{{tcur}{_tex_num(cap_v, 2)}}}",
                    "text": f"{sk}情景 {t_mos} 安全边际对应参考买价 = {cur}{_fnum(cap_v, 2)}",
                    "delta_vs_base": "" if sk == "基准" else _delta_label(cap_v, cap_base_f, "currency", cur),
                }
        else:
            cap_sc_vals[sk] = "待阶段 3 计算"
            cap_sc_calcs[sk] = {"latex": "", "text": "待阶段 3 运行模型后生成", "delta_vs_base": ""}

    add_metric(
        mid="buy_cap",
        name="最终买入价上限",
        short_name="最终买入价上限",
        category="增长与估值防线",
        node_type="derived",
        layer=7,
        branch="decision",
        aliases=["买入价上限", "买入上限"],
        definition="结合「防看错（DCF 安全边际）」与「锁收益（股东回报目标 IRR）」两条独立防线，取更严格（更低）者作为最高可买入价格。",
        formula=f"买入价上限 = min({t_ret} 目标回报最高买价, {t_mos} 安全边际价格)",
        formula_latex=rf"P_{{\text{{buy-cap}}}} = \min\!\left(P_{{\text{{buy}}}}({t_ret_tex}),\; P_{{\text{{MoS}}}}({t_mos_tex})\right)",
        current_value=cap_sc_vals["基准"],
        calculation=cap_sc_calcs["基准"]["text"],
        inputs=[
            {"id": "mos_buy_price", "role": f"{t_mos} 安全边际买价"},
            {"id": "return_buy_price", "role": f"{t_ret} 目标回报买价"},
        ],
        sc_table=cap_sc_vals if has_facts else {},
        scenario_values=cap_sc_vals,
        scenario_calculations=cap_sc_calcs,
        source="03_model.py → 03_valuation.md §4",
    )

    active_metrics, edges = _finalize_dag(metrics)
    _enrich_formula_symbols(active_metrics)

    return {
        "run_id": run_dir.name,
        "route": str(facts.get("route") or "A"),
        "company": company,
        "ticker": ticker,
        "currency": currency,
        "has_valuation": has_facts,
        "layer_labels": [
            "底层输入 (事实/假设)",
            "一级合成",
            "核心驱动",
            "终值与多法估值",
            "企业价值",
            "每股内在价值",
            "安全边际防线",
            "最终买入决策",
        ],
        "metrics": active_metrics,
        "edges": edges,
    }


METRIC_DEFAULT_SYMBOL: dict[str, str] = {
    "ebit_norm": r"\text{EBIT}_0",
    "ni_pretax_norm": r"\text{NI}_0",
    "ebt_norm": r"\text{EBT}_0",
    "shares0": r"N_0",
    "current_price": r"P_0",
    "net_debt": r"\text{净负债}",
    "rf": r"R_f",
    "erp": r"\text{ERP}",
    "beta": r"\beta_{\text{adj}}",
    "aaa_yield": r"y_{\text{AAA}}",
    "ebit_growth": r"g_k",
    "exog_growth": r"g_{\text{exog}}",
    "tax_rate": r"\tau",
    "reinvestment_rate": r"\text{RI}_k",
    "roiic": r"\text{ROIIC}",
    "g_term": r"g",
    "debt_rate": r"K_d",
    "target_capital": r"w_D",
    "target_leverage": r"D/\text{EBIT}",
    "payout_ratio": r"\text{Payout}",
    "sbc_dilution": r"d_{\text{SBC}}",
    "exit_pe": r"\text{PE}_{10}",
    "cash_interest_rate": r"r_{\text{cash}}",
    "market_cap": r"\text{总市值}",
    "eps": r"\text{EPS}",
    "dividend_yield": r"\text{股息率}",
    "hist_pe_med": r"\text{PE}_{\text{hist,med}}",
    "peer_fwd_pe_med": r"\text{PE}_{\text{peer,fwd}}",
    "peer_ev_ebit_med": r"(\text{EV/EBIT})_{\text{peer}}",
    "ke": r"K_e",
    "nopat": r"\text{NOPAT}_k",
    "terminal_reinvestment": r"\text{RI}_\infty",
    "pe_ratio": r"\text{PE}",
    "peg_ratio": r"\text{PEG}",
    "p_fcf": r"\text{P/FCF}",
    "ev_ebit": r"\text{EV/EBIT}",
    "wacc": r"\text{WACC}",
    "fcff": r"\text{FCFF}_k",
    "net_share_shrink": r"r_{\text{缩股}}",
    "terminal_value": r"\text{TV}_{10}",
    "irr": r"\text{IRR}",
    "reverse_dcf": r"g^*",
    "equity_bond": r"y_{\text{pretax},k}",
    "rel_pe_val": r"V_{\text{PE}}",
    "rel_ev_ebit_val": r"V_{\text{EV/EBIT}}",
    "relative_val": r"V_{\text{相对}}",
    "ev": r"\text{EV}",
    "equity_value": r"V_{\text{per share}}",
    "margin_of_safety": r"\text{MoS}",
    "mos_buy_price": r"P_{\text{MoS}}",
    "return_buy_price": r"P_{\text{buy}}",
    "buy_cap": r"P_{\text{buy-cap}}",
}

# Contextual (parent_metric_id, input_metric_id) -> (badge_latex, [exact tokens in parent's formula_latex RHS])
FORMULA_INPUT_SYMBOLS: dict[tuple[str, str], tuple[str, list[str]]] = {
    ("equity_bond", "ebt_norm"): (r"\text{EBT}_k", [r"\text{EBT}_k"]),
    ("equity_bond", "ebit_growth"): (r"g_k \to \text{EBT}_k", [r"\text{EBT}_k"]),
    ("equity_bond", "shares0"): (r"N_k", [r"N_k"]),
    ("equity_bond", "current_price"): (r"P_0", [r"P_0"]),
    ("equity_bond", "aaa_yield"): (r"y_{\text{AAA}}", [r"y_{\text{AAA}}"]),
    ("ke", "rf"): (r"R_f", [r"R_f"]),
    ("ke", "beta"): (r"\beta_{\text{adj}}", [r"\beta_{\text{adj}}"]),
    ("ke", "erp"): (r"\text{ERP}", [r"\text{ERP}"]),
    ("wacc", "ke"): (r"K_e", [r"K_e"]),
    ("wacc", "debt_rate"): (r"K_d", [r"K_d"]),
    ("wacc", "tax_rate"): (r"\tau", [r"\tau"]),
    ("wacc", "target_capital"): (r"w_D", [r"w_D"]),
    ("nopat", "ebit_norm"): (r"\text{EBIT}_k", [r"\text{EBIT}_k", r"\text{EBIT}_{k-1}"]),
    ("nopat", "ebit_growth"): (r"g_k", [r"g_k"]),
    ("nopat", "tax_rate"): (r"\tau", [r"\tau"]),
    ("terminal_reinvestment", "g_term"): (r"g", [r"g"]),
    ("terminal_reinvestment", "roiic"): (r"\text{ROIIC}_\infty", [r"\text{ROIIC}_\infty"]),
    ("fcff", "nopat"): (r"\text{NOPAT}_k", [r"\text{NOPAT}_k"]),
    ("fcff", "reinvestment_rate"): (r"\text{RI}_k", [r"\text{RI}_k"]),
    ("fcff", "wacc"): (r"\text{WACC}", [r"\text{WACC}"]),
    ("terminal_value", "fcff"): (r"\text{FCFF}_{11}", [r"\text{FCFF}_{11}"]),
    ("terminal_value", "nopat"): (r"\text{EBIT}_{10}", [r"\text{EBIT}_{10}"]),
    ("terminal_value", "wacc"): (r"\text{WACC}", [r"\text{WACC}"]),
    ("terminal_value", "g_term"): (r"g", [r"g"]),
    ("terminal_value", "terminal_reinvestment"): (r"\text{RI}_\infty", [r"\text{RI}_\infty"]),
    ("terminal_value", "tax_rate"): (r"\tau", [r"\tau"]),
    ("ev", "fcff"): (r"\text{FCFF}_k", [r"\text{FCFF}_k"]),
    ("ev", "terminal_value"): (r"\text{TV}_{10}", [r"\text{TV}_{10}"]),
    ("ev", "wacc"): (r"\text{WACC}", [r"\text{WACC}"]),
    ("equity_value", "ev"): (r"\text{EV}", [r"\text{EV}"]),
    ("equity_value", "net_debt"): (r"\text{净负债}", [r"\text{净负债}"]),
    ("equity_value", "ke"): (r"K_e", [r"K_e"]),
    ("equity_value", "shares0"): (r"N_0", [r"N_0"]),
    ("margin_of_safety", "equity_value"): (r"V_{\text{per share}}", [r"V_{\text{per share}}"]),
    ("margin_of_safety", "current_price"): (r"P_0", [r"P_0"]),
    ("mos_buy_price", "equity_value"): (r"V_{\text{per share}}", [r"V_{\text{per share}}"]),
    ("return_buy_price", "irr"): (r"\text{IRR 路径}", []),
    ("return_buy_price", "exit_pe"): (r"P_{10}", [r"P_{10}"]),
    ("return_buy_price", "payout_ratio"): (r"\text{DPS}_k", [r"\text{DPS}_k"]),
    ("return_buy_price", "net_share_shrink"): (r"\text{DPS}_k / P_{10}", [r"\text{DPS}_k", r"P_{10}"]),
    ("buy_cap", "return_buy_price"): (r"P_{\text{buy}}", [r"P_{\text{buy}}"]),
    ("buy_cap", "mos_buy_price"): (r"P_{\text{MoS}}", [r"P_{\text{MoS}}"]),
    ("irr", "current_price"): (r"P_0", [r"P_0"]),
    ("irr", "exit_pe"): (r"P_{10}", [r"P_{10}"]),
    ("irr", "payout_ratio"): (r"\text{DPS}_k", [r"\text{DPS}_k"]),
    ("irr", "net_share_shrink"): (r"\text{DPS}_k / P_{10}", [r"\text{DPS}_k", r"P_{10}"]),
    ("net_share_shrink", "shares0"): (r"N_0", [r"N_0", r"N_{k-1}"]),
    ("net_share_shrink", "sbc_dilution"): (r"d_{\text{SBC}}", [r"d_{\text{SBC}}"]),
    ("net_share_shrink", "target_leverage"): (r"D/\text{EBIT}", [r"\text{回购额}_k"]),
    ("reverse_dcf", "current_price"): (r"P_0", [r"P_0"]),
    ("reverse_dcf", "roiic"): (r"\text{ROIIC}_k", [r"\text{ROIIC}_k"]),
    ("reverse_dcf", "exog_growth"): (r"g_{\text{exog}}", [r"g_{\text{exog}}"]),
    ("market_cap", "current_price"): (r"P_0", [r"P_0"]),
    ("market_cap", "shares0"): (r"N_0", [r"N_0"]),
    ("eps", "ni_pretax_norm"): (r"\text{NI}", [r"\text{归属普通股净利润 (NI)}"]),
    ("eps", "shares0"): (r"N", [r"N"]),
    ("dividend_yield", "current_price"): (r"P_0", [r"P_0"]),
    ("pe_ratio", "current_price"): (r"P_0", [r"P_0"]),
    ("pe_ratio", "eps"): (r"\text{EPS}", [r"\text{EPS}"]),
    ("pe_ratio", "market_cap"): (r"\text{总市值}", [r"\text{总市值}"]),
    ("peg_ratio", "pe_ratio"): (r"\text{PE}_{\text{fwd}}", [r"\text{PE}_{\text{fwd}}"]),
    ("peg_ratio", "dividend_yield"): (r"\text{股息率}", [r"\text{股息率}"]),
    ("p_fcf", "market_cap"): (r"\text{总市值}", [r"\text{总市值}"]),
    ("ev_ebit", "market_cap"): (r"\text{总市值}", [r"\text{总市值}"]),
    ("ev_ebit", "net_debt"): (r"\text{净负债}", [r"\text{净负债}"]),
    ("ev_ebit", "ebit_norm"): (r"\text{EBIT}_0^{\text{norm}}", [r"\text{EBIT}_0^{\text{norm}}"]),
    ("rel_pe_val", "eps"): (r"\text{EPS}", [r"\text{EPS}", r"\text{EPS}_1"]),
    ("rel_pe_val", "hist_pe_med"): (r"\text{PE}_{\text{hist,med}}", [r"\text{PE}_{\text{hist,med}}"]),
    ("rel_pe_val", "peer_fwd_pe_med"): (r"\text{PE}_{\text{peer,fwd}}", [r"\text{PE}_{\text{peer,fwd}}"]),
    ("rel_ev_ebit_val", "ebit_norm"): (r"\text{EBIT}_0", [r"\text{EBIT}_0"]),
    ("rel_ev_ebit_val", "peer_ev_ebit_med"): (r"(\text{EV/EBIT})_{\text{peer}}", [r"(\text{EV/EBIT})_{\text{peer}}"]),
    ("rel_ev_ebit_val", "net_debt"): (r"\text{净负债}", [r"\text{净负债}"]),
    ("rel_ev_ebit_val", "shares0"): (r"N_0", [r"N_0"]),
    ("relative_val", "rel_pe_val"): (r"V_{\text{PE}}", [r"V_{\text{PE}}"]),
    ("relative_val", "rel_ev_ebit_val"): (r"V_{\text{EV/EBIT}}", [r"V_{\text{EV/EBIT}}"]),
    ("ebit_growth", "reinvestment_rate"): (r"\text{RI}", [r"\text{RI}"]),
    ("ebit_growth", "roiic"): (r"\text{ROIIC}", [r"\text{ROIIC}"]),
    ("ebit_growth", "exog_growth"): (r"g_{\text{exog}}", [r"g_{\text{exog}}"]),
    ("ebit_growth", "ebit_norm"): (r"\text{EBIT}_0^{\text{norm}}", [r"\text{EBIT}_0^{\text{norm}}"]),
}


def _wrap_tokens_in_expr(expr: str, token_to_ids: dict[str, list[str]]) -> str:
    """Wrap matched symbol tokens inside a single expression fragment using placeholder protection."""
    sorted_tokens = sorted(token_to_ids.keys(), key=len, reverse=True)
    result = expr
    placeholders: dict[str, str] = {}
    ph_idx = 0

    for tok in sorted_tokens:
        if not tok:
            continue
        ids_csv = ",".join(dict.fromkeys(token_to_ids[tok]))
        escaped = re.escape(tok)
        if re.fullmatch(r"[A-Za-z]", tok):
            pat = re.compile(rf"(?<![\\A-Za-z_]){escaped}(?![A-Za-z_])")
        else:
            pat = re.compile(escaped)

        def _repl(match: re.Match[str], _ids: str = ids_csv, _tok: str = tok) -> str:
            nonlocal ph_idx
            key = f"@@FSYM{ph_idx}@@"
            ph_idx += 1
            placeholders[key] = rf"\htmlData{{sym-ids={_ids}}}{{\htmlClass{{formula-sym}}{{{_tok}}}}}"
            return key

        result = pat.sub(_repl, result)

    for key, val in placeholders.items():
        result = result.replace(key, val)
    return result


def _build_linked_formula_latex(formula_latex: str, token_to_ids: dict[str, list[str]]) -> str:
    """Wrap matched symbol tokens ONLY on the RHS of each equation clause so LHS result symbols are never falsely underlined."""
    if not formula_latex or not token_to_ids:
        return formula_latex

    # Split aligned rows (\\) and comma-separated equation clauses (,\quad) safely
    row_parts = re.split(r"(\\\\)", formula_latex)
    out_rows: list[str] = []
    for rpart in row_parts:
        if rpart == r"\\":
            out_rows.append(rpart)
            continue
        clause_parts = re.split(r"(,\s*\\quad\s*)", rpart)
        out_clauses: list[str] = []
        for cpart in clause_parts:
            if re.fullmatch(r",\s*\\quad\s*", cpart):
                out_clauses.append(cpart)
                continue
            # Preserve LHS before first '=' / '&=' (except equations like P_0 = sum(...) where P_0 IS an upstream input)
            m_eq = re.search(r"(&?=)", cpart)
            if m_eq:
                lhs = cpart[: m_eq.start()]
                eq_op = m_eq.group(1)
                rhs = cpart[m_eq.end() :]
                # Allow wrapping LHS ONLY when LHS itself is an exact input symbol (e.g. P_0 in IRR equation)
                lhs_stripped = lhs.strip()
                if lhs_stripped in token_to_ids:
                    lhs_wrapped = _wrap_tokens_in_expr(lhs, {lhs_stripped: token_to_ids[lhs_stripped]})
                else:
                    lhs_wrapped = lhs
                rhs_wrapped = _wrap_tokens_in_expr(rhs, token_to_ids)
                out_clauses.append(lhs_wrapped + eq_op + rhs_wrapped)
            else:
                out_clauses.append(_wrap_tokens_in_expr(cpart, token_to_ids))
        out_rows.append("".join(out_clauses))
    return "".join(out_rows)


def _enrich_formula_symbols(active_metrics: list[dict[str, Any]]) -> None:
    """Attach symbol_latex to metrics & inputs and build formula_latex_linked for bidirectional UI highlighting."""
    for m in active_metrics:
        mid = m["id"]
        m["symbol_latex"] = METRIC_DEFAULT_SYMBOL.get(mid, "")
        token_to_ids: dict[str, list[str]] = {}
        for inp in m.get("inputs") or []:
            iid = inp["id"]
            if (mid, iid) in FORMULA_INPUT_SYMBOLS:
                badge_tex, toks = FORMULA_INPUT_SYMBOLS[(mid, iid)]
            else:
                badge_tex = METRIC_DEFAULT_SYMBOL.get(iid, "")
                toks = [badge_tex] if badge_tex else []
            inp["symbol_latex"] = badge_tex
            for t in toks:
                if t:
                    token_to_ids.setdefault(t, []).append(iid)
        m["formula_latex_linked"] = _build_linked_formula_latex(m.get("formula_latex", ""), token_to_ids)


def render_metrics_ledger_markdown(ledger: dict[str, Any]) -> str:
    """Render the complete metrics lookup ledger & Mermaid DAG as a downloadable Markdown document."""
    by_id = {m["id"]: m for m in ledger.get("metrics", [])}
    node_type_zh = {"fact": "事实底座", "assumption": "主观假设", "derived": "计算合成"}

    lines: list[str] = [
        f"# {ledger.get('company', '')}（{ledger.get('ticker', '')}）估值金融指标查询表与计算链（DAG）",
        "",
        "本文档由系统根据本次分析的 `01_data.md`、`02_assumptions.md` 与 `03_facts.json` 自动生成，记录估值中涉及的每个金融指标的定义、LaTeX 公式、三情景具体推导、上下游计算链及递归假设依赖关系。",
        "",
        "## 计算链全景图（DAG）",
        "",
        "```mermaid",
        "flowchart LR",
        "  classDef fact fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px",
        "  classDef assumption fill:#fff7ed,stroke:#ea580c,color:#9a3412,stroke-width:1.5px",
        "  classDef derivedPure fill:#ecfdf5,stroke:#059669,color:#065f46,stroke-width:1.5px",
        "  classDef derivedAssump fill:#ecfdf5,stroke:#f59e0b,color:#065f46,stroke-width:2.5px",
    ]
    for m in ledger.get("metrics", []):
        label = f"{m.get('short_name', m['name'])}<br/>{m.get('current_value', '')}".replace('"', "'")
        cls = m["node_type"]
        if cls == "derived":
            cls = "derivedAssump" if m.get("depends_on_assumption") else "derivedPure"
        lines.append(f'  {m["id"]}["{label}"]:::{cls}')
    for e in ledger.get("edges", []):
        arrow = "-->" if e.get("kind") == "solid" else "-.->"
        lines.append(f"  {e['from']} {arrow} {e['to']}")
    lines.extend(["```", ""])

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for m in ledger.get("metrics", []):
        by_cat.setdefault(m["category"], []).append(m)

    for cat, items in by_cat.items():
        lines.append(f"## {cat}")
        lines.append("")
        for m in items:
            nt = node_type_zh.get(m.get("node_type", ""), "")
            dep_note = (
                f" · 递归依赖 {len(m.get('assumption_ancestors') or [])} 项假设"
                if m.get("depends_on_assumption")
                else ""
            )
            lines.append(f"### {m['name']}（`{m['current_value']}`｜{nt}{dep_note}）")
            lines.append(f"- **定义**：{m['definition']}")
            lines.append(f"- **通用公式**：`{m['formula']}`")
            lines.append(f"- **基准计算**：{m['calculation']}")
            if m.get("inputs"):
                in_str = "、".join(
                    f"`{by_id[r['id']]['short_name']}` ({by_id[r['id']]['current_value']})"
                    for r in m["inputs"]
                    if r["id"] in by_id
                )
                lines.append(f"- **上游输入**：{in_str}")
            if m.get("outputs"):
                out_str = "、".join(
                    f"`{by_id[r['id']]['short_name']}`"
                    for r in m["outputs"]
                    if r["id"] in by_id
                )
                lines.append(f"- **下游影响**：{out_str}")
            if m.get("assumption_ancestors"):
                anc_str = "、".join(
                    f"`{by_id[aid]['short_name']}`"
                    for aid in m["assumption_ancestors"]
                    if aid in by_id
                )
                lines.append(f"- **递归依赖的主观假设**：{anc_str}")
            if m.get("scenarios"):
                sc = m["scenarios"]
                lines.append(f"- **三情景对比**：悲观 `{sc.get('悲观', 'N/A')}` ｜ 基准 `{sc.get('基准', 'N/A')}` ｜ 乐观 `{sc.get('乐观', 'N/A')}`")
            if m.get("rationale"):
                lines.append(f"- **阶段 2 推导依据**：{m['rationale']}")
            dt = m.get("detail_table")
            if dt and dt.get("headers") and dt.get("rows"):
                lines.append(f"- **明细拆解（{dt.get('title', '')}）**：")
                lines.append("  | " + " | ".join(dt["headers"]) + " |")
                lines.append("  |" + "|".join(["---"] * len(dt["headers"])) + "|")
                for row in dt["rows"]:
                    lines.append("  | " + " | ".join(row) + " |")
            src_line = f"- **来源**：{m['source']}"
            if m.get("url"):
                src_line += f"（{m['url']}）"
            lines.append(src_line)
            lines.append("")
    return "\n".join(lines).strip() + "\n"
