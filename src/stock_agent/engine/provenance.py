"""Deterministic V2 data provenance builder for Web UI hover tooltips.

Combines:
1. Auto-generated exact formulas & substituted values from 03_facts.json (summary, 10-year forecast, sensitivity)
2. Offline SEC EDGAR XBRL cell-level provenance from .cache/edgar/facts_<CIK>.json & submissions_<CIK>.json
   (exact 10-K/10-Q filing date, US-GAAP XBRL tag, clickable SEC document URL, and derived ratio formulas)
3. Legacy fallback parser for 03_valuation.md yearly & sensitivity tables on pre-V2 runs
"""

from __future__ import annotations

from datetime import date
import json
import re
from pathlib import Path
from typing import Any

from stock_agent.data.sec_edgar import METRIC_TAGS, SEC_ARCHIVE_BASE


def normalize_facts_payload(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize both canonical export_route_a_facts JSON and legacy raw run_route_a dumps."""
    if not isinstance(raw, dict) or not raw:
        return {}
    # Already canonical if top-level scenarios contain flat 'per_share' / 'ev' keys
    if "route" in raw and "config" not in raw:
        return raw
    cfg = raw.get("config")
    raw_scens = raw.get("scenarios")
    if not isinstance(cfg, dict) or not isinstance(raw_scens, dict):
        return raw

    start_date = str(cfg.get("start_date", "") or "")
    price_date = str(cfg.get("price_date", "") or "")
    s_val: float | None = None
    try:
        if start_date and price_date:
            s_val = (date.fromisoformat(price_date[:10]) - date.fromisoformat(start_date[:10])).days / 365.0
    except Exception:
        s_val = None

    b = cfg.get("bridge") or {}
    cash = float(b.get("cash_and_marketable") or 0.0)
    debt = float(b.get("total_debt") or 0.0)
    pref = float(b.get("preferred_stock") or 0.0)
    mino = float(b.get("minority_interest") or 0.0)
    other_d = float(b.get("other_debt_like") or 0.0)
    non_op = float(b.get("non_operating_assets") or 0.0)
    net_debt_total = b.get("net_debt_total")
    if net_debt_total is None:
        net_debt_total = debt + pref + mino + other_d - cash
    eq_adj = b.get("equity_adjustment")
    if eq_adj is None:
        eq_adj = -float(net_debt_total) + non_op

    def _pct_key(k: Any) -> str:
        ks = str(k).strip()
        if ks.endswith("%"):
            return ks
        try:
            return f"{float(ks):g}%"
        except Exception:
            return ks

    scens_out: dict[str, Any] = {}
    for name, sc in raw_scens.items():
        if not isinstance(sc, dict):
            continue
        d = sc.get("dcf") or {}
        sh = sc.get("sh") or {}
        p = sc.get("params") or {}
        rows = sh.get("rows") or []
        d_yearly = d.get("yearly") or []
        y1_ebit = d_yearly[0].get("ebit") if d_yearly else None
        y10_ebit = d_yearly[-1].get("ebit") if d_yearly else None
        y1_fcff = d_yearly[0].get("fcff") if d_yearly else None
        y10_fcff = d_yearly[-1].get("fcff") if d_yearly else None
        ri_term = d.get("ri_term")
        g_t = p.get("g_term")
        tax_r = p.get("tax_rate")
        wacc_v = p.get("wacc")
        y11_fcff = (
            float(y10_ebit) * (1.0 + float(g_t)) * (1.0 - float(tax_r)) * (1.0 - float(ri_term))
            if (y10_ebit is not None and g_t is not None and tax_r is not None and ri_term is not None)
            else None
        )
        tv10 = (
            y11_fcff / (float(wacc_v) - float(g_t))
            if (y11_fcff is not None and wacc_v is not None and g_t is not None and float(wacc_v) > float(g_t))
            else None
        )
        scens_out[name] = {
            "per_share": d.get("per_share"),
            "current_mos": sc.get("current_mos"),
            "pv_fcff": d.get("pv_fcff"),
            "pv_tv": d.get("pv_tv"),
            "tv_share": d.get("tv_share"),
            "ev": d.get("ev"),
            "eq0": d.get("eq0"),
            "eq_val": d.get("eq_val"),
            "div_deduction_total": d.get("div_deduction_total"),
            "ri_term": ri_term,
            "y1_ebit": y1_ebit,
            "y10_ebit": y10_ebit,
            "y1_fcff": y1_fcff,
            "y10_fcff": y10_fcff,
            "y11_fcff": y11_fcff,
            "tv10": tv10,
            "irr": sh.get("irr"),
            "term_price": sh.get("term_price"),
            "eps10": rows[-1].get("eps") if rows else None,
            "cum_dps": sh.get("cum_dps"),
            "net_share_shrink_end": sh.get("net_share_shrink_end"),
            "buy_prices_by_return": {_pct_key(k): v for k, v in (sh.get("buy_prices_by_return") or {}).items()},
            "g1": p.get("g1"),
            "g2": p.get("g2"),
            "ri1": p.get("ri1"),
            "ri2": p.get("ri2"),
            "roiic1": p.get("roiic1"),
            "roiic2": p.get("roiic2"),
            "roiic_term": p.get("roiic_term"),
            "tax_rate": tax_r,
            "payout_ratio": p.get("payout_ratio"),
            "sbc_dilution_rate": p.get("sbc_dilution_rate"),
            "marginal_debt_rate": p.get("marginal_debt_rate"),
            "target_debt_to_ebit": p.get("target_debt_to_ebit"),
            "wacc": wacc_v,
            "ke": p.get("ke"),
            "g_term": g_t,
            "exit_pe": p.get("exit_pe"),
            "exog_growth1": p.get("exog_growth1", 0.0),
            "exog_growth2": p.get("exog_growth2", 0.0),
            "cash_interest_rate": p.get("cash_interest_rate", 0.0),
        }

    base_key = str(cfg.get("base_scenario_key") or "基准")
    base_raw = raw_scens.get(base_key) or {}
    base_sh = base_raw.get("sh") or {}
    base_dcf = base_raw.get("dcf") or {}
    base_yearly_out = [
        {
            "k": int(r.get("k", i + 1)),
            "ebit": r.get("ebit"),
            "interest": r.get("interest"),
            "interest_income": r.get("interest_income", 0.0),
            "pretax": r.get("pretax"),
            "tax": r.get("tax"),
            "ni": r.get("ni"),
            "core_cf": r.get("core_cf"),
            "reinv": r.get("reinv"),
            "div": r.get("div"),
            "buyback": r.get("buyback"),
            "issue": r.get("issue"),
            "sh_start": r.get("sh_start"),
            "sh_end": r.get("sh_end"),
            "avg_sh": r.get("avg_sh"),
            "eps": r.get("eps"),
            "dps": r.get("dps"),
            "exec_price": r.get("exec_price"),
            "dcf_pv": drow.get("pv"),
        }
        for i, (r, drow) in enumerate(zip(base_sh.get("rows") or [], base_dcf.get("yearly") or []))
    ]

    mos_raw = raw.get("mos_prices") or {}
    ret_raw = base_sh.get("buy_prices_by_return") or {}

    return {
        "route": "A",
        "company": cfg.get("company", ""),
        "ticker": cfg.get("ticker", ""),
        "currency": cfg.get("currency", "USD"),
        "start_date": start_date,
        "price_date": price_date,
        "s": s_val,
        "current_price": cfg.get("current_price"),
        "shares0": cfg.get("shares0"),
        "ebit0": cfg.get("ebit0"),
        "ni0": cfg.get("ni0"),
        "base_scenario_key": base_key,
        "bridge": {
            "cash_and_marketable": cash,
            "total_debt": debt,
            "net_debt_total": net_debt_total,
            "non_operating_assets": non_op,
            "equity_adjustment": eq_adj,
        },
        "scenarios": scens_out,
        "base_yearly_rows": base_yearly_out,
        "sensitivity": raw.get("sensitivity") or {},
        "buy_prices": {
            "mos_prices": {_pct_key(k): v for k, v in mos_raw.items()},
            "return_prices": {_pct_key(k): v for k, v in ret_raw.items()},
            "buy_cap": raw.get("buy_cap"),
            "target_return_pct": cfg.get("target_return_pct"),
            "margin_of_safety_pct": cfg.get("margin_of_safety_pct"),
        },
        "reverse_g": raw.get("reverse_g"),
        "reverse_check_ps": raw.get("reverse_check_ps"),
        "checks": raw.get("checks"),
        "all_passed": bool(raw.get("all_passed", False)),
    }


_XBRL_CACHE: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}

_METRIC_LABELS_ZH: dict[str, str] = {
    "revenue": "营业收入",
    "cost_of_revenue": "营业成本",
    "gross_profit": "毛利",
    "sga_expense": "销售及管理费用（SG&A）",
    "rd_expense": "研发费用（R&D）",
    "operating_income": "营业利润（EBIT）",
    "pretax_income": "税前利润",
    "income_tax_expense": "所得税费用",
    "net_income": "净利润",
    "diluted_eps": "稀释 EPS",
    "basic_eps": "基本 EPS",
    "diluted_shares": "稀释股数",
    "ending_shares": "期末普通股本",
    "operating_cash_flow": "经营现金流（CFO）",
    "capex": "资本开支（CapEx）",
    "depreciation_amortization": "折旧与摊销（D&A）",
    "interest_expense": "利息支出",
    "stock_based_compensation": "股权激励费用（SBC）",
    "dividends_paid": "现金分红总额",
    "dividends_per_share": "每股分红（DPS）",
    "share_repurchases": "股票回购金额",
    "cash_and_equivalents": "现金及等价物",
    "short_term_investments": "短期有价证券",
    "short_term_debt": "短期债务",
    "long_term_debt": "长期债务",
    "stockholders_equity": "股东权益",
}


def _fmt_num(val: float | None, dec: int = 2) -> str | None:
    if val is None:
        return None
    return f"{float(val):,.{dec}f}"


def _fmt_pct(val: float | None, dec: int = 2) -> str | None:
    if val is None:
        return None
    return f"{float(val) * 100:.{dec}f}%"


def _value_variants(val: float | None, dec: int = 2, is_currency: bool = True, is_pct: bool = False) -> list[str]:
    """Generate exact formatted token variants that may appear in Markdown tables/prose."""
    if val is None:
        return []
    out: list[str] = []
    if is_pct:
        # Keep exact precision to avoid false collisions (e.g. 19.95% rounding into 20.0% tax rate)
        s = f"{float(val) * 100:.{dec}f}%"
        return [s]

    s_comma = f"{float(val):,.{dec}f}"
    s_plain = f"{float(val):.{dec}f}"
    s_int = f"{float(val):,.0f}"
    if is_currency:
        for s in (f"${s_comma}", f"${s_plain}", s_comma, s_plain):
            if s not in out:
                out.append(s)
    else:
        for s in (s_comma, s_plain, s_int):
            if s not in out:
                out.append(s)
    return out


def _days_between(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    try:
        y1, m1, d1 = (int(x) for x in start.split("-"))
        y2, m2, d2 = (int(x) for x in end.split("-"))
        return (y2 - y1) * 365 + (m2 - m1) * 30 + (d2 - d1)
    except Exception:
        return None


def _resolve_sec_cache_file(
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
            # Also scan library/*/sec/ in case of dual-class alias (e.g. GOOG vs GOOGL)
            if library_dir.exists():
                for d in library_dir.iterdir():
                    if d.is_dir() and not d.name.startswith("_") and not d.name.startswith("."):
                        p = d / "sec" / filename
                        if p not in cands:
                            cands.append(p)
    if cache_dir is not None:
        cands.append(cache_dir / "edgar" / filename)
    return next((p for p in cands if p.exists()), None)


def _lookup_cached_cik_int(
    ticker: str,
    cache_dir: Path,
    library_dir: Path | None = None,
) -> tuple[str, int] | None:
    tickers_file = _resolve_sec_cache_file(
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
                cik_int = int(entry["cik_str"])
                return f"{cik_int:010d}", cik_int
    except Exception:
        return None
    return None


def _build_accession_doc_map(
    cik_padded: str,
    cache_dir: Path,
    *,
    ticker: str = "",
    library_dir: Path | None = None,
) -> dict[str, str]:
    """Map SEC accession number -> primary document filename from local submissions cache."""
    sub_file = _resolve_sec_cache_file(
        f"submissions_{cik_padded}.json",
        ticker=ticker,
        library_dir=library_dir,
        cache_dir=cache_dir,
    )
    if sub_file is None:
        return {}
    try:
        subs = json.loads(sub_file.read_text(encoding="utf-8"))
        recent = subs.get("filings", {}).get("recent", {})
        accs = recent.get("accessionNumber", [])
        docs = recent.get("primaryDocument", [])
        return {str(a): str(d) for a, d in zip(accs, docs) if a and d}
    except Exception:
        return {}


def build_xbrl_cell_provenance(
    ticker: str,
    cache_dir: Path,
    years: int = 12,
    *,
    library_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Build cell-level SEC XBRL provenance keyed by '<metric>|<YYYY>' purely from local library/cache."""
    resolved = _lookup_cached_cik_int(ticker, cache_dir, library_dir=library_dir)
    if not resolved:
        return {}
    cik_padded, cik_int = resolved
    facts_file = _resolve_sec_cache_file(
        f"facts_{cik_padded}.json",
        ticker=ticker,
        library_dir=library_dir,
        cache_dir=cache_dir,
    )
    if facts_file is None:
        return {}

    cache_key = (cik_padded, facts_file.stat().st_mtime)
    if cache_key in _XBRL_CACHE:
        return _XBRL_CACHE[cache_key]

    try:
        facts_root = json.loads(facts_file.read_text(encoding="utf-8")).get("facts", {})
    except Exception:
        return {}

    doc_map = _build_accession_doc_map(cik_padded, cache_dir, ticker=ticker, library_dir=library_dir)

    def _sec_url(accn: str) -> str:
        if not accn:
            return f"https://www.sec.gov/edgar/browse/?CIK={cik_padded}"
        no_dash = accn.replace("-", "")
        doc = doc_map.get(accn, "")
        if doc:
            return f"{SEC_ARCHIVE_BASE}/{cik_int}/{no_dash}/{doc}"
        return f"{SEC_ARCHIVE_BASE}/{cik_int}/{no_dash}/"

    def _fmt_metric_val(metric: str, val: float, kind: str) -> str:
        if kind == "per_share":
            return f"${val:.2f}/股"
        if kind in ("shares", "shares_instant"):
            return f"{val / 1e6:,.2f}m 股"
        return f"${val / 1e6:,.1f}m"

    raw_by_metric_yr: dict[str, dict[str, dict[str, Any]]] = {}
    cells: dict[str, dict[str, Any]] = {}

    for metric_name, (taxonomy, candidates, kind) in METRIC_TAGS.items():
        if metric_name not in _METRIC_LABELS_ZH:
            continue
        annual_by_yr: dict[str, dict[str, Any]] = {}
        for priority, tag in enumerate(candidates):
            concept = facts_root.get(taxonomy, {}).get(tag, {})
            units = concept.get("units", {})
            if not units:
                continue
            entries: list[dict[str, Any]] = []
            for preferred in ("USD", "USD/shares", "shares"):
                if preferred in units:
                    entries = units[preferred]
                    break
            if not entries:
                entries = next(iter(units.values()))

            for e in entries:
                form = str(e.get("form", "")).upper()
                if form not in ("10-K", "10-K/A"):
                    continue
                end = str(e.get("end", ""))
                start = e.get("start")
                filed = str(e.get("filed", ""))
                val = e.get("val")
                accn = str(e.get("accn", ""))
                if val is None or len(end) < 4:
                    continue
                if kind not in ("instant", "shares_instant"):
                    dd = _days_between(start, end)
                    if dd is None or not (330 <= dd <= 385):
                        continue
                yr = end[:4]
                prev = annual_by_yr.get(yr)
                if prev is None or (filed, -priority) > (prev["filed"], -prev["_priority"]):
                    annual_by_yr[yr] = {
                        "val": float(val),
                        "end": end,
                        "filed": filed,
                        "form": form,
                        "accn": accn,
                        "tag": f"{taxonomy}:{tag}",
                        "_priority": priority,
                    }

        sorted_yrs = sorted(annual_by_yr.keys(), reverse=True)[:years]
        raw_by_metric_yr[metric_name] = {yr: annual_by_yr[yr] for yr in sorted_yrs}
        zh_label = _METRIC_LABELS_ZH[metric_name]

        for yr in sorted_yrs:
            rec = annual_by_yr[yr]
            val_str = _fmt_metric_val(metric_name, rec["val"], kind)
            cells[f"{metric_name}|{yr}"] = {
                "id": f"xbrl:{metric_name}:{yr}",
                "label": f"FY{yr} {zh_label}",
                "kind": "fact",
                "formula": f"SEC XBRL 法定披露值 = {val_str}（财年截止 {rec['end']}，标签 {rec['tag']}）",
                "source": f"{ticker.upper()} {rec['form']}（申报日 {rec['filed']}，Accession {rec['accn']}）",
                "url": _sec_url(rec["accn"]),
            }

    # Derived historical cells (FCF, effective tax rate, margins, Buffett moat ratios, debt rate)
    all_yrs = sorted(
        {yr for m_map in raw_by_metric_yr.values() for yr in m_map.keys()},
        reverse=True,
    )[:years]

    def _get(m: str, y: str) -> dict[str, Any] | None:
        return raw_by_metric_yr.get(m, {}).get(y)

    for yr in all_yrs:
        cfo = _get("operating_cash_flow", yr)
        capex = _get("capex", yr)
        if cfo and capex:
            fcf_val = (cfo["val"] - abs(capex["val"])) / 1e6
            cells[f"fcf|{yr}"] = {
                "id": f"xbrl:fcf:{yr}",
                "label": f"FY{yr} 自由现金流（FCF）",
                "kind": "calc",
                "formula": f"经营现金流 CFO (${cfo['val']/1e6:,.1f}m) − 资本开支 CapEx (${abs(capex['val'])/1e6:,.1f}m) = ${fcf_val:,.1f}m",
                "source": f"{ticker.upper()} {cfo['form']} 现金流量表（申报日 {cfo['filed']}）",
                "url": _sec_url(cfo["accn"]),
            }

        tax = _get("income_tax_expense", yr)
        pt = _get("pretax_income", yr)
        if tax and pt and pt["val"] > 0:
            rate = tax["val"] / pt["val"] * 100
            cells[f"effective_tax_rate|{yr}"] = {
                "id": f"xbrl:tax_rate:{yr}",
                "label": f"FY{yr} 有效税率",
                "kind": "calc",
                "formula": f"所得税费用 (${tax['val']/1e6:,.1f}m) ÷ 税前利润 (${pt['val']/1e6:,.1f}m) = {rate:.1f}%",
                "source": f"{ticker.upper()} {tax['form']} 利润表（申报日 {tax['filed']}）",
                "url": _sec_url(tax["accn"]),
            }

        rev = _get("revenue", yr)
        gp = _get("gross_profit", yr)
        cor = _get("cost_of_revenue", yr)
        gp_val = gp["val"] if gp else ((rev["val"] - cor["val"]) if (rev and cor) else None)
        if rev and rev["val"] > 0 and gp_val is not None:
            cells[f"gross_margin|{yr}"] = {
                "id": f"xbrl:gm:{yr}",
                "label": f"FY{yr} 毛利率",
                "kind": "calc",
                "formula": f"毛利 (${gp_val/1e6:,.1f}m) ÷ 营业收入 (${rev['val']/1e6:,.1f}m) = {gp_val/rev['val']*100:.1f}%",
                "source": f"{ticker.upper()} {rev['form']} 利润表（申报日 {rev['filed']}）",
                "url": _sec_url(rev["accn"]),
            }
            sga = _get("sga_expense", yr)
            if sga and gp_val > 0:
                cells[f"sga_to_gp|{yr}"] = {
                    "id": f"xbrl:sga_gp:{yr}",
                    "label": f"FY{yr} SG&A / 毛利",
                    "kind": "calc",
                    "formula": f"SG&A (${sga['val']/1e6:,.1f}m) ÷ 毛利 (${gp_val/1e6:,.1f}m) = {sga['val']/gp_val*100:.1f}%",
                    "source": f"{ticker.upper()} {sga['form']} 利润表（申报日 {sga['filed']}）",
                    "url": _sec_url(sga["accn"]),
                }
            rd = _get("rd_expense", yr)
            if rd and gp_val > 0:
                cells[f"rd_to_gp|{yr}"] = {
                    "id": f"xbrl:rd_gp:{yr}",
                    "label": f"FY{yr} 研发 / 毛利",
                    "kind": "calc",
                    "formula": f"研发费用 (${rd['val']/1e6:,.1f}m) ÷ 毛利 (${gp_val/1e6:,.1f}m) = {rd['val']/gp_val*100:.1f}%",
                    "source": f"{ticker.upper()} {rd['form']} 利润表（申报日 {rd['filed']}）",
                    "url": _sec_url(rd["accn"]),
                }

        ebit = _get("operating_income", yr)
        if rev and ebit and rev["val"] > 0:
            cells[f"operating_margin|{yr}"] = {
                "id": f"xbrl:opm:{yr}",
                "label": f"FY{yr} 营业利润率",
                "kind": "calc",
                "formula": f"营业利润 (${ebit['val']/1e6:,.1f}m) ÷ 营业收入 (${rev['val']/1e6:,.1f}m) = {ebit['val']/rev['val']*100:.1f}%",
                "source": f"{ticker.upper()} {ebit['form']} 利润表（申报日 {ebit['filed']}）",
                "url": _sec_url(ebit["accn"]),
            }

        ni = _get("net_income", yr)
        if capex and ni and ni["val"] > 0:
            cells[f"capex_to_ni|{yr}"] = {
                "id": f"xbrl:capex_ni:{yr}",
                "label": f"FY{yr} CapEx / 净利润",
                "kind": "calc",
                "formula": f"资本开支 (${abs(capex['val'])/1e6:,.1f}m) ÷ 净利润 (${ni['val']/1e6:,.1f}m) = {abs(capex['val'])/ni['val']*100:.1f}%",
                "source": f"{ticker.upper()} {capex['form']}（申报日 {capex['filed']}）",
                "url": _sec_url(capex["accn"]),
            }

        ltd = _get("long_term_debt", yr)
        std = _get("short_term_debt", yr)
        if ltd and ni and ni["val"] > 0:
            cells[f"lt_debt_to_ni|{yr}"] = {
                "id": f"xbrl:ltd_ni:{yr}",
                "label": f"FY{yr} 长期债务 / 净利润（偿还年限）",
                "kind": "calc",
                "formula": f"长期债务 (${ltd['val']/1e6:,.1f}m) ÷ 净利润 (${ni['val']/1e6:,.1f}m) = {ltd['val']/ni['val']:.1f} 年",
                "source": f"{ticker.upper()} {ltd['form']}（申报日 {ltd['filed']}）",
                "url": _sec_url(ltd["accn"]),
            }

        if ltd or std:
            ltd_v = ltd["val"] if ltd else 0.0
            std_v = std["val"] if std else 0.0
            if ltd and ltd["tag"].endswith((":LongTermDebt", ":LongTermDebtAndCapitalLeaseObligations")) and std and std["tag"].endswith(":LongTermDebtCurrent"):
                tot_d = ltd_v
                d_note = f"{ltd['tag']} 已含流动部分，不重复加 {std['tag']}"
            else:
                tot_d = ltd_v + std_v
                d_note = "短期债务 + 长期债务（去重）"
            ref_d = ltd or std
            cells[f"total_debt|{yr}"] = {
                "id": f"xbrl:tot_debt:{yr}",
                "label": f"FY{yr} 有息债务（去重）",
                "kind": "calc",
                "formula": f"{d_note} = ${tot_d/1e6:,.1f}m",
                "source": f"{ticker.upper()} {ref_d['form']} 资产负债表（申报日 {ref_d['filed']}）",
                "url": _sec_url(ref_d["accn"]),
            }
            ie = _get("interest_expense", yr)
            if ie and tot_d > 0:
                cells[f"eff_debt_rate|{yr}"] = {
                    "id": f"xbrl:debt_rate:{yr}",
                    "label": f"FY{yr} 实际存量债综合利率",
                    "kind": "calc",
                    "formula": f"利息支出 (${ie['val']/1e6:,.1f}m) ÷ 去重有息债务 (${tot_d/1e6:,.1f}m) = {ie['val']/tot_d*100:.2f}%",
                    "source": f"{ticker.upper()} {ie['form']}（申报日 {ie['filed']}）",
                    "url": _sec_url(ie["accn"]),
                }

    _XBRL_CACHE[cache_key] = cells
    return cells


def _parse_float_token(cell: str) -> float | None:
    cleaned = re.sub(r"[,$%xX\s]", "", cell.strip())
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    try:
        return float(cleaned)
    except ValueError:
        return None


def build_yearly_and_sensitivity_provenance(
    facts: dict[str, Any],
    run_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build cell-level provenance for the 10-year forecast table and sensitivity grids."""
    yearly_cells: dict[str, dict[str, Any]] = {}
    sens_cells: dict[str, dict[str, Any]] = {}

    currency = str(facts.get("currency", "USD"))
    cur_sym = "$" if currency == "USD" else f"{currency} "
    base_key = facts.get("base_scenario_key", "基准")
    base_sc = (facts.get("scenarios") or {}).get(base_key) or {}
    wacc = base_sc.get("wacc")
    ke = base_sc.get("ke")
    gt = base_sc.get("g_term")
    shares0 = facts.get("shares0")

    # 1. Yearly forecast rows (prefer structured base_yearly_rows in 03_facts.json, else parse 03_valuation.md)
    rows: list[dict[str, Any]] = list(facts.get("base_yearly_rows") or [])
    if not rows and (run_dir / "03_valuation.md").exists():
        val_md = (run_dir / "03_valuation.md").read_text(encoding="utf-8", errors="replace")
        in_y_table = False
        for ln in val_md.splitlines():
            if "## 1." in ln and "逐年" in ln:
                in_y_table = True
                continue
            if in_y_table and ln.startswith("## "):
                break
            if in_y_table and ln.lstrip().startswith("|"):
                parts = [c.strip() for c in ln.strip().strip("|").split("|")]
                if len(parts) >= 10 and parts[0].isdigit():
                    rows.append(
                        {
                            "k": int(parts[0]),
                            "ni": _parse_float_token(parts[1]),
                            "core_cf": _parse_float_token(parts[2]),
                            "div": _parse_float_token(parts[3]),
                            "buyback": _parse_float_token(parts[4]),
                            "issue": _parse_float_token(parts[5]),
                            "sh_end": _parse_float_token(parts[6]),
                            "eps": _parse_float_token(parts[7]),
                            "dps": _parse_float_token(parts[8]),
                            "dcf_pv": _parse_float_token(parts[9]),
                        }
                    )

    prev_sh = float(shares0) if shares0 else None
    for r in rows:
        k = int(r["k"])
        ni = r.get("ni")
        fcff = r.get("core_cf")
        div = r.get("div")
        buy = r.get("buyback")
        iss = r.get("issue")
        sh_end = r.get("sh_end")
        avg_sh = r.get("avg_sh") or ((0.5 * (prev_sh + sh_end)) if (prev_sh and sh_end) else sh_end)
        eps = r.get("eps")
        dps = r.get("dps")
        pv = r.get("dcf_pv")
        ebit = r.get("ebit")
        interest = r.get("interest")
        int_inc = r.get("interest_income")
        reinv = r.get("reinv")
        exec_p = r.get("exec_price")

        if ni is not None:
            if ebit is not None and interest is not None:
                ni_f = f"(EBIT {_fmt_num(ebit, 1)} − 利息 {_fmt_num(interest, 1)}" + (f" + 现金利息 {_fmt_num(int_inc, 1)}" if int_inc else "") + f") × (1 − 税率) = {_fmt_num(ni, 1)}m"
            else:
                ni_f = f"第 {k} 年预测 (EBIT − 债务利息 + 现金利息收入) × (1 − 有效税率) = {_fmt_num(ni, 1)}（百万{currency}）"
            yearly_cells[f"{k}|ni"] = {
                "id": f"yr:{k}:ni",
                "label": f"第 {k} 年预测净利润（基准）",
                "kind": "calc",
                "formula": ni_f,
                "source": "03_model.py（基准情景逐年模型）",
                "url": "",
            }
        if fcff is not None:
            fcff_f = (
                f"NOPAT − 净再投资 {_fmt_num(reinv, 1)} = {_fmt_num(fcff, 1)}m"
                if reinv is not None
                else f"第 {k} 年 NOPAT × (1 − 当年再投资率) = {_fmt_num(fcff, 1)}（百万{currency}）"
            )
            yearly_cells[f"{k}|fcff"] = {
                "id": f"yr:{k}:fcff",
                "label": f"第 {k} 年核心现金流 FCFF（基准）",
                "kind": "calc",
                "formula": fcff_f,
                "source": "03_model.py（Route A FCFF）",
                "url": "",
            }
        if div is not None and ni:
            pr = (div / ni * 100) if ni > 0 else 0.0
            yearly_cells[f"{k}|div"] = {
                "id": f"yr:{k}:div",
                "label": f"第 {k} 年分红金额（基准）",
                "kind": "calc",
                "formula": f"第 {k} 年净利润 {_fmt_num(ni, 1)} × 分红率 {pr:.1f}% = {_fmt_num(div, 1)}（百万{currency}）",
                "source": "03_model.py（股东回报模型）",
                "url": "",
            }
        if buy is not None:
            exec_note = f"，按年中线性插值股价 {cur_sym}{_fmt_num(exec_p, 2)} 回购" if exec_p else "，按年中线性插值股价执行回购"
            yearly_cells[f"{k}|buyback"] = {
                "id": f"yr:{k}:buyback",
                "label": f"第 {k} 年股票回购金额（基准）",
                "kind": "calc",
                "formula": f"可分配现金(净利润 − 净再投资 + 净借款) − 分红 {_fmt_num(div, 1)} = {_fmt_num(buy, 1)}m{exec_note}",
                "source": "03_model.py（股东回报模型）",
                "url": "",
            }
        if iss is not None:
            yearly_cells[f"{k}|issue"] = {
                "id": f"yr:{k}:issue",
                "label": f"第 {k} 年增发金额（基准）",
                "kind": "calc",
                "formula": f"若可分配现金扣除分红及富余现金后仍为负，则增发补足 = {_fmt_num(iss, 1)}（百万{currency}）",
                "source": "03_model.py（股东回报模型）",
                "url": "",
            }
        if sh_end is not None:
            sh_f = (
                f"期初股本 {_fmt_num(prev_sh, 2)}m − 回购股数 + 增发股数 + SBC 稀释股数 = {_fmt_num(sh_end, 2)}m"
                if prev_sh is not None
                else f"期初股本 − 回购股数 + 增发股数 + SBC 稀释股数 = {_fmt_num(sh_end, 2)}m"
            )
            yearly_cells[f"{k}|shares"] = {
                "id": f"yr:{k}:shares",
                "label": f"第 {k} 年期末股本（基准）",
                "kind": "calc",
                "formula": sh_f,
                "source": "03_model.py（股本逐年滚动）",
                "url": "",
            }
        if eps is not None and ni is not None and avg_sh:
            yearly_cells[f"{k}|eps"] = {
                "id": f"yr:{k}:eps",
                "label": f"第 {k} 年预测 EPS（基准）",
                "kind": "calc",
                "formula": f"第 {k} 年净利润 {_fmt_num(ni, 1)}m ÷ 第 {k} 年平均股本 {_fmt_num(avg_sh, 2)}m = {cur_sym}{_fmt_num(eps, 2)}/股",
                "source": "03_model.py（股东回报模型）",
                "url": "",
            }
        if dps is not None and div is not None and avg_sh:
            yearly_cells[f"{k}|dps"] = {
                "id": f"yr:{k}:dps",
                "label": f"第 {k} 年每股分红 DPS（基准）",
                "kind": "calc",
                "formula": f"第 {k} 年分红总额 {_fmt_num(div, 1)}m ÷ 第 {k} 年平均股本 {_fmt_num(avg_sh, 2)}m = {cur_sym}{_fmt_num(dps, 2)}/股",
                "source": "03_model.py（股东回报模型）",
                "url": "",
            }
        if pv is not None and fcff is not None and wacc is not None:
            yearly_cells[f"{k}|dcf"] = {
                "id": f"yr:{k}:dcf",
                "label": f"第 {k} 年 FCFF 折现现值（基准）",
                "kind": "calc",
                "formula": f"第 {k} 年 FCFF {_fmt_num(fcff, 1)} ÷ (1 + WACC {_fmt_pct(wacc, 2)})^{k - 0.5:.1f} = {_fmt_num(pv, 1)}（百万{currency}）",
                "source": "03_model.py（年中折现公式）",
                "url": "",
            }
        if sh_end is not None:
            prev_sh = float(sh_end)

    # 2. Sensitivity grids (structured from 03_facts.json, or synthesized from WACC/Ke/g metadata for any grid cell)
    sens = facts.get("sensitivity") or {}
    wacc_grid = sens.get("wacc_grid") or []
    g1_grid = sens.get("g1_grid") or []
    gt_grid = sens.get("gt_grid") or []
    for wi, w in enumerate(wacc_grid):
        w_key = f"{float(w)*100:.2f}%"
        w_key1 = f"{float(w)*100:.1f}%"
        if wi < len(sens.get("wacc_x_g1", [])):
            for gi, val in enumerate(sens["wacc_x_g1"][wi]):
                if val is None or gi >= len(g1_grid):
                    continue
                g_key = f"{float(g1_grid[gi])*100:.1f}%"
                card = {
                    "id": f"sens:g1:{w_key}:{g_key}",
                    "label": f"敏感性：WACC {w_key} × 前5年增长 {g_key}",
                    "kind": "calc",
                    "formula": f"仅将 WACC 调为 {w_key}、前 5 年 EBIT 增速调为 {g_key}（再投资率按增量 ROIIC 同步联动，滚动利率 Ke 保持 {_fmt_pct(ke, 2)}），重算基准每股价值 = {cur_sym}{_fmt_num(val, 2)}",
                    "source": "03_model.py（DCF 二维敏感性重算）",
                    "url": "",
                }
                sens_cells[f"g1|{w_key}|{g_key}"] = card
                sens_cells[f"g1|{w_key1}|{g_key}"] = card
        if wi < len(sens.get("wacc_x_gt", [])):
            for ti, val in enumerate(sens["wacc_x_gt"][wi]):
                if val is None or ti >= len(gt_grid):
                    continue
                gt_key2 = f"{float(gt_grid[ti])*100:.2f}%"
                gt_key1 = f"{float(gt_grid[ti])*100:.1f}%"
                card = {
                    "id": f"sens:gt:{w_key}:{gt_key2}",
                    "label": f"敏感性：WACC {w_key} × 永续增长 {gt_key2}",
                    "kind": "calc",
                    "formula": f"仅将 WACC 调为 {w_key}、永续增长率调为 {gt_key2}（永续再投资率 = g ÷ 永续ROIIC 同步联动，Ke 保持 {_fmt_pct(ke, 2)}），重算基准每股价值 = {cur_sym}{_fmt_num(val, 2)}",
                    "source": "03_model.py（DCF 二维敏感性重算）",
                    "url": "",
                }
                for wk in (w_key, w_key1):
                    for gk in (gt_key2, gt_key1):
                        sens_cells[f"gt|{wk}|{gk}"] = card

    return yearly_cells, sens_cells


def build_route_a_provenance(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact formula + source provenance cards from canonical 03_facts.json."""
    entries: list[dict[str, Any]] = []
    ticker = str(facts.get("ticker", "")).upper()
    currency = str(facts.get("currency", "USD"))
    cur_sym = "$" if currency == "USD" else f"{currency} "
    price = facts.get("current_price")
    shares0 = facts.get("shares0")
    s_val = facts.get("s")
    start_date = facts.get("start_date", "")
    price_date = facts.get("price_date", "")
    bridge = facts.get("bridge") or {}
    scenarios = facts.get("scenarios") or {}
    base_key = facts.get("base_scenario_key", "基准")
    base_sc = scenarios.get(base_key) or {}
    buy_prices = facts.get("buy_prices") or {}

    def add(
        entry_id: str,
        label: str,
        kind: str,
        formula: str,
        source: str,
        tokens: list[str],
        url: str = "",
        priority: int = 10,
    ) -> None:
        clean_tokens = [t for t in tokens if t and len(t) >= 3]
        if not clean_tokens:
            return
        entries.append(
            {
                "id": entry_id,
                "label": label,
                "kind": kind,
                "formula": formula,
                "source": source,
                "url": url,
                "tokens": clean_tokens,
                "priority": priority,
            }
        )

    if price is not None:
        add(
            "current_price",
            f"{ticker} 当前股价（{price_date}）",
            "third_party",
            f"最近交易日收盘/实时快照价 = {cur_sym}{_fmt_num(price, 2)}（估值滚动期 s = {start_date} → {price_date} = {float(s_val or 0):.4f} 年）",
            f"01_market.md · Yahoo Finance ({price_date})",
            _value_variants(price, 2, is_currency=True),
            url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
            priority=30,
        )

    net_debt = bridge.get("net_debt_total")
    cash = bridge.get("cash_and_marketable")
    debt = bridge.get("total_debt")
    non_op = bridge.get("non_operating_assets")
    if net_debt is not None:
        nd_label = "净现金（负净负债）" if float(net_debt) < 0 else "净负债扣减"
        add(
            "bridge_net_debt",
            f"估值桥接：{nd_label}",
            "calc",
            f"总有息负债 {_fmt_num(debt, 1)} − 现金及有价证券 {_fmt_num(cash, 1)}（含优先股/少数股东调节）= {_fmt_num(net_debt, 1)}（百万{currency}）",
            f"01_data.md §5 估值桥接表（{start_date}）→ 03_model.py",
            _value_variants(net_debt, 1, is_currency=False) + _value_variants(abs(float(net_debt)), 0, is_currency=False),
            priority=15,
        )
    if non_op and float(non_op) > 0:
        add(
            "bridge_non_op",
            "非经营资产加回",
            "fact",
            f"资产负债表日（{start_date}）单列非经营资产 = {_fmt_num(non_op, 1)}（百万{currency}），加回至股权价值",
            "01_data.md §5 估值桥接表 → 03_model.py",
            _value_variants(non_op, 1, is_currency=False),
            priority=15,
        )

    for sc_name, sc in scenarios.items():
        is_base = sc_name == base_key
        prio_boost = 5 if is_base else 0
        ps = sc.get("per_share")
        ev = sc.get("ev")
        eq_val = sc.get("eq_val")
        pv_fcff = sc.get("pv_fcff")
        pv_tv = sc.get("pv_tv")
        tv_share = sc.get("tv_share")
        mos = sc.get("current_mos")
        irr = sc.get("irr")
        p10 = sc.get("term_price")
        eps10 = sc.get("eps10")
        cum_dps = sc.get("cum_dps")
        shrink = sc.get("net_share_shrink_end")
        wacc = sc.get("wacc")
        ke = sc.get("ke")
        gt = sc.get("g_term")
        exit_pe = sc.get("exit_pe")

        if ps is not None:
            ev_detail = (
                f"预测期现值 {_fmt_num(pv_fcff, 1)} + 终值现值 {_fmt_num(pv_tv, 1)} = EV {_fmt_num(ev, 1)}"
                if (pv_fcff is not None and pv_tv is not None)
                else f"企业价值 EV {_fmt_num(ev, 1)}"
            )
            add(
                f"dcf_ps_{sc_name}",
                f"{sc_name}情景：每股内在价值（DCF）",
                "calc",
                (
                    f"估值日股权价值 {_fmt_num(eq_val, 1)} ÷ 股本 {_fmt_num(shares0, 1)}m = {cur_sym}{_fmt_num(ps, 2)}/股。"
                    f"其中 {ev_detail}（WACC {_fmt_pct(wacc, 2)}，永续g {_fmt_pct(gt, 2)}），"
                    f"扣除净负债 {_fmt_num(net_debt, 1)}、加非经营资产 {_fmt_num(non_op, 1)} 后按 Ke {_fmt_pct(ke, 2)} 滚动 {float(s_val or 0):.4f} 年。"
                ),
                "03_model.py (Route A FCFF DCF) → 03_facts.json",
                _value_variants(ps, 2, is_currency=True),
                priority=40 + prio_boost,
            )

        if ev is not None:
            ev_formula = (
                f"前 10 年 FCFF 现值 {_fmt_num(pv_fcff, 1)} + 第 10 年终值现值 {_fmt_num(pv_tv, 1)} = {_fmt_num(ev, 1)}（百万{currency}）"
                if (pv_fcff is not None and pv_tv is not None)
                else f"前 10 年 FCFF 现值 + 第 10 年终值现值（WACC {_fmt_pct(wacc, 2)}，永续g {_fmt_pct(gt, 2)}）= {_fmt_num(ev, 1)}（百万{currency}）"
            )
            add(
                f"ev_{sc_name}",
                f"{sc_name}情景：企业价值（EV）",
                "calc",
                ev_formula,
                "03_model.py → 03_facts.json",
                _value_variants(ev, 1, is_currency=False),
                priority=20 + prio_boost,
            )

        if eq_val is not None:
            add(
                f"eq_val_{sc_name}",
                f"{sc_name}情景：估值日股权价值",
                "calc",
                f"(EV {_fmt_num(ev, 1)} − 净负债 {_fmt_num(net_debt, 1)} + 非经营资产 {_fmt_num(non_op, 1)}) × (1 + Ke {_fmt_pct(ke, 2)})^{float(s_val or 0):.4f} − 期间已付分红 = {_fmt_num(eq_val, 1)}（百万{currency}）",
                "03_model.py → 03_facts.json",
                _value_variants(eq_val, 1, is_currency=False),
                priority=20 + prio_boost,
            )

        if tv_share is not None:
            add(
                f"tv_share_{sc_name}",
                f"{sc_name}情景：DCF 终值占比",
                "calc",
                f"终值现值 ÷ 企业价值 EV {_fmt_num(ev, 1)} = {_fmt_pct(tv_share, 1)}（终值占比越高，对 WACC 与永续 g 越敏感）",
                "03_model.py → 03_facts.json",
                _value_variants(tv_share, 1, is_pct=True),
                priority=22 + prio_boost,
            )

        if mos is not None and price is not None and ps is not None:
            add(
                f"mos_{sc_name}",
                f"{sc_name}情景：当前安全边际",
                "calc",
                f"1 − 当前股价 {cur_sym}{_fmt_num(price, 2)} ÷ {sc_name}每股内在价值 {cur_sym}{_fmt_num(ps, 2)} = {_fmt_pct(mos, 1)}",
                "03_model.py → 03_facts.json",
                _value_variants(mos, 1, is_pct=True),
                priority=25 + prio_boost,
            )

        if irr is not None and price is not None and p10 is not None:
            add(
                f"irr_{sc_name}",
                f"{sc_name}情景：现价持有 10 年预计年化回报（IRR）",
                "calc",
                (
                    f"使 −现价 {cur_sym}{_fmt_num(price, 2)} + Σ(每股分红/(1+r)^t)（10年累计 {cur_sym}{_fmt_num(cum_dps, 2)}）"
                    f" + 第10年末股价 {cur_sym}{_fmt_num(p10, 2)}/(1+r)^(10−{float(s_val or 0):.4f}) = 0 的年化收益率 r = {_fmt_pct(irr, 2)}"
                ),
                "03_model.py（10年股东回报模型）→ 03_facts.json",
                _value_variants(irr, 2, is_pct=True),
                priority=35 + prio_boost,
            )

        if p10 is not None and eps10 is not None and exit_pe is not None:
            add(
                f"term_price_{sc_name}",
                f"{sc_name}情景：第 10 年末预测股价",
                "calc",
                f"第 10 年预测 EPS {cur_sym}{_fmt_num(eps10, 2)} × 第 10 年合理退出 PE {float(exit_pe):.1f}x = {cur_sym}{_fmt_num(p10, 2)}",
                "03_model.py（10年股东回报模型）→ 03_facts.json",
                _value_variants(p10, 2, is_currency=True),
                priority=30 + prio_boost,
            )

        if eps10 is not None:
            add(
                f"eps10_{sc_name}",
                f"{sc_name}情景：第 10 年预测 EPS",
                "calc",
                f"第 10 年预测净利润 ÷ 第 10 年平均股本（含分红、回购缩股与 SBC 稀释，10 年年均净缩股 {_fmt_pct(shrink, 2)}）= {cur_sym}{_fmt_num(eps10, 2)}",
                "03_model.py（10年股东回报模型）→ 03_facts.json",
                _value_variants(eps10, 2, is_currency=True),
                priority=20 + prio_boost,
            )

        if cum_dps is not None and float(cum_dps) > 0:
            add(
                f"cum_dps_{sc_name}",
                f"{sc_name}情景：10 年累计每股分红",
                "calc",
                f"第 1 至第 10 年预测每股分红之和 = {cur_sym}{_fmt_num(cum_dps, 2)}/股",
                "03_model.py（10年股东回报模型）→ 03_facts.json",
                _value_variants(cum_dps, 2, is_currency=True),
                priority=18 + prio_boost,
            )

    base_ps = base_sc.get("per_share")
    base_p10 = base_sc.get("term_price")
    base_cum_dps = base_sc.get("cum_dps")
    mos_prices = buy_prices.get("mos_prices") or {}
    ret_prices = buy_prices.get("return_prices") or {}
    buy_cap = buy_prices.get("buy_cap")
    target_ret_pct = buy_prices.get("target_return_pct", 10.0)
    mos_pct = buy_prices.get("margin_of_safety_pct", 30.0)

    for m_label, m_price in mos_prices.items():
        if m_price is None or base_ps is None:
            continue
        is_cap = buy_cap is not None and abs(float(m_price) - float(buy_cap)) < 0.02
        extra = f"；同时因低于 {target_ret_pct:g}% 目标回报最高买价，成为最终买入价上限" if is_cap else ""
        add(
            f"mos_price_{m_label}",
            f"{m_label} 安全边际价格" + ("（= 最终买入价上限）" if is_cap else ""),
            "calc",
            f"基准每股内在价值 {cur_sym}{_fmt_num(base_ps, 2)} × (1 − {m_label}) = {cur_sym}{_fmt_num(m_price, 2)}{extra}",
            "03_model.py → 03_facts.json",
            _value_variants(m_price, 2, is_currency=True),
            priority=45 if is_cap else 32,
        )

    for r_label, r_price in ret_prices.items():
        if r_price is None:
            continue
        add(
            f"ret_price_{r_label}",
            f"{r_label} 目标年化回报最高买入价",
            "calc",
            (
                f"将基准情景未来 10 年每股分红（累计 {cur_sym}{_fmt_num(base_cum_dps, 2)}）与第 10 年末股价 {cur_sym}{_fmt_num(base_p10, 2)} "
                f"按年化 {r_label} 折现回估值日之和 = {cur_sym}{_fmt_num(r_price, 2)}（若现价 IRR > {r_label}，此价格会高于现价）"
            ),
            "03_model.py（10年股东回报模型）→ 03_facts.json",
            _value_variants(r_price, 2, is_currency=True),
            priority=34,
        )

    if buy_cap is not None:
        ret_key = f"{float(target_ret_pct):g}%"
        mos_key = f"{float(mos_pct):g}%"
        rp = ret_prices.get(ret_key)
        mp = mos_prices.get(mos_key)
        add(
            "buy_cap",
            f"最终买入价上限（{ret_key} 回报 / {mos_key} 安全边际）",
            "calc",
            f"min({ret_key}目标回报最高买价 {cur_sym}{_fmt_num(rp, 2)}, {mos_key}安全边际价 {cur_sym}{_fmt_num(mp, 2)}) = {cur_sym}{_fmt_num(buy_cap, 2)}",
            "03_model.py → 03_facts.json",
            _value_variants(buy_cap, 2, is_currency=True),
            priority=50,
        )

    rev_g = facts.get("reverse_g")
    if rev_g is not None and price is not None:
        add(
            "reverse_g",
            "反向估值：当前股价隐含 10 年统一 EBIT 增速",
            "calc",
            (
                f"求解使估值日基准 DCF 每股价值恰好等于当前股价 {cur_sym}{_fmt_num(price, 2)} 的未来 10 年统一 EBIT 年增速 g = {_fmt_pct(rev_g, 2)}"
                f"（其余 WACC、永续 g、ROIIC 与桥接项维持基准不变，代回误差 < $0.01）"
            ),
            "03_model.py (brentq 反向求解) → 03_facts.json",
            _value_variants(rev_g, 2, is_pct=True),
            priority=38,
        )

    entries.sort(key=lambda e: int(e.get("priority", 0)), reverse=True)
    return entries


def _canonical_assumption_key(label: str) -> str | None:
    s = re.sub(r"\[[^\]]*\]", "", label).strip()
    if re.search(r"营业利润增长|EBIT\s*增长|营收增长", s, re.IGNORECASE):
        return "ebit_growth"
    if re.search(r"再投资率", s):
        return "reinv"
    if re.search(r"永续.*ROIIC|永续.*增长|永续g", s, re.IGNORECASE):
        return "g_term"
    if re.search(r"ROIIC", s, re.IGNORECASE):
        return "roiic"
    if re.search(r"有效税率|税率", s):
        return "tax_rate"
    if re.search(r"WACC|股权资本成本|\bKe\b", s, re.IGNORECASE):
        return "wacc_ke"
    if re.search(r"第\s*10\s*年.*PE|期末.*PE|合理.*倍数|P/AFFO", s, re.IGNORECASE):
        return "exit_pe"
    if re.search(r"分红率|分红比例", s):
        return "payout"
    if re.search(r"股权激励|SBC.*稀释", s, re.IGNORECASE):
        return "sbc"
    if re.search(r"现金.*收益率|短投.*收益率", s):
        return "cash_rate"
    if re.search(r"债务利率|存量债|新增债", s):
        return "debt_rate"
    if re.search(r"资本结构|目标债务.*总资本|债务.*总资本", s):
        return "target_debt_weight"
    if re.search(r"目标.*(?:负债|债务)", s):
        return "target_lev"
    return None


def build_assumptions_provenance(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Parse 02_assumptions.md (B0 segment roll-up + B parameter table) for Stage 2/4 hover provenance."""
    ap = run_dir / "02_assumptions.md"
    if not ap.exists():
        return {}
    text = ap.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # 1. Extract compact B0 segment roll-up summary if present
    b0_rows: list[str] = []
    in_b0 = False
    for ln in lines:
        if re.match(r"^\s*##\s*B0\b", ln, re.IGNORECASE):
            in_b0 = True
            continue
        if in_b0 and re.match(r"^\s*##\s+", ln):
            break
        if in_b0 and ln.lstrip().startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) >= 5 and not re.match(r"^[-:\s]+$", cells[0]) and "分部" not in cells[0]:
                b0_rows.append(f"{cells[0]}: 5Y CAGR {cells[2] if len(cells) > 2 else ''}, 第5年EBIT {cells[5] if len(cells) > 5 else cells[-1]}")
    b0_summary = "；".join(b0_rows[:5])

    # 2. Parse B parameter table rows: |参数|历史参考|悲观|基准|乐观|推导依据|
    out: dict[str, dict[str, Any]] = {}
    in_b = False
    for ln in lines:
        if re.match(r"^\s*##\s*B\.", ln, re.IGNORECASE):
            in_b = True
            continue
        if in_b and re.match(r"^\s*##\s+", ln):
            break
        if in_b and ln.lstrip().startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) < 5 or re.match(r"^[-:\s]+$", cells[0]) or cells[0] == "参数":
                continue
            param_name = cells[0]
            hist = cells[1] if len(cells) > 1 else ""
            bear = cells[2] if len(cells) > 2 else ""
            base = cells[3] if len(cells) > 3 else ""
            bull = cells[4] if len(cells) > 4 else ""
            rationale = cells[5] if len(cells) > 5 else ""

            key = _canonical_assumption_key(param_name)
            if not key:
                continue
            entry = {
                "param": param_name,
                "historical": hist,
                "bear": bear,
                "base": base,
                "bull": bull,
                "rationale": rationale,
                "b0_summary": b0_summary if key == "ebit_growth" else "",
            }
            if key not in out:
                out[key] = entry
            else:
                # Merge paired rows (e.g. 前5年 + 后5年 EBIT growth or WACC + Ke)
                prev = out[key]
                prev["param"] = f"{prev['param']} / {param_name}"
                if hist and hist not in prev["historical"] and hist != "同上":
                    prev["historical"] = f"{prev['historical']}；{hist}"
                prev["bear"] = f"{prev['bear']} / {bear}"
                prev["base"] = f"{prev['base']} / {base}"
                prev["bull"] = f"{prev['bull']} / {bull}"
                if rationale and rationale not in prev["rationale"]:
                    prev["rationale"] = f"{prev['rationale']}；{rationale}"
    return out


def _build_assumption_prose_entries(
    assumptions_map: dict[str, dict[str, Any]],
    facts: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Create prose-level orange [假设] hover cards for key Stage 2 assumptions in 04_report.md / 03_valuation.md."""
    entries: list[dict[str, Any]] = []
    if not assumptions_map and not facts:
        return entries

    base_sc = {}
    if facts:
        base_sc = (facts.get("scenarios") or {}).get(facts.get("base_scenario_key", "基准")) or {}

    def _add(entry_id: str, label: str, formula: str, source: str, tokens: list[str]) -> None:
        clean = [t for t in dict.fromkeys(tokens) if t and len(t) >= 3]
        if not clean:
            return
        entries.append(
            {
                "id": entry_id,
                "label": label,
                "kind": "assumption",
                "formula": formula,
                "source": source,
                "url": "",
                "tokens": clean,
                "priority": 12,
            }
        )

    def _split_pair(val: str) -> list[str]:
        return [p.strip() for p in re.split(r"\s*/\s*|\s*／\s*", val or "") if p.strip()]

    # 1. 前/后 5 年 EBIT 增长率 (with B0 segment roll-up!)
    eg = assumptions_map.get("ebit_growth")
    if eg:
        base_parts = _split_pair(eg.get("base", ""))
        bear_parts = _split_pair(eg.get("bear", ""))
        bull_parts = _split_pair(eg.get("bull", ""))
        if base_parts:
            g1_tok = base_parts[0]
            if re.match(r"^\d+(?:\.\d+)?%$", g1_tok):
                g1_lines = [
                    f"三情景前 5 年 EBIT 增速：悲观 {bear_parts[0] if bear_parts else '-'} ｜ 基准 {g1_tok} ｜ 乐观 {bull_parts[0] if bull_parts else '-'}"
                ]
                if eg.get("b0_summary"):
                    g1_lines.append(f"B0 分部加总反推：{eg['b0_summary']}")
                if eg.get("rationale"):
                    g1_lines.append(f"推导依据：{eg['rationale']}")
                _add(
                    "assump_prose_g1",
                    "阶段 2 假设：基准前 5 年营业利润增长率",
                    "\n".join(g1_lines),
                    "02_assumptions.md §B0 分部汇总 & §B 参数表",
                    [g1_tok],
                )
        if len(base_parts) >= 2:
            g2_tok = base_parts[1]
            if re.match(r"^\d+(?:\.\d+)?%$", g2_tok) and g2_tok != base_parts[0]:
                g2_lines = [
                    f"三情景后 5 年 EBIT 增速：悲观 {bear_parts[1] if len(bear_parts) > 1 else '-'} ｜ 基准 {g2_tok} ｜ 乐观 {bull_parts[1] if len(bull_parts) > 1 else '-'}"
                ]
                if eg.get("rationale"):
                    g2_lines.append(f"推导依据：{eg['rationale']}")
                _add(
                    "assump_prose_g2",
                    "阶段 2 假设：基准后 5 年营业利润增长率",
                    "\n".join(g2_lines),
                    "02_assumptions.md §B 参数表",
                    [g2_tok],
                )

    # 2. WACC & Ke
    wk = assumptions_map.get("wacc_ke") or {}
    wacc_v = base_sc.get("wacc")
    if wacc_v is not None:
        w1 = f"{float(wacc_v)*100:.1f}%"
        w2 = f"{float(wacc_v)*100:.2f}%"
        w_lines = [f"基准 WACC = {w2}"]
        if wk.get("historical"):
            w_lines.append(f"利率与 Beta 参考：{wk['historical']}")
        if wk.get("rationale"):
            w_lines.append(f"推导依据：{wk['rationale']}")
        _add(
            "assump_prose_wacc",
            "阶段 2 假设：加权平均资本成本（WACC）",
            "\n".join(w_lines),
            "02_assumptions.md §B 参数表（CAPM + 目标资本结构）",
            [w2, w1],
        )

    ke_v = base_sc.get("ke")
    if ke_v is not None and ke_v != wacc_v:
        k1 = f"{float(ke_v)*100:.1f}%"
        k2 = f"{float(ke_v)*100:.2f}%"
        k_lines = [f"基准股权资本成本 Ke = {k2}"]
        if wk.get("historical"):
            k_lines.append(f"CAPM 输入：{wk['historical']}")
        if wk.get("rationale"):
            k_lines.append(f"推导依据：{wk['rationale']}")
        _add(
            "assump_prose_ke",
            "阶段 2 假设：股权资本成本（Ke）",
            "\n".join(k_lines),
            "02_assumptions.md §B 参数表（CAPM）",
            [k2, k1],
        )

    # 3. 永续增长率 g_term
    gt_v = base_sc.get("g_term")
    gt_meta = assumptions_map.get("g_term") or {}
    if gt_v is not None:
        g1s = f"{float(gt_v)*100:.1f}%"
        g2s = f"{float(gt_v)*100:.2f}%"
        gt_lines = [f"基准永续增长率 g = {g2s}"]
        if gt_meta.get("bear") or gt_meta.get("bull"):
            gt_lines.append(f"三情景：悲观 {gt_meta.get('bear', '-')} ｜ 基准 {gt_meta.get('base', g1s)} ｜ 乐观 {gt_meta.get('bull', '-')}")
        if gt_meta.get("rationale"):
            gt_lines.append(f"推导依据：{gt_meta['rationale']}")
        _add(
            "assump_prose_gterm",
            "阶段 2 假设：永续增长率（g）",
            "\n".join(gt_lines),
            "02_assumptions.md §B 参数表（名义增速一致性锚定）",
            [g2s, g1s],
        )

    # 4. 第 10 年合理退出 PE
    pe_v = base_sc.get("exit_pe")
    pe_meta = assumptions_map.get("exit_pe") or {}
    if pe_v is not None:
        pe_f = float(pe_v)
        pe_toks = [f"{pe_f:.1f}x"]
        if abs(pe_f - round(pe_f)) < 1e-6:
            pe_toks.append(f"{int(round(pe_f))}x")
        pe_lines = [f"基准第 10 年合理退出 PE = {pe_f:.1f}x"]
        if pe_meta.get("historical"):
            pe_lines.append(f"历史与同业参考：{pe_meta['historical']}")
        if pe_meta.get("bear") or pe_meta.get("bull"):
            pe_lines.append(f"三情景：悲观 {pe_meta.get('bear', '-')} ｜ 基准 {pe_meta.get('base', pe_toks[0])} ｜ 乐观 {pe_meta.get('bull', '-')}")
        if pe_meta.get("rationale"):
            pe_lines.append(f"推导依据：{pe_meta['rationale']}")
        _add(
            "assump_prose_exit_pe",
            "阶段 2 假设：第 10 年合理退出 PE",
            "\n".join(pe_lines),
            "02_assumptions.md §B 参数表",
            pe_toks,
        )

    return entries


def build_artifact_provenance(
    run_dir: Path,
    filename: str,
    cache_dir: Path | None = None,
    library_dir: Path | None = None,
) -> dict[str, Any]:
    """Return V2 unified provenance payload (global auto entries + XBRL/yearly/sensitivity/assumptions cell maps)."""
    clean = Path(filename).name
    auto_entries: list[dict[str, Any]] = []
    xbrl_cells: dict[str, dict[str, Any]] = {}
    yearly_cells: dict[str, dict[str, Any]] = {}
    sens_cells: dict[str, dict[str, Any]] = {}
    assumptions_map: dict[str, dict[str, Any]] = {}
    base_meta: dict[str, Any] = {}

    # Resolve ticker from state.json
    ticker = ""
    state_path = run_dir / "state.json"
    if state_path.exists():
        try:
            ticker = str(json.loads(state_path.read_text(encoding="utf-8")).get("ticker", "")).upper()
        except Exception:
            ticker = ""

    # 1. XBRL cell-level provenance for historical & report artifacts (zero network)
    if ticker and (cache_dir or library_dir) and clean in ("01a_core.md", "01b_history.md", "01_data.md", "04_report.md"):
        xbrl_cells = build_xbrl_cell_provenance(
            ticker,
            cache_dir or (library_dir.parent / ".cache" if library_dir else Path(".cache")),
            library_dir=library_dir,
        )

    # 2. Stage 2 assumptions provenance for 02_assumptions.md, 03_valuation.md, 03b_critique.md, and 04_report.md
    if clean in ("02_assumptions.md", "03_valuation.md", "03b_critique.md", "04_report.md"):
        assumptions_map = build_assumptions_provenance(run_dir)

    # 3. Valuation facts (summary + 10-year forecast + sensitivity)
    facts_loaded: dict[str, Any] | None = None
    facts_path = run_dir / "03_facts.json"
    if facts_path.exists() and clean in ("03_valuation.md", "03b_critique.md", "04_report.md", "01_market.md"):
        try:
            facts_loaded = normalize_facts_payload(json.loads(facts_path.read_text(encoding="utf-8")))
            all_entries = build_route_a_provenance(facts_loaded)
            if clean == "01_market.md":
                auto_entries = [e for e in all_entries if e["id"] == "current_price"]
            else:
                auto_entries = all_entries
                yearly_cells, sens_cells = build_yearly_and_sensitivity_provenance(facts_loaded, run_dir)
                base_sc = (facts_loaded.get("scenarios") or {}).get(facts_loaded.get("base_scenario_key", "基准")) or {}
                base_meta = {
                    "ticker": ticker or facts_loaded.get("ticker", ""),
                    "currency": facts_loaded.get("currency", "USD"),
                    "wacc": base_sc.get("wacc"),
                    "ke": base_sc.get("ke"),
                    "g_term": base_sc.get("g_term"),
                }
        except Exception:
            auto_entries = []

    # 4. Append prose-level assumption hover entries (lower priority than exact DCF/IRR outputs)
    if clean in ("03_valuation.md", "03b_critique.md", "04_report.md") and (assumptions_map or facts_loaded):
        prose_assumps = _build_assumption_prose_entries(assumptions_map, facts_loaded)
        auto_entries = sorted(auto_entries + prose_assumps, key=lambda e: int(e.get("priority", 0)), reverse=True)

    return {
        "filename": clean,
        "ticker": ticker,
        "auto_entries": auto_entries,
        "xbrl_cells": xbrl_cells,
        "yearly_cells": yearly_cells,
        "sens_cells": sens_cells,
        "assumptions_map": assumptions_map,
        "base_meta": base_meta,
    }
