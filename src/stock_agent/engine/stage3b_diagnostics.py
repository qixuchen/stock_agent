"""Deterministic Python diagnostics for Stage 3B (Valuation Method Critique & Verdict).

Extracts objective structural, cycle, sample-size, and cross-method divergence signals
from 03_facts.json and 01_data.md so Stage 3B can perform an IC-grade methodology
critique without mental math or missed anomalies.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Stage3BDiagnostics:
    route: str = "A"
    flags: list[str] = field(default_factory=list)
    method_snapshots: list[str] = field(default_factory=list)
    prompt_banner: str = ""


def _parse_peer_table_signals(data_md: str) -> dict[str, Any]:
    """Best-effort extraction of peer count & missing-multiple signals from 01_data.md §7."""
    info: dict[str, Any] = {
        "peer_tickers": [],
        "missing_pfcf_peers": [],
        "missing_pe_peers": [],
        "peer_pe_values": [],
    }
    if not data_md:
        return info

    in_peer_table = False
    headers: list[str] = []
    for raw_line in data_md.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            if in_peer_table and info["peer_tickers"]:
                break
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3:
            continue
        # Detect peer table header row
        h0 = cells[0]
        if any(k in h0 for k in ("同业", "公司")) and any("PE" in c.upper() for c in cells[1:]):
            in_peer_table = True
            headers = cells
            continue
        if not in_peer_table:
            continue
        if all(set(c) <= {"-", ":", " "} for c in cells):
            continue
        first = cells[0].replace("**", "").strip()
        if any(k in first for k in ("中位数", "均值", "合计")):
            break
        if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,6}", first):
            info["peer_tickers"].append(first)
            for idx, h in enumerate(headers[1:], start=1):
                if idx >= len(cells):
                    break
                val = cells[idx]
                h_up = h.upper()
                if "P/FCF" in h_up:
                    if any(m in val for m in ("缺失", "N/A", "—", "-")):
                        info["missing_pfcf_peers"].append(first)
                elif "PE" in h_up and "P/FCF" not in h_up:
                    if any(m in val for m in ("缺失", "N/A", "—")):
                        info["missing_pe_peers"].append(first)
                    else:
                        m_num = re.search(r"(\d+(?:\.\d+)?)", val)
                        if m_num:
                            try:
                                info["peer_pe_values"].append((first, float(m_num.group(1))))
                            except ValueError:
                                pass
    return info


def build_stage3b_diagnostics(run_dir: Path) -> Stage3BDiagnostics:
    """Build deterministic diagnostic signals and prompt banner for Stage 3B."""
    diag = Stage3BDiagnostics()
    facts_path = run_dir / "03_facts.json"
    data_path = run_dir / "01_data.md"

    data_md = data_path.read_text(encoding="utf-8", errors="replace") if data_path.exists() else ""
    peer_info = _parse_peer_table_signals(data_md)

    facts: dict[str, Any] | None = None
    if facts_path.exists():
        try:
            facts = json.loads(facts_path.read_text(encoding="utf-8"))
        except Exception:
            facts = None

    if not facts:
        diag.flags.append(
            "NO_STRUCTURED_FACTS: 未发现 03_facts.json（非路线 A 或旧版产物），请直接依据 03_valuation.md 与 01_data.md 逐项评估各方法合理性。"
        )
        diag.prompt_banner = (
            "===== [SYSTEM_STAGE3B_DIAGNOSTIC_BRIEF] =====\n"
            + "\n".join(f"- {f}" for f in diag.flags)
            + "\n===== END OF SYSTEM_STAGE3B_DIAGNOSTIC_BRIEF ====="
        )
        return diag

    route = str(facts.get("route", "A")).upper()
    diag.route = route
    base_key = str(facts.get("base_scenario_key", "基准"))
    scenarios = facts.get("scenarios", {})
    base = scenarios.get(base_key, {})
    cur_price = facts.get("current_price")
    shares0 = facts.get("shares0")
    ni0 = facts.get("ni0")
    ebit0 = facts.get("ebit0")
    aaa_yield = facts.get("aaa_bond_yield")
    pretax0 = facts.get("pretax0")

    base_ps = base.get("per_share")
    tv_share = base.get("tv_share")
    irr = base.get("irr")
    wacc = base.get("wacc")
    ke = base.get("ke")
    sbc_dil = base.get("sbc_dilution_rate")
    net_shrink = base.get("net_share_shrink_end")
    ri1 = base.get("ri1")
    ri2 = base.get("ri2")

    # 1. DCF structure & scenario spread
    if base_ps is not None:
        diag.method_snapshots.append(
            f"DCF 基准每股价值 = {base_ps:.2f}（当前股价 {cur_price:.2f}，安全边际 {(base.get('current_mos') or 0) * 100:+.1f}%）"
            if cur_price
            else f"DCF 基准每股价值 = {base_ps:.2f}"
        )
    if tv_share is not None:
        if tv_share >= 0.65:
            diag.flags.append(
                f"HIGH_TV_SHARE: DCF 终值现值占企业价值 {tv_share * 100:.1f}%（≥65%），估值高度依赖长期 WACC（{(wacc or 0)*100:.2f}%）与永续增长率（{(base.get('g_term') or 0)*100:.2f}%）。"
            )
        else:
            diag.method_snapshots.append(f"DCF 终值占比 = {tv_share * 100:.1f}%（结构较均衡）")

    per_shares = [
        float(sc["per_share"])
        for sc in scenarios.values()
        if isinstance(sc, dict) and sc.get("per_share") is not None and float(sc["per_share"]) > 0
    ]
    if len(per_shares) >= 2:
        lo_ps, hi_ps = min(per_shares), max(per_shares)
        spread = hi_ps / lo_ps if lo_ps > 0 else 0.0
        if spread >= 1.8:
            diag.flags.append(
                f"WIDE_SCENARIO_SPREAD: 三情景每股价值区间 {lo_ps:.2f}–{hi_ps:.2f}（乐观/悲观 = {spread:.2f}x），说明核心经营假设（增速/再投资/ROIIC）弹性大。"
            )

    # 2. DCF vs Shareholder Return (IRR) divergence & SBC dilution flag
    buy_prices = facts.get("buy_prices", {})
    ret_prices = buy_prices.get("return_prices", {})
    target_ret = buy_prices.get("target_return_pct", 10.0)
    target_key = f"{target_ret:g}%"
    target_ret_price = ret_prices.get(target_key) or ret_prices.get("10%")
    if base_ps and target_ret_price:
        gap_pct = (float(target_ret_price) - float(base_ps)) / float(base_ps)
        diag.method_snapshots.append(
            f"股东回报模型：现价预期 IRR = {(irr or 0)*100:.2f}%，{target_key} 目标回报最高买价 = {float(target_ret_price):.2f}（较 DCF 基准 {gap_pct*100:+.1f}%）"
        )
        if abs(gap_pct) >= 0.25:
            diag.flags.append(
                f"DCF_VS_IRR_CONFLICT: 股东回报模型 {target_key} 买价（{float(target_ret_price):.2f}）与 DCF 基准（{float(base_ps):.2f}）偏差达 {gap_pct*100:+.1f}%（≥25%），必须定量剖析退出 PE（{base.get('exit_pe')}x）、自动回购缩股与折现率口径差异。"
            )
    if sbc_dil is not None and float(sbc_dil) == 0.0 and net_shrink and float(net_shrink) > 0.005:
        diag.flags.append(
            f"ZERO_SBC_DILUTION_OPTIMISM: 模型因缺回购前新增股数将 SBC 稀释机械设为 0.0%，叠加剩余现金自动全额回购得出年均净缩股 {float(net_shrink)*100:.2f}%，使股东回报模型 IRR 与目标买价存在系统性偏高风险。"
        )

    # 3. Equity-Bond check
    if pretax0 and shares0 and cur_price and aaa_yield:
        cur_pretax_yield = (float(pretax0) / float(shares0)) / float(cur_price)
        spread_bp = (cur_pretax_yield - float(aaa_yield)) * 100
        diag.method_snapshots.append(
            f"股权债券法：当前税前盈利收益率 {cur_pretax_yield*100:.2f}% vs AAA 债 {float(aaa_yield)*100:.2f}%（利差 {spread_bp:+.2f}pct）"
        )
        if cur_pretax_yield < float(aaa_yield):
            diag.flags.append(
                f"EQUITY_BOND_BELOW_AAA: 当前税前盈利收益率（{cur_pretax_yield*100:.2f}%）低于 AAA 优质债（{float(aaa_yield)*100:.2f}%），且该法未扣除高额再投资/Capex，当前仅作远期安全垫参考。"
            )

    # 4. Relative valuation sub-multiples & Capex / FCF / Peer distortion signals
    rel_list = facts.get("relative") or []
    rel_by_type: dict[str, dict[str, Any]] = {}
    ttm_fcf_ps: float | None = None

    for item in rel_list:
        label = str(item.get("label", ""))
        imp_ps = item.get("implied_ps")
        mult = item.get("multiple")
        metric = item.get("metric")
        vs_px = item.get("vs_price_pct")
        if imp_ps is not None:
            vs_dcf = ((float(imp_ps) - float(base_ps)) / float(base_ps)) if base_ps else None
            vs_dcf_str = f"，较 DCF {vs_dcf*100:+.1f}%" if vs_dcf is not None else ""
            vs_px_str = f"，较现价 {float(vs_px)*100:+.1f}%" if vs_px is not None else ""
            diag.method_snapshots.append(
                f"相对估值【{label}】：倍数 {mult}x → 隐含每股 {float(imp_ps):.2f}（{vs_px_str.lstrip('，')}{vs_dcf_str}）"
            )
            if "P/FCF" in label.upper() and metric is not None:
                ttm_fcf_ps = float(metric)
            if "同业" in label and "PE" in label.upper() and "P/FCF" not in label.upper():
                rel_by_type["peer_pe"] = item
            elif "同业" in label and "EV/EBIT" in label.upper():
                rel_by_type["peer_ev_ebit"] = item
            elif "同业" in label and "P/FCF" in label.upper():
                rel_by_type["peer_pfcf"] = item
        else:
            diag.method_snapshots.append(f"相对估值【{label}】：N/A（缺失或样本不足）")

    # 4a. Check TTM FCF / Normalized NI cash conversion distortion (Capex peak)
    if ttm_fcf_ps is not None and shares0 and ni0 and float(ni0) > 0:
        ttm_fcf_total = ttm_fcf_ps * float(shares0)
        fcf_to_ni = ttm_fcf_total / float(ni0)
        if fcf_to_ni < 0.65:
            diag.flags.append(
                f"CAPEX_PEAK_FCF_DISTORTION: 当期 TTM FCF（约 {ttm_fcf_total:,.0f}）仅为正常化净利润（{float(ni0):,.0f}）的 {fcf_to_ni*100:.1f}%（且前 5 年再投资率高达 {(ri1 or 0)*100:.0f}%，后 5 年回落至 {(ri2 or 0)*100:.0f}%）；直接用当期被扩张性 Capex 压扁的 FCF 乘以历史/同业 P/FCF 倍数会产生严重系统性低估。"
            )

    # 4b. Check Peer PE vs Peer EV/EBIT divergence
    if "peer_pe" in rel_by_type and "peer_ev_ebit" in rel_by_type:
        p_pe_ps = float(rel_by_type["peer_pe"]["implied_ps"])
        p_ev_ps = float(rel_by_type["peer_ev_ebit"]["implied_ps"])
        if p_ev_ps > 0:
            ratio_gap = abs(p_pe_ps - p_ev_ps) / p_ev_ps
            if ratio_gap >= 0.30:
                diag.flags.append(
                    f"PEER_PE_VS_EVEBIT_DIVERGENCE: 同业远期 PE 隐含价（{p_pe_ps:.2f}）与同业 EV/EBIT 隐含价（{p_ev_ps:.2f}）差距高达 {ratio_gap*100:.1f}%，提示同业组内存在显著杠杆差异、Non-GAAP 盈利口径错配或商业模式异质性。"
                )

    # 4c. Peer sample survivorship bias for P/FCF & low-PE outlier cluster
    total_peers = len(peer_info["peer_tickers"])
    miss_pfcf = peer_info["missing_pfcf_peers"]
    if total_peers > 0 and miss_pfcf:
        diag.flags.append(
            f"PEER_PFCF_SURVIVORSHIP_BIAS: 同业组共 {total_peers} 家（{', '.join(peer_info['peer_tickers'])}），其中 {len(miss_pfcf)} 家（{', '.join(miss_pfcf)}）P/FCF 缺失，有效样本仅 {total_peers - len(miss_pfcf)} 家，存在重资本同业被自动剔除导致的幸存者偏差。"
        )
    pe_vals = peer_info["peer_pe_values"]
    if len(pe_vals) >= 3:
        vals_only = [v for _, v in pe_vals]
        if max(vals_only) / max(min(vals_only), 0.1) >= 2.5:
            pairs_str = ", ".join(f"{t}:{v:.1f}x" for t, v in pe_vals)
            diag.flags.append(
                f"PEER_DISPERSION_HIGH: 同业 PE 极度离散（{pairs_str}，最高/最低 = {max(vals_only)/max(min(vals_only), 0.1):.1f}x），说明同业池异质性强，直接取简单中位数需严格审视可比性。"
            )

    lines = [
        "===== [SYSTEM_STAGE3B_DIAGNOSTIC_BRIEF] =====",
        f"估值路线：{route}；分析对象：{facts.get('company', '')}（{facts.get('ticker', '')}）",
        "",
        "### 一、各方法基准输出快照（已由 Python 校验，严禁重算或改数）",
    ]
    lines.extend(f"- {s}" for s in diag.method_snapshots)
    lines.append("")
    lines.append("### 二、Python 自动检测到的客观方法论异常信号（必须在评议中逐条回应）")
    if diag.flags:
        lines.extend(f"- {f}" for f in diag.flags)
    else:
        lines.append("- 未触发显著异常红旗，请常规逐项审视各方法适用性与前提边界。")
    lines.append("===== END OF SYSTEM_STAGE3B_DIAGNOSTIC_BRIEF =====")

    diag.prompt_banner = "\n".join(lines)
    return diag
