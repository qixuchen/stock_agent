"""Deterministic Financial Metrics Lookup Ledger (指标查询表) for each analysis run.

Aggregates formulas, company-specific substituted calculations, multi-period evolution
(historical -> Years 1-5 -> Years 6-10 -> terminal), three-scenario comparisons,
Stage 2 rationales, and source links for every core financial metric in the valuation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stock_agent.engine.provenance import build_assumptions_provenance, normalize_facts_payload


def _fnum(v: float | None, dec: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):,.{dec}f}"


def _fpct(v: float | None, dec: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{float(v) * 100:.{dec}f}%"


def _split_pair(val: str) -> list[str]:
    import re

    return [p.strip() for p in re.split(r"\s*/\s*|\s*／\s*", val or "") if p.strip()]


def build_metrics_ledger(run_dir: Path) -> dict[str, Any]:
    """Build the complete structured financial metrics lookup table for a run."""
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
    currency = str(facts.get("currency", "USD"))
    cur = "$" if currency == "USD" else f"{currency} "

    scenarios = facts.get("scenarios") or {}
    base_key = facts.get("base_scenario_key", "基准")
    bear_sc = scenarios.get("悲观") or {}
    base_sc = scenarios.get(base_key) or {}
    bull_sc = scenarios.get("乐观") or {}
    bridge = facts.get("bridge") or {}
    buy_prices = facts.get("buy_prices") or {}
    yearly = facts.get("base_yearly_rows") or []

    ebit0 = facts.get("ebit0")
    shares0 = facts.get("shares0")
    price = facts.get("current_price")
    s_val = facts.get("s")
    start_date = facts.get("start_date", "")
    price_date = facts.get("price_date", "")

    def _sc_dict(key: str, fmt_fn=None) -> dict[str, str]:
        out: dict[str, str] = {}
        for nm, sc in (("悲观", bear_sc), ("基准", base_sc), ("乐观", bull_sc)):
            v = sc.get(key)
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

    metrics: list[dict[str, Any]] = []

    def add_metric(
        mid: str,
        name: str,
        category: str,
        aliases: list[str],
        definition: str,
        formula: str,
        current_value: str,
        calculation: str,
        timeline: list[dict[str, str]] | None = None,
        sc_table: dict[str, str] | None = None,
        rationale: str = "",
        source: str = "",
        url: str = "",
    ) -> None:
        metrics.append(
            {
                "id": mid,
                "name": name,
                "category": category,
                "aliases": aliases,
                "definition": definition,
                "formula": formula,
                "current_value": current_value,
                "calculation": calculation,
                "timeline": timeline or [],
                "scenarios": sc_table or {},
                "rationale": rationale,
                "source": source,
                "url": url,
            }
        )

    # ============================================================
    # Group 1: 盈利与现金流
    # ============================================================
    add_metric(
        mid="ebit_norm",
        name="正常化营业利润（Normalized EBIT）",
        category="盈利与现金流",
        aliases=["TTM正常化EBIT", "正常化EBIT", "正常化营业利润", "营业利润", "EBIT"],
        definition="剔除非经常性一次性项目（如重组、大额罚款或估值型薪酬）后的核心主营经营利润，作为路线 A DCF 的预测起点。",
        formula="正常化 EBIT = 报告 TTM 营业利润 ± 非经常性经营项调整",
        current_value=f"{cur}{_fnum(ebit0, 1)}m" if ebit0 is not None else "见 01_data.md §4",
        calculation=(
            f"预测起点（{start_date}）TTM 正常化 EBIT = {cur}{_fnum(ebit0, 1)}m"
            if ebit0 is not None
            else "详见 01_data.md §4 正常化表"
        ),
        timeline=[
            {"stage": "预测起点 (TTM)", "value": f"{cur}{_fnum(ebit0, 1)}m" if ebit0 else "见01_data", "note": "正常化基数"},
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
    )

    add_metric(
        mid="nopat",
        name="税后营业利润（NOPAT）",
        category="盈利与现金流",
        aliases=["税后营业利润", "税后EBIT", "NOPAT"],
        definition="不考虑资本结构（债务利息）影响时，主营业务每年产生的纯税后经营利润。",
        formula="NOPAT = 营业利润 (EBIT) × (1 − 有效税率)",
        current_value=(
            f"{cur}{_fnum(ebit0 * (1 - 0.18), 1)}m（约）"
            if (ebit0 and not amap.get("tax_rate"))
            else f"EBIT × (1 − {(amap.get('tax_rate') or {}).get('base', '税率')})"
        ),
        calculation=f"起点正常化 EBIT {_fnum(ebit0, 1)}m × (1 − 基准有效税率 {(amap.get('tax_rate') or {}).get('base', '见02_assumptions')})",
        source="03_model.py (Route A DCF)",
    )

    y1_fcff = yearly[0]["core_cf"] if yearly else None
    y10_fcff = yearly[9]["core_cf"] if len(yearly) >= 10 else None
    add_metric(
        mid="fcff",
        name="企业自由现金流（FCFF / 核心现金流）",
        category="盈利与现金流",
        aliases=["核心现金流FCFF", "核心FCFF", "核心现金流", "自由现金流", "FCFF", "FCF"],
        definition="归属于全体资本提供者（股东+债权人）的可自由支配现金流；DCF 模型按 WACC 对未来 10 年 FCFF 折现。",
        formula="FCFF = NOPAT × (1 − 再投资率) = EBIT × (1 − 有效税率) × (1 − 再投资率)",
        current_value=(
            f"第1年 {cur}{_fnum(y1_fcff, 1)}m → 第10年 {cur}{_fnum(y10_fcff, 1)}m"
            if (y1_fcff is not None and y10_fcff is not None)
            else "见 03_valuation.md §1 逐年表"
        ),
        calculation="每年先按营业利润增长率推算 EBIT，扣除有效税率得 NOPAT，再扣除净再投资（NOPAT × 再投资率）得到当年 FCFF。",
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
        source="03_model.py → 03_valuation.md §1",
    )

    reinv_m = amap.get("reinv") or {}
    reinv_base_parts = _split_pair(reinv_m.get("base", ""))
    gt_b = base_sc.get("g_term")
    roiic_m = amap.get("roiic") or {}
    roiic_base_parts = _split_pair(roiic_m.get("base", ""))
    term_roiic_str = roiic_base_parts[-1] if roiic_base_parts else ""
    term_ri_str = "g ÷ 永续ROIIC"
    try:
        if gt_b is not None and term_roiic_str.endswith("%"):
            tr = float(term_roiic_str.rstrip("%")) / 100.0
            if tr > 0:
                term_ri_str = f"{gt_b / tr * 100:.1f}%"
    except Exception:
        pass

    add_metric(
        mid="reinvestment_rate",
        name="再投资率（Reinvestment Rate）",
        category="盈利与现金流",
        aliases=["前/后5年再投资率", "前/后五年再投资率", "再投资率", "净再投资"],
        definition="企业为支撑未来增长，把税后营业利润（NOPAT）重新投入资本开支与营运资金的比例；其余 (1 − 再投资率) 转化为自由现金流 FCFF。",
        formula="再投资率 = 净再投资 ÷ NOPAT = (CapEx − 折旧摊销 + 营运资金变动) ÷ NOPAT；且满足 增长率 ≈ 再投资率 × ROIIC + 非再投资增长",
        current_value=reinv_m.get("base", "见 02_assumptions.md"),
        calculation=f"历史参考：{reinv_m.get('historical', '见01_data')}；基准前/后 5 年 = {reinv_m.get('base', '见02_assumptions')}；永续期 = {term_ri_str}",
        timeline=[
            {"stage": "历史参考", "value": reinv_m.get("historical", "见 01_data"), "note": "含周期/AI CapEx 波动"},
            {"stage": "前 5 年 (基准)", "value": reinv_base_parts[0] if reinv_base_parts else "—", "note": "扩产/成长期投入"},
            {"stage": "后 5 年 (基准)", "value": reinv_base_parts[1] if len(reinv_base_parts) > 1 else "—", "note": "投入强度收敛"},
            {"stage": "永续期 (第11年+)", "value": term_ri_str, "note": "由 g ÷ 永续ROIIC 确定"},
        ],
        sc_table=_amap_sc("reinv"),
        rationale=reinv_m.get("rationale", ""),
        source="02_assumptions.md §B 参数表",
    )

    add_metric(
        mid="terminal_reinvestment",
        name="永续再投资率（Terminal Reinvestment Rate）",
        category="盈利与现金流",
        aliases=["永续再投资率", "永续期再投资率"],
        definition="第 11 年进入永续稳态后，为维持永续增长率 g 所需的长期资本再投资比例。",
        formula="永续再投资率 = 永续增长率 (g) ÷ 永续期 ROIIC",
        current_value=term_ri_str,
        calculation=f"{_fpct(gt_b, 2)} ÷ {term_roiic_str or '永续ROIIC'} = {term_ri_str}（对应永续现金流转化率 1 − {term_ri_str}）",
        source="03_model.py (Route A 终值公式)",
    )

    add_metric(
        mid="roiic",
        name="增量资本回报率（ROIIC / ROIC）",
        category="盈利与现金流",
        aliases=["永续ROIIC", "前/后5年ROIIC", "增量ROIIC", "ROIIC", "ROIC"],
        definition="每新增投入 1 元净资本能带来多少新增税后营业利润（NOPAT）；决定企业增长是否真正创造超额价值（ROIIC > WACC 才创造价值）。",
        formula="ROIIC = 新增 NOPAT ÷ 新增投入资本；历史 ROIC = NOPAT ÷ 平均投入资本",
        current_value=roiic_m.get("base", "见 02_assumptions.md"),
        calculation=f"历史参考：{roiic_m.get('historical', '见01_data')}；基准前5年/后5年/永续 = {roiic_m.get('base', '见02_assumptions')}",
        timeline=[
            {"stage": "历史 ROIC", "value": roiic_m.get("historical", "见 01_data"), "note": "法定财报回溯"},
            {"stage": "前 5 年 ROIIC", "value": roiic_base_parts[0] if roiic_base_parts else "—", "note": "近期增量资本回报"},
            {"stage": "后 5 年 ROIIC", "value": roiic_base_parts[1] if len(roiic_base_parts) > 1 else "—", "note": "竞争逐步收敛"},
            {"stage": "永续期 ROIIC", "value": roiic_base_parts[2] if len(roiic_base_parts) > 2 else (roiic_base_parts[-1] if roiic_base_parts else "—"), "note": "由巴菲特护城河强度锚定"},
        ],
        sc_table=_amap_sc("roiic"),
        rationale=roiic_m.get("rationale", ""),
        source="01_data.md §3 & 02_assumptions.md §B",
    )

    tax_m = amap.get("tax_rate") or {}
    add_metric(
        mid="tax_rate",
        name="有效税率（Effective Tax Rate）",
        category="盈利与现金流",
        aliases=["有效税率", "税率"],
        definition="企业所得税费用占税前利润的实际比例，用于计算税后营业利润 NOPAT 与预测净利润。",
        formula="有效税率 = 所得税费用 ÷ 税前利润",
        current_value=tax_m.get("base", "见 02_assumptions.md"),
        calculation=f"历史参考：{tax_m.get('historical', '见01_data')}；基准假设 = {tax_m.get('base', '见02_assumptions')}",
        sc_table=_amap_sc("tax_rate"),
        rationale=tax_m.get("rationale", ""),
        source="01_data.md §3 & 02_assumptions.md §B",
    )

    # ============================================================
    # Group 2: 折现率与估值桥接
    # ============================================================
    wk_m = amap.get("wacc_ke") or {}
    add_metric(
        mid="rf",
        name="无风险利率（Rf / 10Y 美国国债）",
        category="折现率与桥接",
        aliases=["无风险利率", "10Y国债", "10年期美债", "Rf"],
        definition="与现金流同币种的 10 年期国债收益率，是 CAPM 股权资本成本的基准底座，也是永续增长率 g 的严格上限。",
        formula="Rf = FRED 10-Year Treasury Constant Maturity Rate (DGS10)",
        current_value="见 01_data.md §7（FRED DGS10）",
        calculation=wk_m.get("historical", "来自 FRED DGS10 最新有效交易日观测值"),
        source="Federal Reserve Economic Data (FRED: DGS10)",
        url="https://fred.stlouisfed.org/series/DGS10",
    )

    add_metric(
        mid="erp",
        name="股权风险溢价（Implied ERP）",
        category="折现率与桥接",
        aliases=["股权风险溢价", "隐含ERP", "ERP"],
        definition="投资者要求股票市场整体高出无风险国债的长期超额回报率，采用纽约大学 Damodaran 教授每月更新的美股隐含 ERP。",
        formula="ERP = NYU Stern Damodaran US Implied Equity Risk Premium",
        current_value="见 01_data.md §7（Damodaran ERP）",
        calculation="用于 CAPM 公式：Ke = Rf + Beta_adj × ERP",
        source="Prof. Aswath Damodaran (NYU Stern)",
        url="https://pages.stern.nyu.edu/~adamodar/",
    )

    add_metric(
        mid="beta",
        name="Beta 系数（Blume 平滑）",
        category="折现率与桥接",
        aliases=["Blume平滑Beta", "Beta_adj", "Beta"],
        definition="衡量股票相对大盘的系统性波动风险；为避免单一历史样本偏差，采用机构标准的 Blume 平滑向 1.0 回归。",
        formula="Beta_adj = 0.67 × 原始 Beta + 0.33 × 1.0（并对照同业 Beta 中位数）",
        current_value=wk_m.get("historical", "见 01_data.md §7"),
        calculation=wk_m.get("rationale", "原始 Beta 取自 Yahoo Finance，经 Blume 平滑后代入 CAPM"),
        source="01_data.md §7 · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    add_metric(
        mid="ke",
        name="股权资本成本（Cost of Equity, Ke）",
        category="折现率与桥接",
        aliases=["股权资本成本", "Ke"],
        definition="股东要求的最低年化回报率；用于计算 WACC，以及将财报日股权价值滚动至估值日。",
        formula="Ke = Rf + Beta_adj × ERP",
        current_value=_fpct(base_sc.get("ke"), 2),
        calculation=f"基准 Ke = {_fpct(base_sc.get('ke'), 2)}；{wk_m.get('rationale', '')}",
        sc_table=_sc_dict("ke", lambda v: _fpct(v, 2)),
        rationale=wk_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    add_metric(
        mid="wacc",
        name="加权平均资本成本（WACC）",
        category="折现率与桥接",
        aliases=["WACC", "折现率"],
        definition="股权成本与税后债务成本按目标资本结构的加权平均，用作 DCF 折现企业自由现金流 FCFF 的折现率。",
        formula="WACC = Ke × (1 − 目标债务权重) + 税后债务成本 × 目标债务权重（须 ≥ Rf + 1.5% 且 ≥ AAA 债收益率）",
        current_value=_fpct(base_sc.get("wacc"), 2),
        calculation=f"基准 WACC = {_fpct(base_sc.get('wacc'), 2)}（基准 Ke = {_fpct(base_sc.get('ke'), 2)}）；目标债务权重按同业 EV/EBIT 盲测，绝不使用当前市值。",
        sc_table=_sc_dict("wacc", lambda v: _fpct(v, 2)),
        rationale=wk_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    add_metric(
        mid="ev",
        name="企业价值（Enterprise Value, EV）",
        category="折现率与桥接",
        aliases=["企业价值", "隐含EV", "EV"],
        definition="公司全部核心经营业务的总价值（不含非经营性现金与债务归属划分）。",
        formula="EV = 前 10 年 FCFF 折现现值 + 第 10 年永续终值现值",
        current_value=f"{cur}{_fnum(base_sc.get('ev'), 1)}m",
        calculation=(
            f"预测期现值 {_fnum(base_sc.get('pv_fcff'), 1)}m + 终值现值 {_fnum(base_sc.get('pv_tv'), 1)}m = {cur}{_fnum(base_sc.get('ev'), 1)}m"
            if (base_sc.get("pv_fcff") is not None and base_sc.get("pv_tv") is not None)
            else f"基准 EV = {cur}{_fnum(base_sc.get('ev'), 1)}m（终值占 {_fpct(base_sc.get('tv_share'), 1)}）"
        ),
        sc_table=_sc_dict("ev", lambda v: f"{cur}{_fnum(v, 1)}m"),
        source="03_model.py → 03_valuation.md §2",
    )

    nd = bridge.get("net_debt_total")
    non_op = bridge.get("non_operating_assets")
    add_metric(
        mid="net_debt",
        name="净负债 / 净现金与估值桥接",
        category="折现率与桥接",
        aliases=["净负债", "净现金", "桥接"],
        definition="从企业价值（EV）换算到归属普通股股东的股权价值时，需要扣除的债权类索取权并加回现金与非经营资产。",
        formula="净负债 = 有息债务(含融资租赁) + 优先股 + 少数股东权益 − 现金及有价证券（负值代表净现金）；股权价值 = EV − 净负债 + 非经营资产",
        current_value=f"{cur}{_fnum(nd, 1)}m" + ("（净现金）" if (nd is not None and float(nd) < 0) else ""),
        calculation=(
            f"总有息债务 {_fnum(bridge.get('total_debt'), 1)}m − 现金及有价证券 {_fnum(bridge.get('cash_and_marketable'), 1)}m"
            f" → 净负债 = {_fnum(nd, 1)}m；另加非经营资产 {_fnum(non_op, 1)}m，合计股权桥接调节 = {bridge.get('equity_adjustment', 0):+,.1f}m。"
        ),
        source=f"01_data.md §5 估值桥接表（{start_date}）→ 03_model.py",
    )

    add_metric(
        mid="equity_value",
        name="估值日股权价值与每股内在价值",
        category="折现率与桥接",
        aliases=["估值日股权价值", "财报日股权价值", "股权价值", "每股内在价值", "每股价值"],
        definition="将财报日股权价值按股权资本成本 Ke 滚动至最新交易日并扣除期间已付分红后，除以总股本得到的每股内在价值。",
        formula="估值日股权价值 = (EV − 净负债 + 非经营资产) × (1 + Ke)^s − 期间已付分红滚动额；每股内在价值 = 估值日股权价值 ÷ 股本",
        current_value=f"{cur}{_fnum(base_sc.get('per_share'), 2)}/股",
        calculation=(
            f"基准估值日股权价值 {cur}{_fnum(base_sc.get('eq_val'), 1)}m ÷ 股本 {_fnum(shares0, 1)}m 股 = {cur}{_fnum(base_sc.get('per_share'), 2)}/股"
            f"（滚动期 s = {start_date} → {price_date} = {float(s_val or 0):.4f} 年）"
        ),
        sc_table=_sc_dict("per_share", lambda v: f"{cur}{_fnum(v, 2)}"),
        source="03_model.py → 03_valuation.md §2",
    )

    # ============================================================
    # Group 3: 增长与安全边际
    # ============================================================
    eg_m = amap.get("ebit_growth") or {}
    eg_base_parts = _split_pair(eg_m.get("base", ""))
    add_metric(
        mid="ebit_growth",
        name="前/后 5 年营业利润（EBIT）增长率",
        category="增长与估值防线",
        aliases=["前/后5年EBIT增长", "前/后5年营业利润增长", "前五年EBIT增长", "前5年增长", "前五年增长", "后5年增长", "后五年增长", "EBIT增长"],
        definition="驱动未来 10 年现金流扩张的核心引擎；多元业务必须由 B0 分部加总表自下而上反推，并通过「增长 ≈ 再投资率×ROIIC + 非再投资增长」交叉验证。",
        formula="前 5 年整体 EBIT 增速 = (第 5 年分部合并 EBIT ÷ 起点正常化 EBIT)^(1/5) − 1",
        current_value=eg_m.get("base", "见 02_assumptions.md"),
        calculation=(
            f"基准前/后 5 年 = {eg_m.get('base', '见02_assumptions')}。"
            + (f"\nB0 分部加总：{eg_m['b0_summary']}" if eg_m.get("b0_summary") else "")
        ),
        timeline=[
            {"stage": "历史参考", "value": eg_m.get("historical", "见 01_data"), "note": "历史复合增速"},
            {"stage": "前 5 年 (基准)", "value": eg_base_parts[0] if eg_base_parts else "—", "note": "B0 分部加总锚定"},
            {"stage": "后 5 年 (基准)", "value": eg_base_parts[1] if len(eg_base_parts) > 1 else "—", "note": "向成熟期收敛"},
            {"stage": "永续期 (第11年+)", "value": _fpct(gt_b, 2), "note": "长期名义永续增速"},
        ],
        sc_table=_amap_sc("ebit_growth"),
        rationale=eg_m.get("rationale", ""),
        source="02_assumptions.md §B0 分部汇总 & §B 参数表",
    )

    gt_m = amap.get("g_term") or {}
    add_metric(
        mid="g_term",
        name="永续增长率（Perpetual Growth Rate, g）",
        category="增长与估值防线",
        aliases=["永续增长率", "永续增长", "永续g"],
        definition="第 11 年及以后公司进入永续稳态的长期名义年化增长率；严格低于同币种无风险利率 Rf 和折现率 WACC。",
        formula="高名义利率环境（Rf ≥ 4.5%）下，强护城河龙头基准锚定在 Rf − 1.0% ~ 1.5%",
        current_value=_fpct(gt_b, 2),
        calculation=f"基准永续 g = {_fpct(gt_b, 2)}（严格 < WACC {_fpct(base_sc.get('wacc'), 2)}）",
        sc_table=_sc_dict("g_term", lambda v: _fpct(v, 2)),
        rationale=gt_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    add_metric(
        mid="terminal_value",
        name="永续终值（TV）与终值占比",
        category="增长与估值防线",
        aliases=["终值占比", "终值现值", "永续终值", "终值", "TV_10", "TV"],
        definition="代表第 11 年至永续全部现金流在第 10 年末的打包价值；终值占 EV 比例越高，估值对 WACC 和永续 g 越敏感。",
        formula="TV_10 = 第 11 年 FCFF ÷ (WACC − g)；终值现值 = TV_10 ÷ (1 + WACC)^10；终值占比 = 终值现值 ÷ EV",
        current_value=f"占 EV {_fpct(base_sc.get('tv_share'), 1)}",
        calculation=(
            f"基准终值现值 = {cur}{_fnum(base_sc.get('pv_tv'), 1)}m ÷ EV {cur}{_fnum(base_sc.get('ev'), 1)}m = {_fpct(base_sc.get('tv_share'), 1)}"
            if base_sc.get("pv_tv") is not None
            else f"基准终值占 EV 比例 = {_fpct(base_sc.get('tv_share'), 1)}"
        ),
        sc_table=_sc_dict("tv_share", lambda v: _fpct(v, 1)),
        source="03_model.py → 03_valuation.md §2",
    )

    mos_prices = buy_prices.get("mos_prices") or {}
    add_metric(
        mid="margin_of_safety",
        name="安全边际与三档防线价格",
        category="增长与估值防线",
        aliases=["当前安全边际", "安全边际价格", "安全边际", "防线"],
        definition="为防范基本面预测看错而预留的估值折扣垫；正值表示现价低于内在价值，负值表示现价高于内在价值。",
        formula="当前安全边际 = 1 − 当前股价 ÷ 基准每股内在价值；m% 安全边际价格 = 基准每股内在价值 × (1 − m%)",
        current_value=f"当前 {_fpct(base_sc.get('current_mos'), 1)}",
        calculation=(
            f"1 − 当前股价 {cur}{_fnum(price, 2)} ÷ 基准价值 {cur}{_fnum(base_sc.get('per_share'), 2)} = {_fpct(base_sc.get('current_mos'), 1)}；"
            f"20%/30%/40% 防线 = {cur}{_fnum(mos_prices.get('20%'), 2)} / {cur}{_fnum(mos_prices.get('30%'), 2)} / {cur}{_fnum(mos_prices.get('40%'), 2)}"
        ),
        sc_table=_sc_dict("current_mos", lambda v: _fpct(v, 1)),
        source="03_model.py → 03_valuation.md §4",
    )

    ret_prices = buy_prices.get("return_prices") or {}
    t_ret = f"{float(buy_prices.get('target_return_pct', 10.0)):g}%"
    t_mos = f"{float(buy_prices.get('margin_of_safety_pct', 30.0)):g}%"
    add_metric(
        mid="buy_cap",
        name="最终买入价上限",
        category="增长与估值防线",
        aliases=["买入价上限", "买入上限"],
        definition="结合「防看错（DCF 安全边际）」与「锁收益（股东回报目标 IRR）」两条独立防线，取更严格（更低）者作为最高可买入价格。",
        formula=f"买入价上限 = min({t_ret} 目标回报最高买价, {t_mos} 安全边际价格)",
        current_value=f"{cur}{_fnum(buy_prices.get('buy_cap'), 2)}",
        calculation=f"min({t_ret}目标回报买价 {cur}{_fnum(ret_prices.get(t_ret), 2)}, {t_mos}安全边际价 {cur}{_fnum(mos_prices.get(t_mos), 2)}) = {cur}{_fnum(buy_prices.get('buy_cap'), 2)}",
        source="03_model.py → 03_valuation.md §4",
    )

    add_metric(
        mid="reverse_dcf",
        name="反向估值（市场隐含增长率）",
        category="增长与估值防线",
        aliases=["反向估值", "隐含10年统一营业利润增长", "隐含增长率"],
        definition="倒推当前市场股价隐含了未来 10 年多高的统一营业利润增速，用来判断市场预期是否透支。",
        formula="用 brentq 数值求解 g，使 DCF(未来 10 年统一增速 g，再投资率随 ROIIC 联动) = 当前股价",
        current_value=_fpct(facts.get("reverse_g"), 2),
        calculation=f"使估值日 DCF 每股价值恰好等于当前股价 {cur}{_fnum(price, 2)} 的 10 年统一 EBIT 增速 = {_fpct(facts.get('reverse_g'), 2)}（代回误差 < $0.01）",
        source="03_model.py → 03_valuation.md §5",
    )

    # ============================================================
    # Group 4: 股东回报与辅助法
    # ============================================================
    pe_m = amap.get("exit_pe") or {}
    add_metric(
        mid="exit_pe",
        name="第 10 年合理退出 PE（Exit PE）",
        category="股东回报与辅助法",
        aliases=["第10年退出PE", "第10年合理退出PE", "退出PE", "期末PE", "第10年PE"],
        definition="在 10 年股东回报模型中，第 10 年末卖出股票时市场愿意给予的成熟期市盈率倍数；综合历史 PE 中位数、同业中位数与护城河衰减期锚定。",
        formula="第 10 年末预测股价 = 第 10 年预测 EPS × 第 10 年合理退出 PE",
        current_value=f"{float(base_sc['exit_pe']):.1f}x" if base_sc.get("exit_pe") is not None else "见 02_assumptions",
        calculation=f"基准第 10 年 EPS {cur}{_fnum(base_sc.get('eps10'), 2)} × 退出 PE {float(base_sc.get('exit_pe') or 0):.1f}x = 第 10 年末股价 {cur}{_fnum(base_sc.get('term_price'), 2)}",
        sc_table=_sc_dict("exit_pe", lambda v: f"{float(v):.1f}x"),
        rationale=pe_m.get("rationale", ""),
        source="02_assumptions.md §B → 03_model.py",
    )

    add_metric(
        mid="net_share_shrink",
        name="年均净股本缩减率 & 回购缩股",
        category="股东回报与辅助法",
        aliases=["年均净股本缩减率", "年均净缩股", "净股本缩减率", "净缩股", "回购缩股"],
        definition="扣除股权激励（SBC）新增股数后，公司通过持续回购股票使总股本每年净减少的比例；直接抬升单股 EPS。",
        formula="期末股本 = 期初股本 − (回购金额 ÷ 年中线性插值股价) + 增发股数 + SBC稀释股数；年均净缩股 = 1 − (第10年股本 ÷ 期初股本)^(1/10)",
        current_value=_fpct(base_sc.get("net_share_shrink_end"), 2),
        calculation=f"基准情景 10 年年均净缩股 = {_fpct(base_sc.get('net_share_shrink_end'), 2)}（正值代表净缩股、增厚 EPS）",
        sc_table=_sc_dict("net_share_shrink_end", lambda v: _fpct(v, 2)),
        source="03_model.py（股东回报模型）",
    )

    add_metric(
        mid="irr",
        name="10 年年化总回报率（IRR）与目标回报买价",
        category="股东回报与辅助法",
        aliases=["年化总回报IRR", "年化总回报", "10年IRR", "现价IRR", "目标回报", "IRR"],
        definition="以当前股价买入并持有 10 年，综合期间全部每股分红与第 10 年末卖出股价算出的年化复合收益率。",
        formula="当前股价 = Σ[每股分红_k ÷ (1 + IRR)^t_k] + 第 10 年末股价 ÷ (1 + IRR)^(10 − s)；目标回报买价则把 IRR 替换为 10%/12%/15% 直接折现",
        current_value=_fpct(base_sc.get("irr"), 2),
        calculation=(
            f"以现价 {cur}{_fnum(price, 2)} 买入，10 年累计分红 {cur}{_fnum(base_sc.get('cum_dps'), 2)} + 第 10 年股价 {cur}{_fnum(base_sc.get('term_price'), 2)} → IRR = {_fpct(base_sc.get('irr'), 2)}；"
            f"10%/12%/15% 最高买价 = {cur}{_fnum(ret_prices.get('10%'), 2)} / {cur}{_fnum(ret_prices.get('12%'), 2)} / {cur}{_fnum(ret_prices.get('15%'), 2)}"
            f"（当现价 IRR 高于目标回报率时，对应最高买价会高于现价）"
        ),
        sc_table=_sc_dict("irr", lambda v: _fpct(v, 2)),
        source="03_model.py（10年股东回报模型）→ 03_valuation.md §3 & §5.1",
    )

    add_metric(
        mid="equity_bond",
        name="股权债券法（Equity-Bond）",
        category="股东回报与辅助法",
        aliases=["股权债券法", "股权债券", "税前盈利收益率", "税前收益率"],
        definition="巴菲特经典的「股票即息票递增的长期债券」视角：用每股税前利润除以当前股价，与长期 AAA 优质公司债收益率横向比较。",
        formula="税前盈利收益率 = 每股税前利润 ÷ 当前股价；等效债券资本化价值 = 每股税前利润 ÷ AAA 债收益率",
        current_value="见 03_valuation.md §5.2",
        calculation="分别计算当前、第 5 年、第 10 年的税前盈利收益率及相对 AAA 债超额利差；注意该法不扣除资本开支与终值风险，仅作辅助交叉验证。",
        source="03_valuation.md §5.2 · FRED AAA 优质公司债",
        url="https://fred.stlouisfed.org/series/BAMLC0A1CAAAEY",
    )

    add_metric(
        mid="relative_val",
        name="相对估值法（历史与同业倍数）",
        category="股东回报与辅助法",
        aliases=["相对估值法", "相对估值", "EV/EBIT", "P/FCF", "远期PE"],
        definition="以公司自身历史估值中位数及可比同业中位数倍数为锚，测算市场按同类定价给予的隐含股价。",
        formula="PE/P-FCF 隐含股价 = 正常化每股指标 × 中位数倍数；EV 类倍数 = (经营指标 × EV倍数 − 净负债 + 非经营资产) ÷ 股本",
        current_value="见 03_valuation.md §5.3",
        calculation="对有效样本不足（<3 家）或基数受峰值 CapEx/一次性损益扭曲的倍数标 N/A 或降权，不强行估填。",
        source="01_data.md §7 & 03_valuation.md §5.3 · Yahoo Finance",
        url=f"https://finance.yahoo.com/quote/{ticker}" if ticker else "",
    )

    return {
        "run_id": run_dir.name,
        "company": company,
        "ticker": ticker,
        "currency": currency,
        "metrics": metrics,
    }


def render_metrics_ledger_markdown(ledger: dict[str, Any]) -> str:
    """Render the complete metrics lookup ledger as a clean downloadable Markdown document."""
    lines: list[str] = [
        f"# {ledger.get('company', '')}（{ledger.get('ticker', '')}）估值金融指标查询表",
        "",
        "本文档由系统根据本次分析的 `01_data.md`、`02_assumptions.md` 与 `03_facts.json` 自动生成，记录估值中涉及的每个金融指标的定义、计算公式、本次具体取值、演变路径与数据来源。",
        "",
    ]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for m in ledger.get("metrics", []):
        by_cat.setdefault(m["category"], []).append(m)

    for cat, items in by_cat.items():
        lines.append(f"## {cat}")
        lines.append("")
        for m in items:
            lines.append(f"### {m['name']}（`{m['current_value']}`）")
            lines.append(f"- **定义**：{m['definition']}")
            lines.append(f"- **通用公式**：`{m['formula']}`")
            lines.append(f"- **本次计算**：{m['calculation']}")
            if m.get("timeline"):
                lines.append("- **时间演变**：" + " → ".join(f"{t['stage']} `{t['value']}`" for t in m["timeline"]))
            if m.get("scenarios"):
                sc = m["scenarios"]
                lines.append(f"- **三情景对比**：悲观 `{sc.get('悲观', 'N/A')}` ｜ 基准 `{sc.get('基准', 'N/A')}` ｜ 乐观 `{sc.get('乐观', 'N/A')}`")
            if m.get("rationale"):
                lines.append(f"- **阶段 2 推导依据**：{m['rationale']}")
            src_line = f"- **来源**：{m['source']}"
            if m.get("url"):
                src_line += f"（{m['url']}）"
            lines.append(src_line)
            lines.append("")
    return "\n".join(lines).strip() + "\n"
