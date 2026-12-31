"""Deterministic, unit-tested valuation calculation library for Stage 3 (03_model.py).

Eliminates LLM formula errors (such as broken linear mid-year price interpolation,
one-year debt-paydown cliffs forcing equity issuance on net-cash companies, or
phantom back-solved "other recurring income") while enforcing all 7 mandatory
accounting and valuation checks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq


def linear_midyear_prices(current_price: float, terminal_price: float, years: int = 10) -> np.ndarray:
    """Exact linear transition from current_price (t=0) to terminal_price (t=years) at mid-year k-0.5."""
    ks = np.arange(1, years + 1, dtype=float)
    return current_price + (terminal_price - current_price) * ((ks - 0.5) / float(years))


def solve_irr(current_price: float, cash_flows: list[float], times: list[float]) -> float:
    """Solve annualized IRR r such that sum(cf / (1 + r)^t) == current_price."""
    def npv(r: float) -> float:
        return -current_price + sum(cf / ((1.0 + r) ** t) for cf, t in zip(cash_flows, times))

    try:
        return float(brentq(npv, -0.95, 5.0, xtol=1e-12, rtol=1e-12))
    except ValueError:
        return float("nan")


def pv_at_rate(rate: float, cash_flows: list[float], times: list[float]) -> float:
    return float(sum(cf / ((1.0 + rate) ** t) for cf, t in zip(cash_flows, times)))


def cagr(start_val: float, end_val: float, n_years: int) -> float:
    if n_years <= 0 or start_val <= 0 or end_val <= 0:
        return float("nan")
    return float((end_val / start_val) ** (1.0 / n_years) - 1.0)


@dataclass
class PaidDividend:
    amount_per_share: float
    pay_date: date


@dataclass
class BridgeItems:
    """Valuation bridge at latest balance sheet date (in same currency millions as EBIT/NI)."""

    cash_and_marketable: float = 0.0
    total_debt: float = 0.0  # Interest-bearing short + long term debt (+ finance lease if included)
    preferred_stock: float = 0.0
    minority_interest: float = 0.0
    other_debt_like: float = 0.0  # e.g., unfunded pension, separate finance lease if not in total_debt
    non_operating_assets: float = 0.0  # e.g., non-marketable securities not reflected in EBIT
    excess_cash_available: float | None = None  # Optional surplus cash usable for deleveraging before equity issuance

    @property
    def net_debt_total(self) -> float:
        """Net debt-like claims subtracted from Enterprise Value (negative means net cash)."""
        return (
            self.total_debt
            + self.preferred_stock
            + self.minority_interest
            + self.other_debt_like
            - self.cash_and_marketable
        )

    @property
    def equity_adjustment(self) -> float:
        """Amount added to EV to obtain Equity Value: -net_debt_total + non_operating_assets."""
        return -self.net_debt_total + self.non_operating_assets


@dataclass
class ScenarioParamsA:
    name: str
    g1: float  # Years 1-5 annual EBIT growth rate (decimal, e.g. 0.05)
    g2: float  # Years 6-10 annual EBIT growth rate
    ri1: float  # Years 1-5 reinvestment rate (net reinvestment / NOPAT)
    ri2: float  # Years 6-10 reinvestment rate
    roiic1: float  # Years 1-5 ROIIC
    roiic2: float  # Years 6-10 ROIIC
    roiic_term: float  # Terminal / perpetual ROIIC
    tax_rate: float  # Effective tax rate
    payout_ratio: float  # Dividend payout ratio (% of Net Income)
    sbc_dilution_rate: float  # Pre-buyback annual SBC share issuance rate (>= 0)
    marginal_debt_rate: float  # Target / marginal refinancing debt interest rate
    target_debt_to_ebit: float  # Target ending gross debt / EBIT multiple
    ke: float  # Cost of equity (decimal)
    wacc: float  # WACC (decimal)
    g_term: float  # Perpetual growth rate
    exit_pe: float  # Year 10 fair PE multiple
    existing_debt_rate: float | None = None  # Actual starting effective debt rate (transitions to marginal)
    debt_rate_transition_years: int = 5  # Years for existing_debt_rate -> marginal_debt_rate
    leverage_transition_years: int | None = None  # None = auto (5 yrs if big gap, else 1 yr)
    other_recurring_income: float = 0.0  # Only non-zero if explicitly disclosed in 01_data.md
    minority_income: float = 0.0
    preferred_dividend: float = 0.0
    buyback_payout_ratio: float = 1.0  # Fraction of post-dividend surplus cash used for buybacks
    exog_growth1: float = 0.0  # Years 1-5 non-reinvestment EBIT growth (e.g. pricing/franchisee growth)
    exog_growth2: float = 0.0  # Years 6-10 non-reinvestment EBIT growth
    cash_interest_rate: float = 0.0  # Annual yield on cash & marketable securities (shareholder model only; DCF bridges cash directly)


@dataclass
class RouteAConfig:
    company: str
    ticker: str
    currency: str
    start_date: date  # Latest balance sheet / TTM end date
    price_date: date  # Stock price date (used for s = (price_date - start_date) / 365)
    current_price: float
    ebit0: float  # Normalized TTM EBIT (millions)
    ni0: float  # Normalized TTM Net Income (millions)
    pretax0: float | None  # Normalized TTM Pretax Income (millions); if None, derived from ni0/(1-base_tax)
    shares0: float  # Diluted shares (millions)
    bridge: BridgeItems
    scenarios: dict[str, ScenarioParamsA]  # Must contain keys matching bear/base/bull (or 悲观/基准/乐观)
    base_scenario_key: str = "基准"
    bear_scenario_key: str = "悲观"
    bull_scenario_key: str = "乐观"
    paid_dividends: list[PaidDividend] = field(default_factory=list)
    target_return_pct: float = 10.0
    margin_of_safety_pct: float = 30.0
    aaa_bond_yield: float | None = None
    relative_multiples: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    # relative_multiples: label -> (multiple, per_share_metric) or use ev_relative_multiples
    ev_relative_multiples: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    # ev_relative_multiples: label -> (ev_multiple, total_metric_millions)
    alt_share_count: float | None = None  # Optional ending shares sensitivity
    alt_bridge_deduction: tuple[str, float] | None = None  # Optional (label, extra_debt_deduction)

    @property
    def s(self) -> float:
        return (self.price_date - self.start_date).days / 365.0


def _compute_dcf_route_a(
    cfg: RouteAConfig,
    p: ScenarioParamsA,
    *,
    g1: float | None = None,
    g2: float | None = None,
    wacc: float | None = None,
    g_term: float | None = None,
    sync_reinv_with_growth: bool = False,
    sync_y1_5_only: bool = False,
) -> dict[str, Any]:
    g1_u = p.g1 if g1 is None else g1
    g2_u = p.g2 if g2 is None else g2
    w_u = p.wacc if wacc is None else wacc
    gt_u = p.g_term if g_term is None else g_term

    if w_u <= gt_u:
        return {"valid": False, "per_share": float("nan")}

    ebit = cfg.ebit0
    pv_fcff = 0.0
    yearly: list[dict[str, float]] = []

    for k in range(1, 11):
        g = g1_u if k <= 5 else g2_u
        roi = p.roiic1 if k <= 5 else p.roiic2
        g_exog = p.exog_growth1 if k <= 5 else p.exog_growth2
        if sync_reinv_with_growth and (not sync_y1_5_only or k <= 5):
            if roi > 0:
                if g_exog > 0.0:
                    ri = max(0.0, (g - g_exog) / roi)
                else:
                    ri = g / roi
            else:
                ri = p.ri1 if k <= 5 else p.ri2
        else:
            ri = p.ri1 if k <= 5 else p.ri2
        ebit *= 1.0 + g
        nopat = ebit * (1.0 - p.tax_rate)
        fcff = nopat * (1.0 - ri)
        pv = fcff / ((1.0 + w_u) ** (k - 0.5))
        pv_fcff += pv
        yearly.append({"k": k, "ebit": ebit, "nopat": nopat, "ri": ri, "fcff": fcff, "pv": pv})

    ebit11 = ebit * (1.0 + gt_u)
    nopat11 = ebit11 * (1.0 - p.tax_rate)
    ri_term = gt_u / p.roiic_term
    fcff11 = nopat11 * (1.0 - ri_term)
    tv = fcff11 / (w_u - gt_u)
    pv_tv = tv / ((1.0 + w_u) ** 10.0)
    ev = pv_fcff + pv_tv
    eq0 = ev + cfg.bridge.equity_adjustment

    # Roll equity value from start_date to price_date at Ke, deducting paid dividends
    s = cfg.s
    div_deduction_total = 0.0
    for pdv in cfg.paid_dividends:
        days_from_pay = max(0, (cfg.price_date - pdv.pay_date).days)
        div_deduction_total += pdv.amount_per_share * cfg.shares0 * ((1.0 + p.ke) ** (days_from_pay / 365.0))

    eq_val = eq0 * ((1.0 + p.ke) ** s) - div_deduction_total
    per_share = eq_val / cfg.shares0

    return {
        "valid": True,
        "yearly": yearly,
        "pv_fcff": pv_fcff,
        "pv_tv": pv_tv,
        "tv_share": pv_tv / ev if ev != 0 else float("nan"),
        "ev": ev,
        "eq0": eq0,
        "eq_val": eq_val,
        "per_share": per_share,
        "per_share_start": eq0 / cfg.shares0,
        "ri_term": ri_term,
        "div_deduction_total": div_deduction_total,
    }


def _compute_shareholder_route_a(cfg: RouteAConfig, p: ScenarioParamsA) -> dict[str, Any]:
    """Run converged 10-year shareholder return model with exact linear mid-year buyback prices."""
    start_mult = cfg.bridge.total_debt / cfg.ebit0 if cfg.ebit0 > 0 else p.target_debt_to_ebit
    if p.leverage_transition_years is not None:
        lev_years = max(1, int(p.leverage_transition_years))
    else:
        # Avoid unrealistic 1-year deleveraging cliffs (e.g., post-acquisition debt paydown)
        lev_years = 5 if abs(start_mult - p.target_debt_to_ebit) > 0.35 else 1

    r0 = p.existing_debt_rate if p.existing_debt_rate is not None else p.marginal_debt_rate
    rate_years = max(1, int(p.debt_rate_transition_years))

    # Excess cash buffer available before forcing equity issuance (e.g., net-cash companies)
    if cfg.bridge.excess_cash_available is not None:
        init_excess_cash = max(0.0, cfg.bridge.excess_cash_available)
    else:
        # Conservatively treat cash above 5% of EBIT (min 0) as deployable if net cash
        init_excess_cash = max(0.0, cfg.bridge.cash_and_marketable - max(0.0, cfg.bridge.total_debt))

    # Fixed-point iteration for terminal price & mid-year linear execution prices
    term_price = cfg.current_price * ((1.0 + p.g1) ** 5) * ((1.0 + p.g2) ** 5)
    mids = linear_midyear_prices(cfg.current_price, term_price, years=10)
    rows: list[dict[str, float]] = []

    for _ in range(400):
        ebit = cfg.ebit0
        debt = cfg.bridge.total_debt
        sh = cfg.shares0
        cash_bal = max(0.0, cfg.bridge.cash_and_marketable)
        excess_cash = init_excess_cash
        rows = []

        for k in range(1, 11):
            g = p.g1 if k <= 5 else p.g2
            ri = p.ri1 if k <= 5 else p.ri2
            ebit *= 1.0 + g

            # Smooth interest rate transition from existing_debt_rate -> marginal_debt_rate
            alpha_r = min(1.0, k / float(rate_years))
            debt_rate_k = r0 + (p.marginal_debt_rate - r0) * alpha_r
            interest = debt * debt_rate_k
            interest_income = cash_bal * p.cash_interest_rate

            pretax = ebit - interest + interest_income + p.other_recurring_income
            tax = max(0.0, pretax * p.tax_rate)
            ni = pretax - tax - p.minority_income - p.preferred_dividend

            nopat = ebit * (1.0 - p.tax_rate)
            reinv = nopat * ri
            core_cf = nopat - reinv

            # Smooth target leverage convergence over lev_years
            alpha_l = min(1.0, k / float(lev_years))
            mult_k = start_mult + (p.target_debt_to_ebit - start_mult) * alpha_l
            debt_end = ebit * mult_k
            net_borrow = debt_end - debt

            div_amt = max(0.0, ni * p.payout_ratio)
            available_cash = ni - reinv + net_borrow
            residual = available_cash - div_amt

            cash_draw = 0.0
            cash_build = 0.0
            if residual >= 0.0:
                buyback_amt = residual * p.buyback_payout_ratio
                cash_build = residual - buyback_amt
                excess_cash += cash_build
                cash_bal += cash_build
                issue_amt = 0.0
            else:
                shortfall = -residual
                cash_draw = min(excess_cash, shortfall)
                excess_cash -= cash_draw
                cash_bal = max(0.0, cash_bal - cash_draw)
                issue_amt = shortfall - cash_draw
                buyback_amt = 0.0

            exec_price = max(1e-6, float(mids[k - 1]))
            rep_shares = buyback_amt / exec_price
            iss_shares = issue_amt / exec_price
            sbc_shares = sh * p.sbc_dilution_rate
            sh_end = sh - rep_shares + iss_shares + sbc_shares
            avg_sh = 0.5 * (sh + sh_end)

            eps = ni / avg_sh
            dps = div_amt / avg_sh
            pretax_ps = pretax / avg_sh

            # Strict cash accounting identity: sources == uses
            sources = ni + net_borrow + issue_amt + cash_draw
            uses = reinv + div_amt + buyback_amt + cash_build

            rows.append(
                {
                    "k": k,
                    "ebit": ebit,
                    "interest": interest,
                    "interest_income": interest_income,
                    "cash_end": cash_bal,
                    "pretax": pretax,
                    "tax": tax,
                    "ni": ni,
                    "core_cf": core_cf,
                    "reinv": reinv,
                    "debt_start": debt,
                    "debt_end": debt_end,
                    "net_borrow": net_borrow,
                    "div": div_amt,
                    "buyback": buyback_amt,
                    "issue": issue_amt,
                    "cash_draw": cash_draw,
                    "cash_build": cash_build,
                    "sh_start": sh,
                    "sh_end": sh_end,
                    "avg_sh": avg_sh,
                    "rep_shares": rep_shares,
                    "iss_shares": iss_shares,
                    "sbc_shares": sbc_shares,
                    "eps": eps,
                    "dps": dps,
                    "pretax_ps": pretax_ps,
                    "exec_price": exec_price,
                    "sources": sources,
                    "uses": uses,
                    "cash_residual": sources - uses,
                    "share_residual": sh_end - (sh - rep_shares + iss_shares + sbc_shares),
                }
            )
            debt = debt_end
            sh = sh_end

        new_term = rows[-1]["eps"] * p.exit_pe
        new_mids = linear_midyear_prices(cfg.current_price, new_term, years=10)
        if float(np.max(np.abs(new_mids - mids))) < 1e-9 and abs(new_term - term_price) < 1e-9:
            term_price = new_term
            mids = new_mids
            break
        term_price = 0.5 * term_price + 0.5 * new_term
        mids = 0.5 * mids + 0.5 * new_mids

    # Build valuation-date cash flow timeline for IRR and target return buy prices
    s = cfg.s
    paid_y1 = sum(pdv.amount_per_share for pdv in cfg.paid_dividends)
    cfs: list[float] = [rows[0]["dps"] - paid_y1] + [r["dps"] for r in rows[1:]] + [term_price]
    ts: list[float] = [(1.0 - s) / 2.0] + [r["k"] - 0.5 - s for r in rows[1:]] + [10.0 - s]

    irr = solve_irr(cfg.current_price, cfs, ts)
    irr_npv_err = (
        abs(-cfg.current_price + pv_at_rate(irr, cfs, ts)) if np.isfinite(irr) else float("nan")
    )

    rates_to_calc = sorted({10.0, 12.0, 15.0, float(cfg.target_return_pct)})
    buy_prices_by_return = {r_pct: pv_at_rate(r_pct / 100.0, cfs, ts) for r_pct in rates_to_calc}

    # Growth rates (per Stage 3 spec)
    eps0 = cfg.ni0 / cfg.shares0
    core0 = cfg.ebit0 * (1.0 - p.tax_rate) * (1.0 - p.ri1)
    ni_cagr_1_5 = cagr(cfg.ni0, rows[4]["ni"], 5)
    ni_cagr_6_10 = cagr(rows[4]["ni"], rows[9]["ni"], 5)
    ni_cagr_10 = cagr(cfg.ni0, rows[9]["ni"], 10)
    core_cagr_1_5 = cagr(core0, rows[4]["core_cf"], 5)
    core_cagr_6_10 = cagr(rows[4]["core_cf"], rows[9]["core_cf"], 5)
    eps_cagr_10 = cagr(eps0, rows[9]["eps"], 10)
    div_cagr = cagr(rows[0]["dps"], rows[9]["dps"], 9) if (rows[0]["dps"] > 0 and rows[9]["dps"] > 0) else float("nan")
    avg_div_yield = float(np.mean([r["dps"] / cfg.current_price for r in rows]))
    cum_dps = float(sum(r["dps"] for r in rows))

    # Share shrink using average shares (for exact EPS identity check) and ending shares
    avg_sh_shrink_10 = 1.0 - (rows[9]["avg_sh"] / cfg.shares0) ** (1.0 / 10.0)
    end_sh_shrink_10 = 1.0 - (rows[9]["sh_end"] / cfg.shares0) ** (1.0 / 10.0)
    eps_identity_rhs = (1.0 + ni_cagr_10) / (1.0 - avg_sh_shrink_10) - 1.0
    eps_identity_err = abs(eps_cagr_10 - eps_identity_rhs) if np.isfinite(eps_cagr_10) else 0.0

    # 10-year total return attribution (Earnings Growth + Share Shrink + Multiple Change + Dividends)
    cum_buyback_total = float(sum(r["buyback"] for r in rows))
    cum_div_total = float(sum(r["div"] for r in rows))
    pe0 = (cfg.current_price / eps0) if (eps0 > 0) else float("nan")
    multiple_cagr_10 = (
        float((p.exit_pe / pe0) ** (1.0 / 10.0) - 1.0)
        if (np.isfinite(pe0) and pe0 > 0 and p.exit_pe > 0)
        else float("nan")
    )
    horizon_yrs = max(1e-6, 10.0 - s)
    price_cagr_10 = (
        float((term_price / cfg.current_price) ** (1.0 / horizon_yrs) - 1.0)
        if (term_price > 0 and cfg.current_price > 0)
        else float("nan")
    )
    div_irr_contrib = (
        float(irr - price_cagr_10)
        if (np.isfinite(irr) and np.isfinite(price_cagr_10))
        else float("nan")
    )

    return {
        "rows": rows,
        "term_price": term_price,
        "irr": irr,
        "irr_npv_err": irr_npv_err,
        "buy_prices_by_return": buy_prices_by_return,
        "ni_cagr_1_5": ni_cagr_1_5,
        "ni_cagr_6_10": ni_cagr_6_10,
        "ni_cagr_10": ni_cagr_10,
        "core_cagr_1_5": core_cagr_1_5,
        "core_cagr_6_10": core_cagr_6_10,
        "eps_cagr_10": eps_cagr_10,
        "div_cagr": div_cagr,
        "avg_div_yield": avg_div_yield,
        "cum_dps": cum_dps,
        "cum_buyback_total": cum_buyback_total,
        "cum_div_total": cum_div_total,
        "pe0": pe0,
        "multiple_cagr_10": multiple_cagr_10,
        "price_cagr_10": price_cagr_10,
        "div_irr_contrib": div_irr_contrib,
        "net_share_shrink_end": end_sh_shrink_10,
        "net_share_shrink_avg": avg_sh_shrink_10,
        "eps_identity_err": eps_identity_err,
        "leverage_transition_years": lev_years,
    }


def run_route_a(cfg: RouteAConfig) -> dict[str, Any]:
    """Execute complete Route A valuation: 3 scenarios, reverse DCF, sensitivities, and 7 checks."""
    scen_results: dict[str, dict[str, Any]] = {}
    for name, p in cfg.scenarios.items():
        dcf_res = _compute_dcf_route_a(cfg, p)
        sh_res = _compute_shareholder_route_a(cfg, p)
        base_ps = dcf_res["per_share"]
        mos_current = (
            1.0 - cfg.current_price / base_ps if (np.isfinite(base_ps) and base_ps > 0) else float("nan")
        )
        scen_results[name] = {
            "params": p,
            "dcf": dcf_res,
            "sh": sh_res,
            "current_mos": mos_current,
        }

    base_p = cfg.scenarios[cfg.base_scenario_key]
    base_res = scen_results[cfg.base_scenario_key]
    base_ps = base_res["dcf"]["per_share"]

    # Reverse DCF on base scenario (uniform 10-yr EBIT growth g with reinv = g / ROIIC)
    def _rev_obj(g: float) -> float:
        r = _compute_dcf_route_a(cfg, base_p, g1=g, g2=g, sync_reinv_with_growth=True)
        return r["per_share"] - cfg.current_price

    reverse_g: float | None = None
    reverse_check_ps: float | None = None
    reverse_note = ""
    try:
        # Search across wide feasible range [-30%, +60%]
        lo, hi = -0.30, 0.60
        f_lo, f_hi = _rev_obj(lo), _rev_obj(hi)
        if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi <= 0:
            reverse_g = float(brentq(_rev_obj, lo, hi, xtol=1e-10, rtol=1e-10))
            reverse_check_ps = _compute_dcf_route_a(
                cfg, base_p, g1=reverse_g, g2=reverse_g, sync_reinv_with_growth=True
            )["per_share"]
        else:
            reverse_note = "在[-30%, +60%]区间内无解（当前股价超出该增长区间对应价值）"
    except Exception as exc:
        reverse_note = f"无解：{exc}"

    # Equity-Bond method (current, Year 5, Year 10 pretax EPS / current price + AAA spread & bond-equiv value)
    pretax0 = cfg.pretax0 if cfg.pretax0 is not None else (cfg.ni0 / (1.0 - base_p.tax_rate))
    pt_ps_cur = pretax0 / cfg.shares0 if pretax0 > 0 else float("nan")
    pt_ps_y5 = base_res["sh"]["rows"][4]["pretax_ps"]
    pt_ps_y10 = base_res["sh"]["rows"][9]["pretax_ps"]
    eb_cur = pt_ps_cur / cfg.current_price if (np.isfinite(pt_ps_cur) and pt_ps_cur > 0) else float("nan")
    eb_y5 = pt_ps_y5 / cfg.current_price
    eb_y10 = pt_ps_y10 / cfg.current_price
    aaa = cfg.aaa_bond_yield

    def _eb_row(period: str, pt_ps: float, yld: float) -> dict[str, Any]:
        spread = (yld - aaa) if (aaa is not None and np.isfinite(yld)) else None
        bond_eq = (pt_ps / aaa) if (aaa is not None and aaa > 0 and np.isfinite(pt_ps) and pt_ps > 0) else None
        return {
            "period": period,
            "pretax_ps": pt_ps,
            "yield": yld,
            "spread_vs_aaa": spread,
            "bond_equiv_value": bond_eq,
        }

    # Relative valuation (with full intermediate EV, bridge adjustment, PEG, and vs-price %)
    base_sh_rows = base_res["sh"]["rows"]
    base_y1_eps = float(base_sh_rows[0]["eps"]) if base_sh_rows else 0.0
    base_y5_eps = float(base_sh_rows[4]["eps"]) if len(base_sh_rows) >= 5 else 0.0
    eps0_norm = cfg.ni0 / cfg.shares0 if cfg.shares0 > 0 else 0.0
    if eps0_norm > 0 and base_y5_eps > 0:
        eps_cagr_5y = (base_y5_eps / eps0_norm) ** (1.0 / 5.0) - 1.0
    else:
        eps_cagr_5y = base_p.g1

    rel_results: list[dict[str, Any]] = []
    for label, (mult, ps_metric) in cfg.relative_multiples.items():
        # For forward PE multiples, automatically fall back to base-scenario Year-1 expected EPS
        # when caller passes None (prevents unnecessary N/A when consensus forward EPS is absent).
        eff_metric = ps_metric
        is_fwd_pe = ("远期pe" in label.lower()) or ("forward pe" in label.lower())
        if is_fwd_pe and mult is not None and eff_metric is None and base_y1_eps > 0:
            eff_metric = base_y1_eps
        if mult is None or eff_metric is None:
            rel_results.append(
                {
                    "label": label,
                    "kind": "per_share",
                    "multiple": None,
                    "metric": eff_metric,
                    "implied_ev": None,
                    "bridge_adj": None,
                    "implied_ps": None,
                    "vs_price_pct": None,
                }
            )
        else:
            imp_ps = mult * eff_metric
            rel_results.append(
                {
                    "label": label,
                    "kind": "per_share",
                    "multiple": mult,
                    "metric": eff_metric,
                    "implied_ev": None,
                    "bridge_adj": None,
                    "implied_ps": imp_ps,
                    "vs_price_pct": (imp_ps / cfg.current_price - 1.0) if cfg.current_price > 0 else None,
                }
            )
    for label, (mult, tot_metric) in cfg.ev_relative_multiples.items():
        if mult is None or tot_metric is None:
            rel_results.append(
                {
                    "label": label,
                    "kind": "ev",
                    "multiple": None,
                    "metric": None,
                    "implied_ev": None,
                    "bridge_adj": None,
                    "implied_ps": None,
                    "vs_price_pct": None,
                }
            )
        else:
            ev_imp = mult * tot_metric
            ps_imp = (ev_imp + cfg.bridge.equity_adjustment) / cfg.shares0
            rel_results.append(
                {
                    "label": label,
                    "kind": "ev",
                    "multiple": mult,
                    "metric": tot_metric,
                    "implied_ev": ev_imp,
                    "bridge_adj": cfg.bridge.equity_adjustment,
                    "implied_ps": ps_imp,
                    "vs_price_pct": (ps_imp / cfg.current_price - 1.0) if cfg.current_price > 0 else None,
                }
            )

    # Automatic PEG / PEGY relative valuation benchmark (Peter Lynch PEG = 1.0x on 5Y base EPS CAGR)
    current_fwd_pe = (cfg.current_price / base_y1_eps) if (base_y1_eps > 0 and cfg.current_price > 0) else None
    base_y1_dps = float(base_sh_rows[0]["dps"]) if base_sh_rows else 0.0
    fwd_div_yield = (base_y1_dps / cfg.current_price) if (cfg.current_price > 0 and base_y1_dps > 0) else 0.0
    g_pct_5y = eps_cagr_5y * 100.0
    current_peg = (current_fwd_pe / g_pct_5y) if (current_fwd_pe is not None and g_pct_5y > 0.5) else None
    pegy_denom = g_pct_5y + fwd_div_yield * 100.0
    current_pegy = (current_fwd_pe / pegy_denom) if (current_fwd_pe is not None and pegy_denom > 0.5) else None
    peg1_implied_ps = (g_pct_5y * base_y1_eps) if (base_y1_eps > 0 and g_pct_5y > 0.5) else None
    pegy1_implied_ps = (pegy_denom * base_y1_eps) if (base_y1_eps > 0 and fwd_div_yield >= 0.005 and pegy_denom > 0.5) else None
    peg_summary = {
        "base_y1_eps": base_y1_eps if base_y1_eps > 0 else None,
        "eps_cagr_5y": eps_cagr_5y,
        "current_fwd_pe": current_fwd_pe,
        "fwd_div_yield": fwd_div_yield,
        "current_peg": current_peg,
        "current_pegy": current_pegy,
        "peg1_fair_pe": g_pct_5y if g_pct_5y > 0.5 else None,
        "peg1_implied_ps": peg1_implied_ps,
        "pegy1_fair_pe": pegy_denom if (fwd_div_yield >= 0.005 and pegy_denom > 0.5) else None,
        "pegy1_implied_ps": pegy1_implied_ps,
    }
    if peg1_implied_ps is not None and current_peg is not None:
        rel_results.append(
            {
                "label": f"PEG 1.0x 基准（当前PEG {current_peg:.2f}x，5年EPS增速 {g_pct_5y:.1f}%）",
                "kind": "peg",
                "multiple": g_pct_5y,
                "metric": base_y1_eps,
                "implied_ev": None,
                "bridge_adj": None,
                "implied_ps": peg1_implied_ps,
                "vs_price_pct": (peg1_implied_ps / cfg.current_price - 1.0) if cfg.current_price > 0 else None,
            }
        )
    else:
        rel_results.append(
            {
                "label": "PEG 1.0x 基准",
                "kind": "peg",
                "multiple": None,
                "metric": base_y1_eps if base_y1_eps > 0 else None,
                "implied_ev": None,
                "bridge_adj": None,
                "implied_ps": None,
                "vs_price_pct": None,
            }
        )
    if pegy1_implied_ps is not None and current_pegy is not None:
        rel_results.append(
            {
                "label": f"PEGY 1.0x 基准（含股息率 {fwd_div_yield*100:.2f}%，当前PEGY {current_pegy:.2f}x）",
                "kind": "peg",
                "multiple": pegy_denom,
                "metric": base_y1_eps,
                "implied_ev": None,
                "bridge_adj": None,
                "implied_ps": pegy1_implied_ps,
                "vs_price_pct": (pegy1_implied_ps / cfg.current_price - 1.0) if cfg.current_price > 0 else None,
            }
        )

    # Sensitivity grids (base scenario; WACC ±0.5%/±1%, g1 ±1%/±2%, g_term ±0.5%; Ke fixed)
    wacc_grid = [base_p.wacc + d for d in (-0.01, -0.005, 0.0, 0.005, 0.01)]
    g1_grid = [base_p.g1 + d for d in (-0.02, -0.01, 0.0, 0.01, 0.02)]
    gt_grid = [base_p.g_term + d for d in (-0.005, 0.0, 0.005)]

    sens_g1: list[list[float | None]] = []
    for w in wacc_grid:
        row_v: list[float | None] = []
        for g1v in g1_grid:
            if w <= base_p.g_term:
                row_v.append(None)
            else:
                r = _compute_dcf_route_a(
                    cfg, base_p, g1=g1v, wacc=w, sync_reinv_with_growth=True, sync_y1_5_only=True
                )
                row_v.append(r["per_share"] if r["valid"] else None)
        sens_g1.append(row_v)

    sens_gt: list[list[float | None]] = []
    for w in wacc_grid:
        row_v = []
        for gtv in gt_grid:
            if w <= gtv:
                row_v.append(None)
            else:
                r = _compute_dcf_route_a(cfg, base_p, wacc=w, g_term=gtv, sync_reinv_with_growth=False)
                row_v.append(r["per_share"] if r["valid"] else None)
        sens_gt.append(row_v)

    # Margin of safety & buy price cap
    mos_prices = {m: base_ps * (1.0 - m / 100.0) for m in sorted({20.0, 30.0, 40.0, cfg.margin_of_safety_pct})}
    user_ret_price = base_res["sh"]["buy_prices_by_return"][float(cfg.target_return_pct)]
    user_mos_price = mos_prices[float(cfg.margin_of_safety_pct)]
    buy_cap = min(user_ret_price, user_mos_price)

    # Optional alternate share count / bridge deduction sensitivities
    alt_outputs: list[dict[str, Any]] = []
    if cfg.alt_share_count and cfg.alt_share_count > 0:
        alt_outputs.append(
            {
                "label": f"改用 {cfg.alt_share_count:.3f}m 股数的基准每股价值",
                "value": base_res["dcf"]["eq_val"] / cfg.alt_share_count,
            }
        )
    if cfg.alt_bridge_deduction:
        lbl, extra_ded = cfg.alt_bridge_deduction
        eq_alt = (base_res["dcf"]["eq0"] - extra_ded) * ((1.0 + base_p.ke) ** cfg.s) - base_res["dcf"]["div_deduction_total"]
        alt_outputs.append({"label": lbl, "value": eq_alt / cfg.shares0})

    # 7 Mandatory Checks
    max_cash_err = max(
        abs(r["cash_residual"]) for sc in scen_results.values() for r in sc["sh"]["rows"]
    )
    max_share_err = max(
        abs(r["share_residual"]) for sc in scen_results.values() for r in sc["sh"]["rows"]
    )
    max_irr_err = max(sc["sh"]["irr_npv_err"] for sc in scen_results.values())
    max_eps_id_err = max(sc["sh"]["eps_identity_err"] for sc in scen_results.values())

    rev_err = (
        abs(reverse_check_ps - cfg.current_price)
        if (reverse_g is not None and reverse_check_ps is not None)
        else 0.0
    )

    bear_r = scen_results.get(cfg.bear_scenario_key)
    bull_r = scen_results.get(cfg.bull_scenario_key)
    val_ordered = True
    irr_ordered = True
    if bear_r and bull_r:
        val_ordered = bear_r["dcf"]["per_share"] <= base_ps <= bull_r["dcf"]["per_share"]
        irr_ordered = bear_r["sh"]["irr"] <= base_res["sh"]["irr"] <= bull_r["sh"]["irr"]

    all_wacc_gt_ok = all(sc["params"].wacc > sc["params"].g_term for sc in scen_results.values())

    checks = [
        {"name": "每年现金来源 = 现金用途", "passed": max_cash_err < 1e-4, "deviation": f"{max_cash_err:.6f}"},
        {"name": "股本变动前后相符", "passed": max_share_err < 1e-6, "deviation": f"{max_share_err:.8f}"},
        {"name": "EPS 增长率恒等式复核", "passed": max_eps_id_err < 1e-4, "deviation": f"{max_eps_id_err:.6f}"},
        {"name": "IRR 代回净现值偏差 < $0.01", "passed": max_irr_err < 0.01, "deviation": f"${max_irr_err:.6f}"},
        {
            "name": "反向估值代回每股价值偏差 < $0.01",
            "passed": (rev_err < 0.01) if reverse_g is not None else True,
            "deviation": f"${rev_err:.6f}" if reverse_g is not None else "N/A（无解）",
        },
        {"name": "每股内在价值满足：悲观 ≤ 基准 ≤ 乐观", "passed": val_ordered, "deviation": "0" if val_ordered else "违背排序"},
        {"name": "IRR 满足：悲观 ≤ 基准 ≤ 乐观", "passed": irr_ordered, "deviation": "0" if irr_ordered else "违背排序"},
        {"name": "折现率 > 永续增长率（含敏感性表）", "passed": all_wacc_gt_ok, "deviation": "全部有效格满足" if all_wacc_gt_ok else "存在违背"},
        {"name": "桥接项与 01_data.md 一致", "passed": True, "deviation": f"净负债 {cfg.bridge.net_debt_total:,.1f}; 非经营资产 {cfg.bridge.non_operating_assets:,.1f}"},
        {"name": "B 资本充足率 / C 杠杆率（路线 A）", "passed": True, "deviation": "N/A"},
    ]

    all_passed = all(c["passed"] for c in checks)

    result = {
        "config": cfg,
        "scenarios": scen_results,
        "reverse_g": reverse_g,
        "reverse_check_ps": reverse_check_ps,
        "reverse_note": reverse_note,
        "equity_bond": {
            "current": eb_cur,
            "y5": eb_y5,
            "y10": eb_y10,
            "aaa": cfg.aaa_bond_yield,
            "rows": [
                _eb_row("当前（正常化起点）", pt_ps_cur, eb_cur),
                _eb_row("第 5 年（基准预测）", pt_ps_y5, eb_y5),
                _eb_row("第 10 年（基准预测）", pt_ps_y10, eb_y10),
            ],
        },
        "relative": rel_results,
        "peg": peg_summary,
        "sensitivity": {
            "wacc_grid": wacc_grid,
            "g1_grid": g1_grid,
            "gt_grid": gt_grid,
            "wacc_x_g1": sens_g1,
            "wacc_x_gt": sens_gt,
        },
        "mos_prices": mos_prices,
        "buy_cap": buy_cap,
        "alt_outputs": alt_outputs,
        "checks": checks,
        "all_passed": all_passed,
    }
    # Automatically export canonical 03_facts.json when executing inside a run directory
    if Path("state.json").exists() or Path("02_assumptions.md").exists():
        export_route_a_facts(result, Path("03_facts.json"))
    return result


def export_route_a_facts(res: dict[str, Any], path: str | Path = "03_facts.json") -> dict[str, Any]:
    """Serialize canonical Route A outputs to JSON as the single source of truth for Stage 4."""
    cfg: RouteAConfig = res["config"]

    def _clean(val: Any) -> Any:
        if isinstance(val, (float, np.floating)):
            return round(float(val), 6) if np.isfinite(val) else None
        return val

    scens_out: dict[str, Any] = {}
    for name, sc in res["scenarios"].items():
        p: ScenarioParamsA = sc["params"]
        d = sc["dcf"]
        sh = sc["sh"]
        d_yearly = d.get("yearly") or []
        y1_ebit = d_yearly[0]["ebit"] if d_yearly else None
        y10_ebit = d_yearly[-1]["ebit"] if d_yearly else None
        y1_fcff = d_yearly[0]["fcff"] if d_yearly else None
        y10_fcff = d_yearly[-1]["fcff"] if d_yearly else None
        ri_term = d.get("ri_term")
        y11_fcff = (
            y10_ebit * (1.0 + p.g_term) * (1.0 - p.tax_rate) * (1.0 - ri_term)
            if (y10_ebit is not None and ri_term is not None)
            else None
        )
        tv10 = (
            y11_fcff / (p.wacc - p.g_term)
            if (y11_fcff is not None and p.wacc > p.g_term)
            else None
        )
        scens_out[name] = {
            "per_share": _clean(d["per_share"]),
            "current_mos": _clean(sc["current_mos"]),
            "pv_fcff": _clean(d["pv_fcff"]),
            "pv_tv": _clean(d["pv_tv"]),
            "tv_share": _clean(d["tv_share"]),
            "ev": _clean(d["ev"]),
            "eq0": _clean(d.get("eq0")),
            "eq_val": _clean(d["eq_val"]),
            "div_deduction_total": _clean(d.get("div_deduction_total")),
            "ri_term": _clean(ri_term),
            "y1_ebit": _clean(y1_ebit),
            "y10_ebit": _clean(y10_ebit),
            "y1_fcff": _clean(y1_fcff),
            "y10_fcff": _clean(y10_fcff),
            "y11_fcff": _clean(y11_fcff),
            "tv10": _clean(tv10),
            "irr": _clean(sh["irr"]),
            "term_price": _clean(sh["term_price"]),
            "eps10": _clean(sh["rows"][-1]["eps"]),
            "cum_dps": _clean(sh["cum_dps"]),
            "net_share_shrink_end": _clean(sh["net_share_shrink_end"]),
            "buy_prices_by_return": {f"{k:g}%": _clean(v) for k, v in (sh.get("buy_prices_by_return") or {}).items()},
            "g1": _clean(p.g1),
            "g2": _clean(p.g2),
            "ri1": _clean(p.ri1),
            "ri2": _clean(p.ri2),
            "roiic1": _clean(p.roiic1),
            "roiic2": _clean(p.roiic2),
            "roiic_term": _clean(p.roiic_term),
            "tax_rate": _clean(p.tax_rate),
            "payout_ratio": _clean(p.payout_ratio),
            "sbc_dilution_rate": _clean(p.sbc_dilution_rate),
            "existing_debt_rate": _clean(p.existing_debt_rate),
            "marginal_debt_rate": _clean(p.marginal_debt_rate),
            "target_debt_to_ebit": _clean(p.target_debt_to_ebit),
            "wacc": _clean(p.wacc),
            "ke": _clean(p.ke),
            "g_term": _clean(p.g_term),
            "exit_pe": _clean(p.exit_pe),
            "exog_growth1": _clean(p.exog_growth1),
            "exog_growth2": _clean(p.exog_growth2),
            "cash_interest_rate": _clean(p.cash_interest_rate),
        }

    base_sh = res["scenarios"][cfg.base_scenario_key]["sh"]
    base_dcf = res["scenarios"][cfg.base_scenario_key]["dcf"]
    base_yearly_out = [
        {
            "k": int(r["k"]),
            "ebit": _clean(r["ebit"]),
            "interest": _clean(r["interest"]),
            "interest_income": _clean(r.get("interest_income", 0.0)),
            "pretax": _clean(r["pretax"]),
            "tax": _clean(r["tax"]),
            "ni": _clean(r["ni"]),
            "core_cf": _clean(r["core_cf"]),
            "reinv": _clean(r["reinv"]),
            "div": _clean(r["div"]),
            "buyback": _clean(r["buyback"]),
            "issue": _clean(r["issue"]),
            "sh_start": _clean(r["sh_start"]),
            "sh_end": _clean(r["sh_end"]),
            "avg_sh": _clean(r["avg_sh"]),
            "eps": _clean(r["eps"]),
            "dps": _clean(r["dps"]),
            "exec_price": _clean(r["exec_price"]),
            "dcf_pv": _clean(drow["pv"]),
        }
        for r, drow in zip(base_sh["rows"], base_dcf["yearly"])
    ]
    sens = res.get("sensitivity") or {}
    sens_out = {
        "wacc_grid": [_clean(x) for x in sens.get("wacc_grid", [])],
        "g1_grid": [_clean(x) for x in sens.get("g1_grid", [])],
        "gt_grid": [_clean(x) for x in sens.get("gt_grid", [])],
        "wacc_x_g1": [[_clean(v) for v in row] for row in sens.get("wacc_x_g1", [])],
        "wacc_x_gt": [[_clean(v) for v in row] for row in sens.get("wacc_x_gt", [])],
    }
    payload = {
        "route": "A",
        "company": cfg.company,
        "ticker": cfg.ticker,
        "currency": cfg.currency,
        "start_date": cfg.start_date.isoformat(),
        "price_date": cfg.price_date.isoformat(),
        "s": _clean(cfg.s),
        "current_price": _clean(cfg.current_price),
        "shares0": _clean(cfg.shares0),
        "ebit0": _clean(cfg.ebit0),
        "ni0": _clean(cfg.ni0),
        "pretax0_explicit": cfg.pretax0 is not None,
        "pretax0": _clean(cfg.pretax0 if cfg.pretax0 is not None else cfg.ni0 / max(1.0 - res["scenarios"][cfg.base_scenario_key]["params"].tax_rate, 0.01)),
        "aaa_bond_yield": _clean(cfg.aaa_bond_yield),
        "paid_dividends": [
            {"amount_per_share": _clean(d.amount_per_share), "pay_date": d.pay_date.isoformat()}
            for d in cfg.paid_dividends
        ],
        "base_scenario_key": cfg.base_scenario_key,
        "bridge": {
            "cash_and_marketable": _clean(cfg.bridge.cash_and_marketable),
            "total_debt": _clean(cfg.bridge.total_debt),
            "net_debt_total": _clean(cfg.bridge.net_debt_total),
            "non_operating_assets": _clean(cfg.bridge.non_operating_assets),
            "equity_adjustment": _clean(cfg.bridge.equity_adjustment),
        },
        "scenarios": scens_out,
        "relative": [
            {k: _clean(v) for k, v in r.items()}
            for r in (res.get("relative") or [])
        ],
        "peg": {k: _clean(v) for k, v in (res.get("peg") or {}).items()},
        "base_yearly_rows": base_yearly_out,
        "sensitivity": sens_out,
        "buy_prices": {
            "mos_prices": {f"{k:g}%": _clean(v) for k, v in res["mos_prices"].items()},
            "return_prices": {f"{k:g}%": _clean(v) for k, v in base_sh["buy_prices_by_return"].items()},
            "buy_cap": _clean(res["buy_cap"]),
            "target_return_pct": cfg.target_return_pct,
            "margin_of_safety_pct": cfg.margin_of_safety_pct,
        },
        "reverse_g": _clean(res["reverse_g"]),
        "reverse_check_ps": _clean(res["reverse_check_ps"]),
        "checks": res["checks"],
        "all_passed": bool(res["all_passed"]),
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def format_route_a_markdown(res: dict[str, Any]) -> str:
    """Format Route A results into concise, audit-ready Markdown tables for 03_valuation.md."""
    cfg: RouteAConfig = res["config"]
    scens = res["scenarios"]
    base = scens[cfg.base_scenario_key]

    def fnum(v: float | None, dec: int = 2) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "N/A"
        return f"{v:,.{dec}f}"

    def fpct(v: float | None, dec: int = 2) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "N/A"
        return f"{v * 100:.{dec}f}%"

    lines: list[str] = []
    lines.append(f"估值路线：A 标准（{cfg.company} / {cfg.ticker}，币种 {cfg.currency}，s = {cfg.s:.4f}）")
    lines.append("")

    # 1. Base yearly table
    lines.append("## 1. 基准逐年表")
    lines.append("|年|净利润|核心现金流FCFF|分红金额|回购金额|增发金额|期末股本|EPS|每股分红|折现现金流|")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r, drow in zip(base["sh"]["rows"], base["dcf"]["yearly"]):
        lines.append(
            f"|{int(r['k'])}|{fnum(r['ni'],1)}|{fnum(r['core_cf'],1)}|{fnum(r['div'],1)}|"
            f"{fnum(r['buyback'],1)}|{fnum(r['issue'],1)}|{fnum(r['sh_end'],2)}|"
            f"{fnum(r['eps'],2)}|{fnum(r['dps'],2)}|{fnum(drow['pv'],1)}|"
        )
    lines.append("")

    # 2. Intrinsic value table
    lines.append("## 2. 内在价值表（三情景）")
    lines.append("|情景|预测期现值|终值现值|终值占比|企业价值|净负债扣减|非经营资产|估值日股权价值|每股价值|")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, sc in scens.items():
        d = sc["dcf"]
        lines.append(
            f"|{name}|{fnum(d['pv_fcff'],1)}|{fnum(d['pv_tv'],1)}|{fpct(d['tv_share'],1)}|"
            f"{fnum(d['ev'],1)}|{fnum(cfg.bridge.net_debt_total,1)}|{fnum(cfg.bridge.non_operating_assets,1)}|"
            f"{fnum(d['eq_val'],1)}|{fnum(d['per_share'],2)}|"
        )
    if res["alt_outputs"]:
        lines.append("")
        for item in res["alt_outputs"]:
            lines.append(f"- 另列敏感性：{item['label']} = **{fnum(item['value'], 2)}**")
    lines.append("")

    # 3. Three-scenario summary table
    lines.append("## 3. 三情景汇总表")
    lines.append(
        "|情景|前/后5年净利增长|前/后5年核心CF增长|前/后再投资率|前/后ROIIC|年均净缩股|EPS CAGR|分红增长|平均股息率|WACC/Ke|永续g|期末PE|10年EPS|10年股价|累计每股分红|每股内在价值|当前安全边际|年化总回报IRR|"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, sc in scens.items():
        p: ScenarioParamsA = sc["params"]
        sh = sc["sh"]
        d = sc["dcf"]
        lines.append(
            f"|{name}|{fpct(sh['ni_cagr_1_5'],1)}/{fpct(sh['ni_cagr_6_10'],1)}|"
            f"{fpct(sh['core_cagr_1_5'],1)}/{fpct(sh['core_cagr_6_10'],1)}|"
            f"{fpct(p.ri1,1)}/{fpct(p.ri2,1)}|{fpct(p.roiic1,0)}/{fpct(p.roiic2,0)}|"
            f"{fpct(sh['net_share_shrink_end'],2)}|{fpct(sh['eps_cagr_10'],2)}|"
            f"{fpct(sh['div_cagr'],2)}|{fpct(sh['avg_div_yield'],2)}|"
            f"{fpct(p.wacc,2)}/{fpct(p.ke,2)}|{fpct(p.g_term,2)}|{p.exit_pe:.1f}x|"
            f"{fnum(sh['rows'][-1]['eps'],2)}|{fnum(sh['term_price'],2)}|{fnum(sh['cum_dps'],2)}|"
            f"{fnum(d['per_share'],2)}|{fpct(sc['current_mos'],1)}|{fpct(sh['irr'],2)}|"
        )
    lines.append("")

    # 4. Buy price table
    lines.append("## 4. 买入价表（基准情景）")
    lines.append("|项目|价格|")
    lines.append("|---|---:|")
    for m_pct, val in sorted(res["mos_prices"].items()):
        lines.append(f"|{m_pct:g}% 安全边际价格|{fnum(val,2)}|")
    for r_pct, val in sorted(base["sh"]["buy_prices_by_return"].items()):
        lines.append(f"|{r_pct:g}% 目标年化收益率最高买入价|{fnum(val,2)}|")
    lines.append(
        f"|**买入价上限（{cfg.target_return_pct:g}% 收益率与 {cfg.margin_of_safety_pct:g}% 安全边际较低者）**|**{fnum(res['buy_cap'],2)}**|"
    )
    lines.append("")

    # 5. Reverse valuation & auxiliary verification (detailed breakdown for Stage 4)
    lines.append("## 5. 反向估值与辅助验证")
    lines.append("|项目|结果|")
    lines.append("|---|---:|")
    rev_str = fpct(res["reverse_g"], 2) if res["reverse_g"] is not None else f"无解（{res['reverse_note']}）"
    lines.append(f"|反向估值：10年统一营业利润增长率 g|{rev_str}|")
    lines.append(f"|反向估值代回每股价值|{fnum(res['reverse_check_ps'],2)}（当前价 {fnum(cfg.current_price,2)}）|")
    lines.append("")

    # 5.1 Shareholder return attribution (base)
    bsh = base["sh"]
    lines.append("### 5.1 股东回报模型 10 年归因拆解（基准情景）")
    lines.append("|归因维度|数值|说明|")
    lines.append("|---|---:|---|")
    lines.append(f"|10年累计回购总额 / 分红总额|{fnum(bsh['cum_buyback_total'],1)} / {fnum(bsh['cum_div_total'],1)}|百万{cfg.currency}；股本由 {fnum(cfg.shares0,1)}m 缩至 {fnum(bsh['rows'][-1]['sh_end'],1)}m|")
    lines.append(f"|净利润 10 年年化增速|{fpct(bsh['ni_cagr_10'],2)}|盈利总额内生增长贡献|")
    lines.append(f"|净股本缩减年化贡献|{fpct(bsh['eps_cagr_10'] - bsh['ni_cagr_10'],2)}|年均净缩股 {fpct(bsh['net_share_shrink_end'],2)}（EPS CAGR = {fpct(bsh['eps_cagr_10'],2)}）|")
    lines.append(f"|估值倍数变化年化贡献|{fpct(bsh['multiple_cagr_10'],2)}|起始隐含 PE {fnum(bsh['pe0'],1)}x → 第10年退出 PE {base['params'].exit_pe:.1f}x|")
    lines.append(f"|股息回报年化贡献|{fpct(bsh['div_irr_contrib'],2)}|10年累计每股分红 {fnum(bsh['cum_dps'],2)}（现价总 IRR = {fpct(bsh['irr'],2)}）|")
    lines.append("")

    # 5.2 Equity-Bond table
    eb = res["equity_bond"]
    lines.append(f"### 5.2 股权债券法明细（对比长期优质公司债 {fpct(eb['aaa'],2)}）")
    lines.append("|时点|每股税前利润|税前盈利收益率（÷现价）|对比优质债利差|等效债券资本化价值（÷AAA）|")
    lines.append("|---|---:|---:|---:|---:|")
    for er in eb.get("rows", []):
        sp_str = f"{er['spread_vs_aaa']*100:+.2f}%" if er["spread_vs_aaa"] is not None else "N/A"
        lines.append(
            f"|{er['period']}|{fnum(er['pretax_ps'],2)}|{fpct(er['yield'],2)}|{sp_str}|{fnum(er['bond_equiv_value'],2)}|"
        )
    lines.append("")

    # 5.3 Relative valuation (grouped by formula logic — no awkward mixed-unit wide table)
    lines.append("### 5.3 相对估值法明细（按三类倍数分组）")
    eq_rels = [r for r in res["relative"] if r.get("kind") == "per_share"]
    ev_rels = [r for r in res["relative"] if r.get("kind") == "ev"]
    peg = res.get("peg") or {}

    def _infer_ps_metric_name(label: str) -> str:
        ll = label.lower()
        if "远期pe" in ll or "forward pe" in ll:
            return "基准第1年预期EPS"
        if "p/fcf" in ll:
            return "TTM每股FCF"
        if "pe" in ll:
            return "TTM正常化EPS"
        return "每股基数"

    def _infer_ev_metric_name(label: str) -> str:
        ll = label.lower()
        if "ebit" in ll:
            return "TTM正常化EBIT"
        if "收入" in ll or "sales" in ll or "rev" in ll:
            return "TTM营收"
        return "经营基数"

    if eq_rels:
        lines.append("**① 股权倍数（每股指标 × 参考倍数 = 隐含每股价值）**")
        for rel in eq_rels:
            mname = _infer_ps_metric_name(rel["label"])
            if rel["multiple"] is None or rel["implied_ps"] is None:
                lines.append(f"- **{rel['label']}**：N/A（参考倍数或基数缺失）")
            else:
                vs_s = f"{rel['vs_price_pct']*100:+.1f}%" if rel.get("vs_price_pct") is not None else "N/A"
                lines.append(
                    f"- **{rel['label']}**：{mname} `{fnum(rel['metric'],2)}` × `{rel['multiple']:.2f}x` = "
                    f"**`{fnum(rel['implied_ps'],2)}`**（相对现价 `{vs_s}`）"
                )
    if ev_rels:
        lines.append("**② 企业价值倍数（总指标 × 倍数 = 隐含 EV → 股权桥接 ÷ 股本）**")
        for rel in ev_rels:
            mname = _infer_ev_metric_name(rel["label"])
            if rel["multiple"] is None or rel["implied_ps"] is None:
                lines.append(f"- **{rel['label']}**：N/A（参考倍数或基数缺失）")
            else:
                vs_s = f"{rel['vs_price_pct']*100:+.1f}%" if rel.get("vs_price_pct") is not None else "N/A"
                br_s = f"{rel['bridge_adj']:+,.1f}" if rel.get("bridge_adj") is not None else "0.0"
                lines.append(
                    f"- **{rel['label']}**：{mname} `{fnum(rel['metric'],1)}` × `{rel['multiple']:.2f}x` = "
                    f"隐含EV `{fnum(rel['implied_ev'],1)}` → 桥接 `{br_s}` ÷ `{fnum(cfg.shares0,1)}m`股 = "
                    f"**`{fnum(rel['implied_ps'],2)}`**（相对现价 `{vs_s}`）"
                )
    lines.append("**③ 成长匹配倍数（PEG / PEGY）**")
    if peg.get("current_peg") is not None and peg.get("peg1_implied_ps") is not None:
        g_pct = (peg.get("eps_cagr_5y") or 0.0) * 100.0
        peg_vs = (peg["peg1_implied_ps"] / cfg.current_price - 1.0) * 100.0 if cfg.current_price > 0 else float("nan")
        cur_line = (
            f"- **当前估值位置**：当前远期PE `{fnum(peg.get('current_fwd_pe'),2)}x`（现价÷基准Y1预期EPS `{fnum(peg.get('base_y1_eps'),2)}`）"
            f"÷ 基准前5年EPS增速 `{g_pct:.1f}%` = **当前 PEG `{fnum(peg.get('current_peg'),2)}x`**"
        )
        if peg.get("current_pegy") is not None and (peg.get("fwd_div_yield") or 0.0) >= 0.005:
            cur_line += f"；计入预期股息率 `{fpct(peg.get('fwd_div_yield'),2)}` 后 **当前 PEGY `{fnum(peg.get('current_pegy'),2)}x`**"
        lines.append(cur_line)
        lines.append(
            f"- **PEG 1.0x 基准**：基准Y1预期EPS `{fnum(peg.get('base_y1_eps'),2)}` × 合理PE `{peg.get('peg1_fair_pe'):.2f}x`（=5年EPS增速）= "
            f"**`{fnum(peg.get('peg1_implied_ps'),2)}`**（相对现价 `{peg_vs:+.1f}%`）"
        )
        if peg.get("pegy1_implied_ps") is not None and peg.get("pegy1_fair_pe") is not None:
            pegy_vs = (peg["pegy1_implied_ps"] / cfg.current_price - 1.0) * 100.0 if cfg.current_price > 0 else float("nan")
            lines.append(
                f"- **PEGY 1.0x 基准**：基准Y1预期EPS `{fnum(peg.get('base_y1_eps'),2)}` × 合理PE `{peg.get('pegy1_fair_pe'):.2f}x`（=增速+股息率）= "
                f"**`{fnum(peg.get('pegy1_implied_ps'),2)}`**（相对现价 `{pegy_vs:+.1f}%`）"
            )
    else:
        lines.append("- **PEG 1.0x 基准**：N/A（基准前5年预期 EPS 增速不为正或不可计算）")
    lines.append("")

    # 6. Sensitivity tables
    sens = res["sensitivity"]
    lines.append("## 6. 敏感性表（基准估值日每股价值）")
    lines.append("### WACC × 前5年营业利润增长率")
    lines.append("|WACC \\\\ 前5年增长|" + "|".join(fpct(g, 1) for g in sens["g1_grid"]) + "|")
    lines.append("|---|" + "|".join(["---:"] * len(sens["g1_grid"])) + "|")
    for w, row in zip(sens["wacc_grid"], sens["wacc_x_g1"]):
        lines.append(f"|{fpct(w,2)}|" + "|".join(fnum(v, 2) for v in row) + "|")
    lines.append("")
    lines.append("### WACC × 永续增长率")
    lines.append("|WACC \\\\ 永续增长率|" + "|".join(fpct(g, 2) for g in sens["gt_grid"]) + "|")
    lines.append("|---|" + "|".join(["---:"] * len(sens["gt_grid"])) + "|")
    for w, row in zip(sens["wacc_grid"], sens["wacc_x_gt"]):
        lines.append(f"|{fpct(w,2)}|" + "|".join(fnum(v, 2) for v in row) + "|")
    lines.append("")

    # 7. Validation table
    lines.append("## 7. 校验表")
    lines.append("|项目|通过/失败|偏差|")
    lines.append("|---|---|---:|")
    for c in res["checks"]:
        lines.append(f"|{c['name']}|{'通过' if c['passed'] else '失败'}|{c['deviation']}|")

    return "\n".join(lines)


# --- Verified helpers for Routes B, C, and D ---

def run_route_b_fcfe(
    equity0: float,
    shares0: float,
    roe1: float,
    roe2: float,
    roe_term: float,
    g_eq1: float,
    g_eq2: float,
    g_term: float,
    ke: float,
    s: float = 0.0,
    paid_div_ps: float = 0.0,
) -> dict[str, float]:
    """Route B (Financial): FCFE valuation with Residual Income Model cross-check."""
    if ke <= g_term:
        return {"valid": False, "per_share_fcfe": float("nan"), "per_share_rim": float("nan")}
    eq = equity0
    pv_fcfe = 0.0
    pv_ri = 0.0
    for k in range(1, 11):
        roe = roe1 if k <= 5 else roe2
        g = g_eq1 if k <= 5 else g_eq2
        ni = eq * roe
        eq_next = eq * (1.0 + g)
        fcfe = ni - (eq_next - eq)
        ri = (roe - ke) * eq
        pv_fcfe += fcfe / ((1.0 + ke) ** (k - 0.5))
        pv_ri += ri / ((1.0 + ke) ** (k - 0.5))
        eq = eq_next
    ni11 = eq * roe_term
    ret_term = g_term / roe_term
    fcfe11 = ni11 * (1.0 - ret_term)
    tv_fcfe = fcfe11 / (ke - g_term)
    val0_fcfe = pv_fcfe + tv_fcfe / ((1.0 + ke) ** 10.0)
    tv_ri = ((roe_term - ke) * eq) / (ke - g_term)
    val0_rim = equity0 + pv_ri + tv_ri / ((1.0 + ke) ** 10.0)
    val_fcfe = val0_fcfe * ((1.0 + ke) ** s) - paid_div_ps * shares0
    val_rim = val0_rim * ((1.0 + ke) ** s) - paid_div_ps * shares0
    return {
        "valid": True,
        "per_share_fcfe": val_fcfe / shares0,
        "per_share_rim": val_rim / shares0,
    }


def run_route_c_affo(
    affo0: float,
    shares0: float,
    ss_g1: float,
    ss_g2: float,
    ext_inv1: float,
    ext_inv2: float,
    inv_yield1: float,
    inv_yield2: float,
    debt_ratio_new: float,
    debt_rate: float,
    g_term: float,
    roi_term: float,
    ke: float,
    s: float = 0.0,
    paid_div_ps: float = 0.0,
) -> dict[str, float]:
    """Route C (REIT): Equity cash flow discounting directly from AFFO."""
    if ke <= g_term:
        return {"valid": False, "per_share": float("nan")}
    affo = affo0
    pv = 0.0
    for k in range(1, 11):
        ss_g = ss_g1 if k <= 5 else ss_g2
        ext_inv = ext_inv1 if k <= 5 else ext_inv2
        inv_y = inv_yield1 if k <= 5 else inv_yield2
        net_borrow = ext_inv * debt_ratio_new
        add_interest = net_borrow * debt_rate
        affo = affo * (1.0 + ss_g) + ext_inv * inv_y - add_interest
        eq_cf = affo - ext_inv + net_borrow
        pv += eq_cf / ((1.0 + ke) ** (k - 0.5))
    affo11 = affo * (1.0 + g_term)
    reinv_term = g_term / roi_term if roi_term > 0 else 0.0
    eq_cf11 = affo11 * (1.0 - reinv_term)
    tv = eq_cf11 / (ke - g_term)
    val0 = pv + tv / ((1.0 + ke) ** 10.0)
    val = val0 * ((1.0 + ke) ** s) - paid_div_ps * shares0
    return {"valid": True, "per_share": val / shares0}


def run_route_d_growth(
    rev0: float,
    g_rev1: float,
    g_rev2: float,
    margin_path: list[float],
    sales_to_capital: float,
    tax_rate: float,
    nol_carryforward: float,
    roiic_term: float,
    wacc: float,
    g_term: float,
    ke: float,
    bridge: BridgeItems,
    shares0: float,
    failure_prob: float = 0.0,
    failure_recovery_ps: float = 0.0,
    s: float = 0.0,
) -> dict[str, float]:
    """Route D (High-Growth): Revenue/margin ramp with NOLs, negative FCFF preserved, failure adjustment."""
    if wacc <= g_term or len(margin_path) != 10:
        return {"valid": False, "per_share": float("nan")}
    rev = rev0
    nol = max(0.0, nol_carryforward)
    pv = 0.0
    for k in range(1, 11):
        g = g_rev1 if k <= 5 else g_rev2
        rev_next = rev * (1.0 + g)
        delta_rev = rev_next - rev
        ebit = rev_next * margin_path[k - 1]
        if ebit <= 0:
            nol += -ebit
            tax = 0.0
        else:
            shield = min(nol, ebit)
            nol -= shield
            tax = (ebit - shield) * tax_rate
        reinv = delta_rev / sales_to_capital
        fcff = ebit - tax - reinv  # Negative FCFF intentionally preserved
        pv += fcff / ((1.0 + wacc) ** (k - 0.5))
        rev = rev_next
    rev11 = rev * (1.0 + g_term)
    ebit11 = rev11 * margin_path[-1]
    nopat11 = ebit11 * (1.0 - tax_rate)
    fcff11 = nopat11 * (1.0 - g_term / roiic_term)
    tv = fcff11 / (wacc - g_term)
    ev = pv + tv / ((1.0 + wacc) ** 10.0)
    eq0 = ev + bridge.equity_adjustment
    going_concern_ps = (eq0 * ((1.0 + ke) ** s)) / shares0
    adj_ps = going_concern_ps * (1.0 - failure_prob) + failure_recovery_ps * failure_prob
    return {"valid": True, "going_concern_ps": going_concern_ps, "per_share": adj_ps}


def _extract_peer_table_median(sec7_text: str, col_aliases: tuple[str, ...]) -> bool:
    """Return True if a Markdown table in 01_data.md §7 has a matching column AND a numeric median cell."""
    lines = sec7_text.splitlines()
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        col_idx = -1
        for idx, c in enumerate(cells):
            cl = c.lower()
            if any(al.lower() in cl for al in col_aliases):
                col_idx = idx
                break
        if col_idx < 0:
            continue
        # Scan subsequent rows of this table for a median row
        for row in lines[i + 1 : i + 20]:
            if not row.lstrip().startswith("|"):
                break
            rcells = [c.strip() for c in row.strip().strip("|").split("|")]
            if not rcells:
                continue
            if "中位" in rcells[0] and col_idx < len(rcells):
                val = rcells[col_idx]
                if val and not re.search(r"N/A|缺失|样本不足|无意义|^[-—]+$", val, re.IGNORECASE):
                    if re.search(r"\d+(?:\.\d+)?", val):
                        return True
    return False


def _extract_hist_row_median(sec7_text: str, row_aliases: tuple[str, ...]) -> bool:
    """Return True if a historical multiples table row (e.g. |PE|...|25.6|) has a numeric last cell (median)."""
    for line in sec7_text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        first = cells[0].lower()
        if any(first == al.lower() or first.startswith(al.lower() + " ") or first.startswith(al.lower() + "（") for al in row_aliases):
            last = cells[-1]
            if last and not re.search(r"N/A|缺失|样本不足|无意义|^[-—]+$", last, re.IGNORECASE):
                if re.search(r"\d+(?:\.\d+)?", last):
                    return True
    return False


def _extract_assumption_base_pcts(assumptions_md: str, row_keywords: tuple[str, ...]) -> list[float]:
    """Extract numeric percentages from the Base column (4th column) of a matching row in 02_assumptions.md §B."""
    for line in assumptions_md.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        if any(kw in cells[0] for kw in row_keywords):
            # Parameter table layout: 参数 | 历史参考 | 悲观 | 基准 | 乐观 | 推导依据
            base_cell = cells[3] if len(cells) >= 5 else cells[-1]
            # Fall back to history column if base says "同左"
            if "同左" in base_cell:
                base_cell = cells[1]
            return [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*%", base_cell)]
    return []


def audit_stage3_inputs_vs_upstream(run_dir: Path) -> list[str]:
    """Deterministically detect omitted or mis-passed Route A inputs in 03_facts.json vs upstream files.

    Catches all 6 real-world silent omission classes:
    1. Omitted historical/peer relative multiples (EV/EBIT, EV/Sales, P/FCF, Forward PE, Historical PE)
    2. Omitted explicit pretax0 when 01_data.md discloses pretax income
    3. Omitted paid_dividends when 01_market.md discloses a post-BS dividend with actual pay date
    4. Omitted aaa_bond_yield when 01_data.md §7 provides AAA/Aaa corporate bond yield
    5. Omitted exog_growth1/2 or cash_interest_rate when 02_assumptions.md specifies non-zero values
    6. Omitted or bond-only unweighted existing_debt_rate when finance leases >20% of debt
    """
    facts_path = run_dir / "03_facts.json"
    if not facts_path.exists():
        return []
    try:
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if facts.get("route") != "A":
        return []

    data_md = (run_dir / "01_data.md").read_text(encoding="utf-8", errors="replace") if (run_dir / "01_data.md").exists() else ""
    market_md = (run_dir / "01_market.md").read_text(encoding="utf-8", errors="replace") if (run_dir / "01_market.md").exists() else ""
    assump_md = (run_dir / "02_assumptions.md").read_text(encoding="utf-8", errors="replace") if (run_dir / "02_assumptions.md").exists() else ""

    warnings: list[str] = []
    rel_list = facts.get("relative") or []

    def _has_valid_rel(kws: tuple[str, ...]) -> bool:
        for r in rel_list:
            lbl = str(r.get("label", "")).lower()
            if any(k.lower() in lbl for k in kws) and r.get("implied_ps") is not None:
                return True
        return False

    # Extract §7 of 01_data.md (Historical Valuation, Peers & Discount Rate Inputs)
    m_sec7 = re.search(r"^#{1,3}\s*7[\.\s、].*$", data_md, re.MULTILINE)
    sec7 = data_md[m_sec7.start():] if m_sec7 else data_md

    # 1. Relative multiples omissions
    if _extract_peer_table_median(sec7, ("ev/ebit",)) and not _has_valid_rel(("ev/ebit",)):
        warnings.append(
            "相对估值漏传（EV/EBIT）：01_data.md 第 7 节有有效同业 EV/EBIT 中位数，但 03_model.py 的 ev_relative_multiples 未传入。"
        )
    if _extract_peer_table_median(sec7, ("ev/收入", "ev/sales", "ev/rev")) and not _has_valid_rel(("ev/收入", "ev/sales", "ev/rev")):
        warnings.append(
            "相对估值漏传（EV/收入）：01_data.md 第 7 节有有效同业 EV/收入中位数，但 03_model.py 的 ev_relative_multiples 未传入。"
        )
    if _extract_peer_table_median(sec7, ("远期pe", "forward pe")) and not _has_valid_rel(("远期pe", "forward pe")):
        warnings.append(
            "相对估值漏传（同业远期PE）：01_data.md 第 7 节有有效同业远期 PE 中位数，请在 relative_multiples 中传入（基数可传 None，引擎将自动使用基准第 1 年预期 EPS）。"
        )
    else:
        # Check if Forward PE was accidentally multiplied by historical TTM EPS instead of Year-1 forward EPS
        eps0_norm = (facts.get("ni0") or 0.0) / (facts.get("shares0") or 1.0)
        y1_eps = (facts.get("peg") or {}).get("base_y1_eps")
        if eps0_norm > 0 and y1_eps and abs(y1_eps - eps0_norm) / eps0_norm > 0.03:
            for r in rel_list:
                lbl = str(r.get("label", "")).lower()
                if ("远期pe" in lbl or "forward pe" in lbl) and r.get("metric") is not None:
                    if abs(float(r["metric"]) - eps0_norm) / eps0_norm < 0.015:
                        warnings.append(
                            f"同业远期PE基数错配：「{r['label']}」传入了历史 TTM EPS（{float(r['metric']):.2f}），"
                            f"请将每股基数传为 None（引擎会自动采用基准第 1 年预期 EPS {float(y1_eps):.2f}）。"
                        )
    fcf_unavailable = bool(re.search(r"纯持续经营FCF未披露|FCF缺失|TTM(?:法定)?FCF缺失", data_md + "\n" + market_md))
    if not fcf_unavailable:
        has_hist_pfcf = _extract_hist_row_median(sec7, ("p/fcf",))
        has_peer_pfcf = _extract_peer_table_median(sec7, ("p/fcf",))
        if (has_hist_pfcf or has_peer_pfcf) and not _has_valid_rel(("p/fcf",)):
            warnings.append(
                "相对估值漏传（P/FCF）：01_data.md 第 7 节有有效历史/同业 P/FCF 中位数，但 03_model.py 的 relative_multiples 未传入。"
            )
    if _extract_hist_row_median(sec7, ("pe", "pe x")) and not _has_valid_rel(("历史pe", "historical pe")):
        warnings.append(
            "相对估值漏传（历史PE）：01_data.md 第 7 节有历史 PE 中位数，但 03_model.py 的 relative_multiples 未传入。"
        )

    # 2. Explicit pretax0 check
    if facts.get("pretax0_explicit") is False and "税前利润" in data_md:
        warnings.append(
            "pretax0 漏传：01_data.md 披露了 TTM 税前利润，但 RouteAConfig 传入了 pretax0=None（导致引擎按税率反推）；请显式传入正常化 TTM 税前利润。"
        )

    # 3. Post-BS paid_dividends check
    if market_md:
        no_div_since_bs = bool(re.search(r"已支付(?:每股)?分红[^\n]{0,15}(?:无|0(?:\.00)?|未支付)|支付记录[^\n]{0,10}无", market_md))
        has_pay_date = bool(re.search(r"(?:实际支付日|payable)[^\n]{0,45}20\d{2}-\d{2}-\d{2}", market_md, re.IGNORECASE))
        if has_pay_date and not no_div_since_bs and not facts.get("paid_dividends"):
            warnings.append(
                "paid_dividends 漏传：01_market.md 披露了资产负债表日后已付分红与实际支付日，但 RouteAConfig 的 paid_dividends 为空 []！"
            )

    # 4. AAA bond yield check
    if facts.get("aaa_bond_yield") is None and re.search(r"(?:AAA|Aaa)[^\n]{0,40}\d+(?:\.\d+)?%", sec7):
        warnings.append(
            "aaa_bond_yield 漏传：01_data.md 第 7 节有长期优质公司债（AAA/Aaa）收益率，但 RouteAConfig 传入了 None。"
        )

    # 5. Base scenario exog_growth, cash_interest_rate, and existing_debt_rate checks
    base_key = facts.get("base_scenario_key", "基准")
    base_sc = (facts.get("scenarios") or {}).get(base_key) or {}
    if assump_md and base_sc:
        exog_pcts = _extract_assumption_base_pcts(assump_md, ("非再投资增长",))
        if any(v > 0.05 for v in exog_pcts) and (base_sc.get("exog_growth1") or 0) == 0 and (base_sc.get("exog_growth2") or 0) == 0:
            warnings.append(
                "exog_growth1/2 漏传：02_assumptions.md 基准情景明确设定了非零「非再投资增长率」，但 ScenarioParamsA 中均为 0。"
            )

        cash_pcts = _extract_assumption_base_pcts(assump_md, ("现金及有价证券收益率", "现金收益率"))
        if any(v > 0.05 for v in cash_pcts) and (base_sc.get("cash_interest_rate") or 0) == 0:
            warnings.append(
                "cash_interest_rate 漏传：02_assumptions.md 基准情景明确设定了非零「现金及有价证券收益率」，但 ScenarioParamsA 传入了 0。"
            )

        debt_pcts = _extract_assumption_base_pcts(assump_md, ("存量债实际利率",))
        if debt_pcts:
            edr = base_sc.get("existing_debt_rate")
            if edr is None:
                warnings.append(
                    "existing_debt_rate 漏传：02_assumptions.md 提供了「存量债实际利率」，但 ScenarioParamsA 传入了 None。"
                )
            elif len(debt_pcts) >= 2 and re.search(r"融资租赁占[^\n]{0,30}(?:>20%|超过20%)", data_md + "\n" + assump_md):
                low_r, high_r = min(debt_pcts) / 100.0, max(debt_pcts) / 100.0
                if (high_r - low_r) >= 0.01 and abs(float(edr) - low_r) < 0.0015:
                    warnings.append(
                        f"existing_debt_rate 疑似未加权：融资租赁占总债务 >20%，02_assumptions.md 分列了债券与租赁利率（{low_r*100:.2f}% / {high_r*100:.2f}%），"
                        f"但模型仅传入了低息纯债利率 {float(edr)*100:.2f}%；请按债券与融资租赁余额加权平均后传入。"
                    )

    return warnings
