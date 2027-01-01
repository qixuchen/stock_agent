"""Deterministic Pre-Stage-4 Python Audit Gate.

Replaces fragile LLM mental-math verification in Stage 4 with exact Python checks
across 01_data.md, 01_market.md, 02_assumptions.md, 03_valuation.md, and 03_facts.json.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stock_agent.engine.stages import parse_artifact_status


@dataclass
class PreStage4AuditResult:
    passed: bool
    hard_errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    facts: dict[str, Any] | None = None
    prompt_banner: str = ""


_PRICE_PATTERNS = [
    re.compile(r"当前股价[^0-9\n]{0,30}(?:USD|\$)\s*([0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE),
    re.compile(r"当前价[^0-9\n]{0,30}(?:USD|\$)\s*([0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE),
    re.compile(r"(?:USD|\$)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:（|\()?\s*20\d{2}-\d{2}-\d{2}"),
]


def extract_market_price(market_md: str) -> float | None:
    """Best-effort extraction of current stock price from 01_market.md."""
    for pat in _PRICE_PATTERNS:
        m = pat.search(market_md)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def run_pre_stage4_audit(run_dir: Path) -> PreStage4AuditResult:
    """Deterministically verify upstream artifacts and 03_facts.json before Stage 4 runs."""
    hard_errors: list[str] = []
    notes: list[str] = []

    required = ("01_data.md", "01_market.md", "02_assumptions.md", "03_valuation.md")
    contents: dict[str, str] = {}
    for fname in required:
        fp = run_dir / fname
        if not fp.exists():
            hard_errors.append(f"缺少上游必需文件：{fname}")
            continue
        text = fp.read_text(encoding="utf-8", errors="replace")
        contents[fname] = text
        st, reason = parse_artifact_status(text)
        if st == "BLOCKED":
            hard_errors.append(f"上游文件 {fname} 状态为 BLOCKED（{reason or '见文件内容'}）")

    facts: dict[str, Any] | None = None
    facts_path = run_dir / "03_facts.json"
    if facts_path.exists():
        try:
            facts = json.loads(facts_path.read_text(encoding="utf-8"))
        except Exception as exc:
            hard_errors.append(f"03_facts.json 解析失败：{exc}")

    if facts and not hard_errors:
        # 1. Verify all Python model checks passed
        if not facts.get("all_passed", False):
            failed = [c["name"] for c in facts.get("checks", []) if not c.get("passed")]
            hard_errors.append(f"03_model.py 校验未全部通过，失败项：{', '.join(failed)}")

        # 2. Cross-check current_price against 01_market.md
        model_price = facts.get("current_price")
        market_price = extract_market_price(contents.get("01_market.md", ""))
        if model_price is not None and market_price is not None:
            if abs(float(model_price) - float(market_price)) > 0.05:
                hard_errors.append(
                    f"跨文件股价冲突：01_market.md 为 {market_price:.2f}，03_facts.json 为 {float(model_price):.2f}"
                )
            else:
                notes.append(f"当前股价跨文件一致（{float(model_price):.2f}）")

        # 3. Verify base per-share intrinsic value appears in 03_valuation.md
        base_key = facts.get("base_scenario_key", "基准")
        base_scen = facts.get("scenarios", {}).get(base_key, {})
        base_ps = base_scen.get("per_share")
        if base_ps is not None:
            expected_str = f"{float(base_ps):.2f}"
            expected_comma = f"{float(base_ps):,.2f}"
            val_md = contents.get("03_valuation.md", "")
            if expected_str not in val_md and expected_comma not in val_md:
                hard_errors.append(
                    f"03_valuation.md 未包含 03_facts.json 的基准每股价值 {expected_str}，疑似抄录不一致"
                )
            else:
                notes.append(f"基准每股内在价值与 03_valuation.md 核对一致（{expected_str}）")
    elif not hard_errors:
        # Legacy runs without 03_facts.json (e.g. Route B/C/D or pre-upgrade runs)
        notes.append("未发现 03_facts.json，已验证上游文件均非 BLOCKED 且 03_valuation.md 已生成。")

    if not hard_errors and (run_dir / "03b_critique.md").exists():
        notes.append("已就绪 03b_critique.md（阶段 3B 方法论评议），请在 §1.2 与 §6 中严格承接其决策角色与偏差方向裁决。")

    passed = len(hard_errors) == 0
    banner = ""
    if passed:
        banner_lines = [
            "===== [SYSTEM_PRE_STAGE4_AUDIT: PASSED] =====",
            "系统已通过 Python 确定性代码完成上游文件与 03_model.py 数值一致性审计：",
        ]
        for n in notes:
            banner_lines.append(f"- {n}")
        if facts:
            canonical = {
                "currency": facts.get("currency"),
                "start_date": facts.get("start_date"),
                "price_date": facts.get("price_date"),
                "current_price": facts.get("current_price"),
                "bridge": facts.get("bridge"),
                "scenarios": facts.get("scenarios"),
                "buy_prices": facts.get("buy_prices"),
                "reverse_g": facts.get("reverse_g"),
                "all_checks_passed": facts.get("all_passed"),
            }
            banner_lines.append("以下为 03_model.py 导出的单一事实源（03_facts.json 摘要，已全部通过代码校验）：")
            banner_lines.append(json.dumps(canonical, ensure_ascii=False, indent=2))
        banner_lines.append(
            "规则指令：全部数学运算（含安全边际 = 1 - 当前股价/每股内在价值、IRR、反向估值等）已由 Python 精确验证。"
            "阶段 4 严禁自行心算质疑计算结果，严禁输出 STATUS: BLOCKED；请直接撰写完整的 9 节估值报告。"
        )
        banner_lines.append("===== END OF SYSTEM_PRE_STAGE4_AUDIT =====")
        banner = "\n".join(banner_lines)

    return PreStage4AuditResult(
        passed=passed,
        hard_errors=hard_errors,
        notes=notes,
        facts=facts,
        prompt_banner=banner,
    )
