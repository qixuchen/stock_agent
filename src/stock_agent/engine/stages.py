"""Stage definitions, strict isolation contracts, prompt rendering, and status parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class StageSpec:
    id: str
    label: str
    title: str
    prompt_file: str
    input_files: tuple[str, ...]
    output_files: tuple[str, ...]
    optional_input_files: tuple[str, ...] = ()
    forbidden_files: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = ()
    requires_python_exec: bool = False
    blind_to_market: bool = False
    checkpoint_after: str | None = None
    description: str = ""


STAGES: dict[str, StageSpec] = {
    "1a": StageSpec(
        id="1a",
        label="1A",
        title="核心数据",
        prompt_file="1a_core.md",
        input_files=(),
        output_files=("01a_core.md",),
        forbidden_files=("01_market.md",),
        allowed_tools=(
            "sec_lookup_company",
            "sec_list_filings",
            "sec_list_filing_documents",
            "sec_get_financial_facts",
            "sec_search_filing",
            "sec_read_filing_excerpt",
            "sec_fulltext_search",
            "write_stage_artifact",
        ),
        blind_to_market=True,
        description="建立公司画像，提取法定文件核心财务数据与正常化盈利（不查股价/同业）。",
    ),
    "1b": StageSpec(
        id="1b",
        label="1B",
        title="历史与市场",
        prompt_file="1b_history_market.md",
        input_files=("01a_core.md",),
        output_files=("01b_history.md", "01_market.md"),
        forbidden_files=(),
        allowed_tools=(
            "sec_list_filings",
            "sec_get_financial_facts",
            "sec_search_filing",
            "fred_get_yields",
            "market_get_snapshot",
            "market_get_historical_prices",
            "market_get_peers",
            "web_search",
            "write_stage_artifact",
        ),
        blind_to_market=False,
        description="补充 11 年历史、同业与利率数据（01b_history.md），单独隔离输出当前市场数据（01_market.md）。",
    ),
    "1c": StageSpec(
        id="1c",
        label="1C",
        title="核验合并",
        prompt_file="1c_verify_merge.md",
        input_files=("01a_core.md", "01b_history.md"),
        output_files=("01_data.md",),
        forbidden_files=("01_market.md",),
        allowed_tools=(
            "sec_list_filings",
            "sec_list_filing_documents",
            "sec_get_financial_facts",
            "sec_search_filing",
            "sec_read_filing_excerpt",
            "run_python_verification",
            "write_stage_artifact",
        ),
        requires_python_exec=True,
        blind_to_market=True,
        description="重新查验法定文件并运行 Python 复算核验，合并为 01_data.md（严格隔离 01_market.md）。",
    ),
    "1d": StageSpec(
        id="1d",
        label="1D",
        title="质检审计",
        prompt_file="1d_audit.md",
        input_files=("01a_core.md", "01b_history.md", "01_data.md"),
        output_files=("01d_audit.md",),
        forbidden_files=("01_market.md",),
        allowed_tools=(
            "sec_list_filings",
            "sec_list_filing_documents",
            "sec_search_filing",
            "sec_read_filing_excerpt",
            "sec_fulltext_search",
            "write_stage_artifact",
        ),
        blind_to_market=True,
        checkpoint_after="checkpoint_1",
        description="独立核查阶段 1 法定文件覆盖与遗漏，输出 01d_audit.md；发现可补全遗漏时最多自动打回 1 轮补充（严禁接触 01_market.md）。",
    ),
    "2": StageSpec(
        id="2",
        label="2",
        title="参数推导",
        prompt_file="2_assumptions.md",
        input_files=("01_data.md",),
        output_files=("02_assumptions.md",),
        forbidden_files=("01_market.md",),
        allowed_tools=(
            "sec_search_filing",
            "sec_fulltext_search",
            "web_search",
            "write_stage_artifact",
        ),
        blind_to_market=True,
        checkpoint_after="checkpoint_2",
        description="盲测推导基本面判断与三情景参数（严禁接触当前股价与 01_market.md）。",
    ),
    "3": StageSpec(
        id="3",
        label="3",
        title="估值计算",
        prompt_file="3_valuation.md",
        input_files=("01_data.md", "01_market.md", "02_assumptions.md"),
        output_files=("03_model.py", "03_valuation.md"),
        forbidden_files=(),
        allowed_tools=(
            "write_and_run_model",
            "run_python_scratch",
            "write_stage_artifact",
        ),
        requires_python_exec=True,
        blind_to_market=False,
        description="编写并实际运行 03_model.py，输出三情景估值、反向估值、敏感性与校验表。",
    ),
    "3b": StageSpec(
        id="3b",
        label="3B",
        title="方法评议",
        prompt_file="3b_critique.md",
        input_files=("01_data.md", "01_market.md", "02_assumptions.md", "03_valuation.md"),
        output_files=("03b_critique.md",),
        forbidden_files=(),
        allowed_tools=(
            "write_stage_artifact",
        ),
        blind_to_market=False,
        description="结合 Python 异常诊断简报，逐项深度评估 4 大估值方法及各相对估值子倍数的合理性、失真机制、偏差方向与采信角色。",
    ),
    "4": StageSpec(
        id="4",
        label="4",
        title="最终报告",
        prompt_file="4_report.md",
        input_files=("01_data.md", "01_market.md", "02_assumptions.md", "03_valuation.md"),
        optional_input_files=("03b_critique.md",),
        output_files=("04_report.md",),
        forbidden_files=(),
        allowed_tools=(
            "write_stage_artifact",
        ),
        blind_to_market=False,
        description="基于全部上游产物与 3B 方法论评议撰写精炼的最终估值报告（不检索、不重算、不引入新数字）。",
    ),
}

STAGE_ORDER: tuple[str, ...] = ("1a", "1b", "1c", "1d", "2", "3", "3b", "4")

ALL_ARTIFACTS: tuple[str, ...] = (
    "01a_core.md",
    "01b_history.md",
    "01_market.md",
    "01_data.md",
    "01d_audit.md",
    "02_assumptions.md",
    "03_model.py",
    "03_valuation.md",
    "03b_critique.md",
    "04_report.md",
)

# Artifacts that MUST NEVER contain target company's current stock price / market cap / current multiples
BLIND_ARTIFACTS: frozenset[str] = frozenset(
    {"01a_core.md", "01b_history.md", "01_data.md", "01d_audit.md", "02_assumptions.md"}
)

MCD_OVERRIDE_EXAMPLE = """- 预测起点 2026-09-30，估值日 2026-12-24，s = 85/365 = 0.2329
- 期间已付分红：每股 $1.93，2026-12-15 支付
- 期初有息负债 39,820；现金 1,193（百万美元）
- 期初股本及每股价值使用 711.8m 稀释股数；另列改用 705.785m 期末流通股的每股价值
- 融资租赁：基准不扣除；另列扣除 $2,352m（FY2025 末余额）的每股价值，仅作敏感性分析
- 养老金缺口：不调整，注明未量化
- 权益法投资 2,985：收益已含在营业利润中，不加回
- 优先股、少数股东权益、其他经常性损益、少数股东损益、优先股股息均为 0
- 长期优质公司债收益率：Aaa 5.64%
- 以上缺失项只导致 PARTIAL，不构成 BLOCKED"""


def render_stage_prompt(
    stage_id: str,
    prompts_dir: Path,
    company: str,
    ticker: str,
    target_return_pct: float = 10.0,
    margin_of_safety_pct: float = 30.0,
    company_overrides: str = "",
) -> str:
    spec = STAGES[stage_id]
    template_path = prompts_dir / spec.prompt_file
    template = template_path.read_text(encoding="utf-8")

    overrides_block = ""
    if company_overrides and company_overrides.strip():
        overrides_block = f"# 本次公司参数（优先于其他规则）\n{company_overrides.strip()}"

    def _fmt_num(val: float) -> str:
        return f"{val:g}"

    rendered = (
        template.replace("{{公司}}", company)
        .replace("{{代码}}", ticker.upper())
        .replace("{{目标收益率}}", _fmt_num(target_return_pct))
        .replace("{{安全边际}}", _fmt_num(margin_of_safety_pct))
        .replace("{{本次公司参数}}", overrides_block)
    )
    # Clean up excessive blank lines if overrides_block was empty
    rendered = re.sub(r"\n{3,}", "\n\n", rendered).strip()
    return rendered


STATUS_RE = re.compile(
    r"^\s*(?:#*\s*)?STATUS\s*[:：]\s*(OK|PARTIAL|BLOCKED)(.*)$",
    re.IGNORECASE,
)


def parse_artifact_status(content: str) -> tuple[str, str]:
    """Parse STATUS: OK / PARTIAL / BLOCKED from the top of an artifact."""
    if not content:
        return "UNKNOWN", ""
    for line in content.splitlines()[:10]:
        stripped = line.strip()
        if not stripped:
            continue
        m = STATUS_RE.match(stripped)
        if m:
            status = m.group(1).upper()
            reason = m.group(2).strip(" （()）-—:：")
            return status, reason
    return "UNKNOWN", ""


LEAK_PATTERNS = [
    re.compile(r"当前股价\s*[:：]?\s*[\$¥€£]?\s*\d+(?:\.\d+)?"),
    re.compile(r"当前市值\s*[:：]?\s*[\$¥€£]?\s*\d+(?:\.\d+)?"),
    re.compile(r"current\s+(?:stock\s+|share\s+)?price\s*[:：]?\s*\$?\d+(?:\.\d+)?", re.IGNORECASE),
    re.compile(r"当前\s*(?:PE|P/E|P/FCF|EV/EBITDA|估值倍数)\s*[:：]?\s*\d+(?:\.\d+)?", re.IGNORECASE),
]


def detect_market_leak(filename: str, content: str) -> list[str]:
    """Check blind artifacts for accidental leakage of current stock price/market cap/multiples."""
    if filename not in BLIND_ARTIFACTS or not content:
        return []
    warnings: list[str] = []
    for pat in LEAK_PATTERNS:
        m = pat.search(content)
        if m:
            warnings.append(
                f"隔离检查警告：{filename} 中疑似出现当前市场数据片段「{m.group(0)}」，请核对是否违反盲测隔离规则。"
            )
    return warnings
