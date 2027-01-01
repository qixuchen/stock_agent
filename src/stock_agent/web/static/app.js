/* Stock Agent Workbench Frontend */

const ARTIFACT_TO_STAGE = {
  "01a_core.md": "1a",
  "01b_history.md": "1b",
  "01_market.md": "1b",
  "01_data.md": "1c",
  "01d_audit.md": "1d",
  "02_assumptions.md": "2",
  "03_model.py": "3",
  "03_valuation.md": "3",
  "03b_critique.md": "3b",
  "04_report.md": "4",
};

const STAGE_PRIMARY_ARTIFACT = {
  "1a": "01a_core.md",
  "1b": "01b_history.md",
  "1c": "01_data.md",
  "1d": "01d_audit.md",
  "2": "02_assumptions.md",
  "3": "03_valuation.md",
  "3b": "03b_critique.md",
  "4": "04_report.md",
};

const PIPELINE_STATUS_LABELS = {
  idle: { text: "待运行", cls: "badge-muted" },
  running: { text: "运行中...", cls: "badge-running" },
  awaiting_checkpoint_1: { text: "等待检查点 1", cls: "badge-cp" },
  awaiting_checkpoint_2: { text: "等待检查点 2", cls: "badge-cp" },
  completed: { text: "已完成", cls: "badge-ok" },
  blocked: { text: "BLOCKED 已中止", cls: "badge-blocked" },
  error: { text: "执行出错", cls: "badge-error" },
};

const state = {
  meta: null,
  runs: [],
  currentRunId: null,
  currentRun: null,
  artifacts: [],
  currentArtifact: "01a_core.md",
  artifactContent: "",
  artifactProvenance: null,
  metricsLedger: null,
  metricsById: new Map(),
  drawerTab: "detail", // detail | dag | directory
  drawerHistory: [],
  dagBranch: "all", // all | dcf | irr | aux
  activeScenario: "基准", // 悲观 | 基准 | 乐观
  provRegistry: new Map(),
  provPinnedEl: null,
  mode: "preview", // preview | edit
  dirty: false,
  modelOutput: "",
  eventSource: null,
};

const $ = (sel) => document.querySelector(sel);

function showToast(msg, duration = 2600) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), duration);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* Data Provenance helpers (footnotes + deterministic 03_facts.json auto-binding) */
const PROV_KIND_LABELS = {
  fact: "[事实]",
  calc: "[计算]",
  third_party: "[第三方]",
  assumption: "[假设]",
};

function parseFootnoteDef(id, rawBody) {
  let body = rawBody.trim();
  let kind = "fact";
  if (/\[计算\]/.test(body)) kind = "calc";
  else if (/\[第三方\]/.test(body)) kind = "third_party";
  else if (/\[假设\]/.test(body)) kind = "assumption";
  else if (/\[事实\]/.test(body)) kind = "fact";

  const urlMatch = body.match(/https?:\/\/[^\s)）>]+/);
  const url = urlMatch ? urlMatch[0].replace(/[.,;。，；]+$/, "") : "";
  const cleanBody = body
    .replace(/\[(事实|计算|第三方|假设)\]\s*/g, "")
    .replace(url, "")
    .trim();

  let formula = cleanBody;
  let source = `文档脚注 [^${id}]`;
  const parts = cleanBody.split(/\s*\|\s*来源[:：]?\s*|\s*；\s*来源[:：]?\s*|\s*来源[:：]\s*/);
  if (parts.length >= 2) {
    formula = parts[0].trim();
    source = parts.slice(1).join(" · ").replace(/[|｜\s]+$/, "").trim() || source;
  }

  return {
    id: `fn:${id}`,
    label: `溯源说明（[^${id}]）`,
    kind,
    formula: formula || rawBody.trim(),
    source,
    url,
  };
}

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function applyAutoProvenanceToHtml(html, autoEntries, registry) {
  if (!autoEntries || !autoEntries.length) return { html, count: 0 };

  // Build token -> entry lookup (longest token first; higher priority wins duplicates)
  const tokenMap = new Map();
  for (const entry of autoEntries) {
    registry.set(entry.id, entry);
    for (const tok of entry.tokens || []) {
      if (!tokenMap.has(tok)) tokenMap.set(tok, entry);
    }
  }
  const allTokens = [...tokenMap.keys()].sort((a, b) => b.length - a.length);
  if (!allTokens.length) return { html, count: 0 };

  const pattern = new RegExp(
    `(?<![0-9.,$])(${allTokens.map(escapeRegex).join("|")})(?![0-9%])`,
    "g"
  );

  // Safely process only text segments outside HTML tags and outside code/pre/a/existing prov-token spans
  const parts = html.split(/(<[^>]+>)/g);
  let skipDepth = 0;
  let count = 0;
  const out = parts.map((part) => {
    if (part.startsWith("<")) {
      if (/^<(code|pre|a)\b/i.test(part) || /^<span\b[^>]*class="[^"]*prov-token/i.test(part)) {
        skipDepth++;
      } else if (/^<\/(code|pre|a|span)>/i.test(part) && skipDepth > 0) {
        skipDepth--;
      }
      return part;
    }
    if (skipDepth > 0 || !part.trim()) return part;
    return part.replace(pattern, (matched) => {
      const entry = tokenMap.get(matched);
      if (!entry) return matched;
      count++;
      return `<span class="prov-token prov-${escapeHtml(entry.kind)}" data-prov-id="${escapeHtml(entry.id)}" tabindex="0">${matched}</span>`;
    });
  });

  return { html: out.join(""), count };
}

function extractFiscalYear(label) {
  if (!label) return null;
  const s = String(label).trim();
  const m = s.match(/^(?:FY\s*)?(\d{2}|\d{4})(?:\b|[^0-9])/i);
  if (!m) return null;
  const raw = m[1];
  if (raw.length === 4) {
    const y = parseInt(raw, 10);
    return y >= 2005 && y <= 2035 ? String(y) : null;
  }
  const y2 = parseInt(raw, 10);
  return y2 >= 10 && y2 <= 35 ? String(2000 + y2) : null;
}

function canonicalXbrlMetric(label) {
  if (!label) return null;
  const s = String(label).replace(/\[[^\]]*\]/g, "").trim();
  const low = s.toLowerCase();
  if (/毛利率/.test(s)) return "gross_margin";
  if (/营业利润率|营业利率/.test(s)) return "operating_margin";
  if (/sg&a|销售及管理/.test(low) && /毛利/.test(s)) return "sga_to_gp";
  if (/研发/.test(s) && /毛利/.test(s)) return "rd_to_gp";
  if (/capex.*净利|资本开支.*净利/i.test(s)) return "capex_to_ni";
  if (/长期债务.*净利|长债.*净利/.test(s)) return "lt_debt_to_ni";
  if (/有效税率|实际税率/.test(s)) return "effective_tax_rate";
  if (/存量债.*利率|债务综合利率|^利率/.test(s)) return "eff_debt_rate";
  if (/^fcf|自由现金流/i.test(s) && !/每股|cagr|分位|收益率|p\/fcf/i.test(s)) return "fcf";
  if (/营收|营业收入|revenue/i.test(s) && !/增速|cagr|占比|ev\/|p\//i.test(s)) return "revenue";
  if (/营业利润|ebit/i.test(s) && !/率|增速|cagr|ev\/|目标|增长/i.test(s)) return "operating_income";
  if (/税前利润/.test(s) && !/率|收益率/.test(s)) return "pretax_income";
  if (/所得税/.test(s)) return "income_tax_expense";
  if (/净利润|净利/i.test(s) && !/率|增速|cagr|capex|长债|长期债务|分红/i.test(s)) return "net_income";
  if (/稀释\s*eps|^eps/i.test(s) && !/cagr|10年/i.test(s)) return "diluted_eps";
  if (/稀释股数/.test(s)) return "diluted_shares";
  if (/期末.*股|期末股本|期末股数/.test(s)) return "ending_shares";
  if (/经营现金流|^cfo/i.test(s)) return "operating_cash_flow";
  if (/资本开支|^capex/i.test(s) && !/净利|率/.test(s)) return "capex";
  if (/折旧.*摊销|折旧摊销/.test(s)) return "depreciation_amortization";
  if (/利息支出|利息费用/.test(s)) return "interest_expense";
  if (/股权激励/.test(s) && !/稀释率/.test(s)) return "stock_based_compensation";
  if (/现金分红|分红总额/.test(s)) return "dividends_paid";
  if (/每股分红|^dps/i.test(s) && !/cagr|增长|累计/i.test(s)) return "dividends_per_share";
  if (/^回购|回购额|回购金额/.test(s) && !/均价/.test(s)) return "share_repurchases";
  if (/现金及等价物|^现金$/i.test(s)) return "cash_and_equivalents";
  if (/有息债务|去重.*债务/.test(s) && !/营业利润|利率/.test(s)) return "total_debt";
  return null;
}

function canonicalForecastCol(header) {
  const s = String(header || "").trim();
  if (/净利润/.test(s)) return "ni";
  if (/核心现金流|fcff/i.test(s)) return "fcff";
  if (/每股分红|dps/i.test(s)) return "dps";
  if (/分红/.test(s)) return "div";
  if (/回购/.test(s)) return "buyback";
  if (/增发/.test(s)) return "issue";
  if (/期末股本/.test(s)) return "shares";
  if (/^eps/i.test(s)) return "eps";
  if (/折现/.test(s)) return "dcf";
  return null;
}

function canonicalAssumptionParam(label) {
  const s = String(label || "").replace(/\[[^\]]*\]/g, "").trim();
  if (/营业利润增长|ebit\s*增长|营收增长/i.test(s)) return "ebit_growth";
  if (/再投资率/.test(s)) return "reinv";
  if (/永续.*roiic|永续.*增长|永续g/i.test(s)) return "g_term";
  if (/roiic/i.test(s)) return "roiic";
  if (/有效税率|税率/.test(s)) return "tax_rate";
  if (/wacc|股权资本成本|\bke\b/i.test(s)) return "wacc_ke";
  if (/第\s*10\s*年.*pe|期末.*pe|合理.*倍数|p\/affo/i.test(s)) return "exit_pe";
  if (/分红率|分红比例/.test(s)) return "payout";
  if (/股权激励|sbc.*稀释/i.test(s)) return "sbc";
  if (/现金.*收益率|短投.*收益率/.test(s)) return "cash_rate";
  if (/债务利率|存量债|新增债/.test(s)) return "debt_rate";
  if (/目标.*负债|资本结构/.test(s)) return "target_lev";
  return null;
}

function resolveTableCellProvenance(headers, row, colIdx, provPayload, registry) {
  if (!provPayload || colIdx <= 0) return null;
  const rawCell = (row[colIdx] ?? "").trim();
  if (!rawCell || /^(-|—|N\/A|缺失|无意义|不适用|同左|\*)$/i.test(rawCell)) return null;
  if (!/\d/.test(rawCell)) return null;

  const h0 = (headers[0] || "").trim();
  const colH = (headers[colIdx] || "").trim();
  const row0 = (row[0] || "").trim();

  // 0. Key Assumptions Table (04_report.md §4 or 02_assumptions.md §B: h0 is "参数")
  if (/^参数/.test(h0) && headers.some((h) => /基准|历史参考|合理区间/.test(h))) {
    const aMap = provPayload.assumptions_map || {};
    const pKey = canonicalAssumptionParam(row0);
    const meta = pKey ? aMap[pKey] : null;
    const cleanParam = row0.replace(/\[[^\]]*\]/g, "").trim();

    if (/历史参考/.test(colH)) {
      const isThird = /Rf|国债|ERP|Beta|同业|第三方/i.test(rawCell);
      const url = /Rf|国债/i.test(rawCell)
        ? "https://fred.stlouisfed.org/series/DGS10"
        : /ERP/i.test(rawCell)
        ? "https://pages.stern.nyu.edu/~adamodar/"
        : "";
      const cardId = `assump_hist:${pKey || cleanParam}`;
      const detail = meta && meta.historical ? `02_assumptions.md 记录：${meta.historical}` : rawCell;
      const card = {
        id: cardId,
        label: `历史参考锚点：${cleanParam}`,
        kind: isThird ? "third_party" : "fact",
        formula: detail,
        source: isThird
          ? "01_data.md §7 折现率输入（FRED / Damodaran / Yahoo）"
          : "01_data.md（法定历史财报、分部业绩与护城河比率）",
        url,
      };
      registry.set(cardId, card);
      return card;
    }

    if (/基准|合理区间|悲观|乐观/.test(colH)) {
      const cardId = `assump_val:${pKey || cleanParam}:${colH}`;
      const rationaleColIdx = headers.findIndex((h) => /推导依据/.test(h));
      const rowRationale = rationaleColIdx >= 0 ? (row[rationaleColIdx] || "").trim() : "";
      const parts = [];
      if (meta) {
        parts.push(`三情景取值：悲观 ${meta.bear} ｜ 基准 ${meta.base} ｜ 乐观 ${meta.bull}`);
        if (meta.b0_summary) parts.push(`B0 分部加总：${meta.b0_summary}`);
        if (meta.rationale) parts.push(`阶段 2 推导依据：${meta.rationale}`);
      } else {
        parts.push(`取值：${rawCell}`);
        if (rowRationale) parts.push(`推导依据：${rowRationale}`);
      }
      const card = {
        id: cardId,
        label: `阶段 2 估值假设：${cleanParam}（${colH}）`,
        kind: "assumption",
        formula: parts.join("\n"),
        source: meta && meta.b0_summary ? "02_assumptions.md §B0 分部汇总 & §B 参数表" : "02_assumptions.md §B 参数表",
        url: "",
      };
      registry.set(cardId, card);
      return card;
    }
  }

  // 1. 10-Year Forecast Table (row0 is 1..10, h0 contains "年")
  const yearlyCells = provPayload.yearly_cells || {};
  if (/年/.test(h0) && /^[1-9]$|^10$/.test(row0)) {
    const fCol = canonicalForecastCol(colH);
    if (fCol) {
      const card = yearlyCells[`${row0}|${fCol}`];
      if (card) {
        registry.set(card.id, card);
        return card;
      }
    }
  }

  // 2. Sensitivity Table (h0 contains WACC/折现率, row0 & colH are percentages)
  if (/wacc|折现率/i.test(h0) && /%$/.test(row0) && /%$/.test(colH)) {
    const isGt = /永续/.test(h0);
    const kindKey = isGt ? "gt" : "g1";
    const sensCells = provPayload.sens_cells || {};
    const hit = sensCells[`${kindKey}|${row0}|${colH}`];
    if (hit) {
      registry.set(hit.id, hit);
      return hit;
    }
    // Dynamic fallback for pre-V2 03_facts.json runs
    const bm = provPayload.base_meta || {};
    const keStr = bm.ke != null ? `${(bm.ke * 100).toFixed(2)}%` : "基准 Ke";
    const curSym = bm.currency === "USD" || !bm.currency ? "$" : `${bm.currency} `;
    const cardId = `sens_dyn:${kindKey}:${row0}:${colH}`;
    const card = {
      id: cardId,
      label: isGt
        ? `敏感性：WACC ${row0} × 永续增长 ${colH}`
        : `敏感性：WACC ${row0} × 前5年增长 ${colH}`,
      kind: "calc",
      formula: isGt
        ? `保持其余基准参数不变，将 WACC 调为 ${row0}、永续增长率调为 ${colH}（永续再投资率 = g ÷ 永续ROIIC 联动，滚动利率 Ke 保持 ${keStr}），重算基准每股价值 = ${curSym}${rawCell}`
        : `保持其余基准参数不变，将 WACC 调为 ${row0}、前 5 年 EBIT 增速调为 ${colH}（再投资率按增量 ROIIC 同步联动，滚动利率 Ke 保持 ${keStr}），重算基准每股价值 = ${curSym}${rawCell}`,
      source: "03_model.py（DCF 二维敏感性重算）",
      url: "",
    };
    registry.set(cardId, card);
    return card;
  }

  // 3. SEC XBRL Historical Table (both orientations: metric-in-row0/year-in-colH OR year-in-row0/metric-in-colH)
  const xbrlCells = provPayload.xbrl_cells || {};
  const yrCol = extractFiscalYear(colH);
  const yrRow = extractFiscalYear(row0);
  if (yrCol) {
    const mKey = canonicalXbrlMetric(row0);
    if (mKey && xbrlCells[`${mKey}|${yrCol}`]) {
      const card = xbrlCells[`${mKey}|${yrCol}`];
      registry.set(card.id, card);
      return card;
    }
  }
  if (yrRow) {
    const mKey = canonicalXbrlMetric(colH);
    if (mKey && xbrlCells[`${mKey}|${yrRow}`]) {
      const card = xbrlCells[`${mKey}|${yrRow}`];
      registry.set(card.id, card);
      return card;
    }
  }
  // TTM column in historical table
  if (/^TTM\b/i.test(colH)) {
    const mKey = canonicalXbrlMetric(row0);
    if (mKey) {
      const cardId = `ttm:${mKey}`;
      const cleanName = row0.replace(/\[[^\]]*\]/g, "").trim();
      const card = {
        id: cardId,
        label: `TTM ${cleanName}`,
        kind: "calc",
        formula: `TTM = 最近完整财年(10-K) + 本年累计(最新10-Q YTD) − 上年同期累计(上年10-Q YTD) = ${rawCell}`,
        source: "01_data.md（由最新 10-K 与 10-Q 滚动计算并经 1C Python 复算核验）",
        url: "",
      };
      registry.set(cardId, card);
      return card;
    }
  }

  // 4. CAGR Growth Table
  const cagrMatch = colH.match(/(3|5|10)\s*年/);
  if (cagrMatch && /cagr|增长|缩股/i.test(h0 + " " + row0 + " " + colH)) {
    const n = cagrMatch[1];
    const cleanRow = row0.replace(/\[[^\]]*\]/g, "").trim();
    const isShrink = /缩股|缩减/.test(cleanRow);
    const cardId = `cagr:${cleanRow}:${n}`;
    const card = {
      id: cardId,
      label: `${cleanRow}（${n} 年复合率）`,
      kind: "calc",
      formula: isShrink
        ? `年均净股本缩减率 = 1 − (期末股本 ÷ ${n}年前基期股本)^(1/${n}) = ${rawCell}（正值表示净缩股）`
        : `${n} 年复合年化增长率 CAGR = (终值 ÷ ${n}年前基值)^(1/${n}) − 1 = ${rawCell}（使用 ${Number(n) + 1} 个年末数据点）`,
      source: "01_data.md §3 增长表（1C Python 复算核验）",
      url: "",
    };
    registry.set(cardId, card);
    return card;
  }

  // 5. Peer Comparison Table (row0 is an uppercase US stock ticker like MSFT, META, AMZN, YUM)
  if (/^[A-Z]{2,5}$/.test(row0) && !/^(FY|TTM|EPS|FCF|CFO|ROIC|ROE|ROA|WACC|IRR|PE|EV|USD)$/.test(row0)) {
    const cardId = `peer:${row0}:${colH}`;
    const card = {
      id: cardId,
      label: `同业 ${row0} · ${colH}`,
      kind: "third_party",
      formula: `同业 ${row0} 统一日期快照指标 ${colH} = ${rawCell}`,
      source: `Yahoo Finance (${row0}) · market_get_peers`,
      url: `https://finance.yahoo.com/quote/${row0}`,
    };
    registry.set(cardId, card);
    return card;
  }

  // 6. Discount Rate Input Table (FRED / Damodaran / Yahoo Beta)
  if (/10Y|国债|DGS10/i.test(row0)) {
    const cardId = `dr:dgs10:${colIdx}`;
    const card = {
      id: cardId,
      label: "10 年期美国国债收益率（无风险利率 Rf）",
      kind: "third_party",
      formula: `FRED DGS10 最新有效观测值 = ${rawCell}（用于 CAPM 股权资本成本与永续增长率上限锚定）`,
      source: "Federal Reserve Economic Data (FRED: DGS10)",
      url: "https://fred.stlouisfed.org/series/DGS10",
    };
    registry.set(cardId, card);
    return card;
  }
  if (/AAA|Aaa|优质公司债/i.test(row0)) {
    const cardId = `dr:aaa:${colIdx}`;
    const card = {
      id: cardId,
      label: "长期优质公司债收益率（AAA/Aaa）",
      kind: "third_party",
      formula: `FRED ICE BofA AAA / Moody's Aaa 长期企业债收益率 = ${rawCell}（用于股权债券法比较与 WACC 下限核对）`,
      source: "Federal Reserve Economic Data (FRED: BAMLC0A1CAAAEY / AAA)",
      url: "https://fred.stlouisfed.org/series/BAMLC0A1CAAAEY",
    };
    registry.set(cardId, card);
    return card;
  }
  if (/ERP|股权风险溢价/i.test(row0)) {
    const cardId = `dr:erp:${colIdx}`;
    const card = {
      id: cardId,
      label: "美国隐含股权风险溢价（Implied ERP）",
      kind: "third_party",
      formula: `NYU Stern Damodaran 月度美股隐含 ERP = ${rawCell}（用于 CAPM: Ke = Rf + Beta_adj × ERP）`,
      source: "Prof. Aswath Damodaran (NYU Stern)",
      url: "https://pages.stern.nyu.edu/~adamodar/",
    };
    registry.set(cardId, card);
    return card;
  }

  return null;
}

function applyMetricLinksToHtml(html, metrics) {
  if (!metrics || !metrics.length) return { html, count: 0 };

  const aliasMap = new Map();
  for (const m of metrics) {
    for (const a of m.aliases || []) {
      const clean = String(a).trim();
      if (clean && !aliasMap.has(clean)) aliasMap.set(clean, m);
    }
  }
  const aliases = [...aliasMap.keys()].sort((a, b) => b.length - a.length);
  if (!aliases.length) return { html, count: 0 };

  // Match English/ASCII acronyms on word boundaries and Chinese terms directly
  const patParts = aliases.map((a) => {
    const esc = escapeRegex(a);
    return /^[A-Za-z0-9/_-]+$/.test(a) ? `(?<![A-Za-z0-9_])${esc}(?![A-Za-z0-9_])` : esc;
  });
  const pattern = new RegExp(`(${patParts.join("|")})`, "g");

  // Process only text outside HTML tags and outside <a> / <code> / <pre> / existing links
  const parts = html.split(/(<[^>]+>)/g);
  let skipDepth = 0;
  let count = 0;
  const out = parts.map((part) => {
    if (part.startsWith("<")) {
      if (
        /^<(code|pre|a)\b/i.test(part) ||
        /^<span\b[^>]*class="[^"]*(?:metric-link|prov-token|tag-)/i.test(part)
      ) {
        skipDepth++;
      } else if (/^<\/(code|pre|a|span)>/i.test(part) && skipDepth > 0) {
        skipDepth--;
      }
      return part;
    }
    if (skipDepth > 0 || !part.trim()) return part;
    return part.replace(pattern, (matched) => {
      const m = aliasMap.get(matched);
      if (!m) return matched;
      count++;
      return `<span class="metric-link" data-metric-id="${escapeHtml(m.id)}" title="${escapeHtml(m.name)}（${escapeHtml(m.current_value)}）— 点击展开指标查询表">${matched}</span>`;
    });
  });

  return { html: out.join(""), count };
}

/* Lightweight GFM Markdown renderer (zero external CDN dependency) */
function renderMarkdown(md, provPayload = null) {
  state.provRegistry = new Map();
  if (!md) return { html: "", provCount: 0 };
  const autoEntries = (provPayload && provPayload.auto_entries) || [];

  // Pre-extract standard Markdown footnote definitions: [^id]: explanation
  const rawLines = md.replace(/\r\n/g, "\n").split("\n");
  const lines = [];
  const fnDefs = new Map();
  for (const ln of rawLines) {
    const fm = ln.match(/^\s*\[\^([A-Za-z0-9_-]+)\]\s*[:：]\s*(.+)$/);
    if (fm) {
      const parsed = parseFootnoteDef(fm[1], fm[2]);
      fnDefs.set(fm[1], parsed);
      state.provRegistry.set(parsed.id, parsed);
    } else {
      lines.push(ln);
    }
  }

  let fnMatchedCount = 0;
  const out = [];
  let i = 0;

  function inline(text) {
    let s = escapeHtml(text);
    // Inline code
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Links
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Bold & italic
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    // Inline provenance footnotes: wrap preceding number/token[^id] as hoverable span
    s = s.replace(/([\$€£¥+-]?\d[\d,./%-]*x?|\S+)\[\^([A-Za-z0-9_-]+)\]/g, (m, tok, fid) => {
      const entry = fnDefs.get(fid);
      if (!entry) return m;
      fnMatchedCount++;
      return `<span class="prov-token prov-${escapeHtml(entry.kind)}" data-prov-id="${escapeHtml(entry.id)}" tabindex="0">${tok}</span>`;
    });
    // Provenance tags
    s = s.replace(/\[事实\]/g, '<span class="tag-fact">[事实]</span>');
    s = s.replace(/\[计算\]/g, '<span class="tag-calc">[计算]</span>');
    s = s.replace(/\[第三方\]/g, '<span class="tag-third">[第三方]</span>');
    return s;
  }

  // Highlight top STATUS line
  if (lines.length && /^\s*STATUS\s*[:：]\s*(OK|PARTIAL|BLOCKED)/i.test(lines[0])) {
    const m = lines[0].match(/STATUS\s*[:：]\s*(OK|PARTIAL|BLOCKED)/i);
    const kind = m ? m[1].toLowerCase() : "ok";
    out.push(`<div class="status-callout ${kind}">${escapeHtml(lines[0])}</div>`);
    i = 1;
  }

  const isTableSep = (s) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(s || "");
  const isTableHeaderAt = (idx) =>
    idx + 1 < lines.length && lines[idx].includes("|") && isTableSep(lines[idx + 1]);

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block
    if (/^```/.test(line.trim())) {
      const lang = line.trim().slice(3).trim();
      const codeLines = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i++;
      }
      i++; // skip closing fence
      out.push(`<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(codeLines.join("\n"))}</code></pre>`);
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^(\s*[-*_]\s*){3,}$/.test(line)) {
      out.push("<hr />");
      i++;
      continue;
    }

    // Headings
    const hm = line.match(/^(#{1,4})\s+(.*)$/);
    if (hm) {
      const lvl = hm[1].length;
      out.push(`<h${lvl}>${inline(hm[2])}</h${lvl}>`);
      i++;
      continue;
    }

    // GFM Table
    if (isTableHeaderAt(i)) {
      const parseRow = (rowStr) => {
        let trimmed = rowStr.trim();
        if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
        if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
        return trimmed.split("|").map((c) => c.trim());
      };
      const headers = parseRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        bodyRows.push(parseRow(lines[i]));
        i++;
      }
      let tbl = '<div class="table-scroll"><table><thead><tr>';
      for (const h of headers) tbl += `<th>${inline(h)}</th>`;
      tbl += "</tr></thead><tbody>";
      for (const row of bodyRows) {
        tbl += "<tr>";
        for (let c = 0; c < headers.length; c++) {
          const cellRaw = row[c] ?? "";
          tbl += `<td>${inline(cellRaw)}</td>`;
        }
        tbl += "</tr>";
      }
      tbl += "</tbody></table></div>";
      out.push(tbl);
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${qLines.map(inline).join("<br />")}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*[-*•]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${inline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Paragraph
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s|```|\s*[-*•]\s+|\s*\d+\.\s+|\s*>)/.test(lines[i]) &&
      !(pLines.length > 0 && isTableHeaderAt(i))
    ) {
      pLines.push(lines[i]);
      i++;
    }
    out.push(`<p>${pLines.map(inline).join("<br />")}</p>`);
  }

  const rawHtml = out.join("\n");
  const metrics = (state.metricsLedger && state.metricsLedger.metrics) || [];
  const linked = applyMetricLinksToHtml(rawHtml, metrics);
  return { html: linked.html, provCount: fnMatchedCount + linked.count };
}

function formatTime(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return "";
  }
}

/* Load metadata & runs */
async function init() {
  state.meta = await api("/api/meta");
  updateSettingsIndicator(state.meta.settings);
  await loadRuns();
  if (state.runs.length > 0) {
    await selectRun(state.runs[0].run_id);
  }
}

function updateSettingsIndicator(settings) {
  const dot = $("#llm-status-dot");
  if (settings && settings.llm_api_key_configured) {
    dot.className = "dot dot-ok";
    dot.title = `已配置模型: ${settings.llm_model}`;
  } else {
    dot.className = "dot dot-warn";
    dot.title = "尚未配置 LLM_API_KEY";
  }
}

async function loadRuns() {
  const data = await api("/api/runs");
  state.runs = data.runs || [];
  renderRunsList();
}

function renderRunsList() {
  const container = $("#runs-list");
  if (!state.runs.length) {
    container.innerHTML = '<div class="empty-hint">暂无分析任务</div>';
    return;
  }
  container.innerHTML = state.runs
    .map((r) => {
      const active = r.run_id === state.currentRunId ? "active" : "";
      const pInfo = PIPELINE_STATUS_LABELS[r.pipeline_status] || PIPELINE_STATUS_LABELS.idle;
      return `
        <div class="run-item ${active}" data-run-id="${escapeHtml(r.run_id)}">
          <div class="run-item-top">
            <span class="run-ticker">${escapeHtml(r.ticker)}</span>
            <button class="run-del-btn" data-del-run="${escapeHtml(r.run_id)}" title="删除任务">&times;</button>
          </div>
          <div class="run-company">${escapeHtml(r.company)}</div>
          <div class="run-meta">
            <span class="badge ${pInfo.cls}">${pInfo.text}</span>
            <span>${escapeHtml((r.updated_at || "").slice(5, 16).replace("T", " "))}</span>
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".run-item").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (e.target.closest(".run-del-btn")) return;
      selectRun(el.dataset.runId);
    });
  });

  container.querySelectorAll(".run-del-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const id = btn.dataset.delRun;
      if (!confirm(`确定删除分析任务 ${id} 吗？\n\n注：仅删除本次分析报告与运行记录，本地公司资料库（已下载的 SEC 财报与核验快照）仍会保留。`)) return;
      await api(`/api/runs/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (state.currentRunId === id) {
        state.currentRunId = null;
        state.currentRun = null;
        closeEventStream();
        $("#workspace").classList.add("hidden");
        $("#empty-state").classList.remove("hidden");
      }
      await loadRuns();
      showToast("任务已删除");
    });
  });
}

async function selectRun(runId) {
  if (state.dirty && !confirm("当前文件有未保存的修改，确认切换任务吗？")) return;
  state.dirty = false;
  state.drawerHistory = [];
  state.activeScenario = "基准";
  closeMetricDrawer();
  state.currentRunId = runId;
  await refreshCurrentRun();
  connectEventStream(runId);
  renderRunsList();
}

async function refreshCurrentRun() {
  if (!state.currentRunId) return;
  const data = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}`);
  state.currentRun = data.run;
  state.currentRun.is_running = data.is_running;
  state.artifacts = data.artifacts || [];
  state.modelOutput = data.model_output || "";

  // Load deterministic financial metrics ledger for this run
  try {
    const ledger = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/metrics`);
    state.metricsLedger = ledger;
    state.metricsById = new Map((ledger.metrics || []).map((m) => [m.id, m]));
  } catch {
    state.metricsLedger = null;
    state.metricsById = new Map();
  }

  $("#empty-state").classList.add("hidden");
  $("#workspace").classList.remove("hidden");

  renderHeader();
  renderStepper();
  renderCheckpoints();
  renderArtifactTabs();
  renderRecentLogs(data.recent_events || []);

  // Auto-select latest existing artifact on initial open if current does not exist
  const curMeta = state.artifacts.find((a) => a.filename === state.currentArtifact);
  if (!curMeta || !curMeta.exists) {
    const latestExisting = [...state.artifacts].reverse().find((a) => a.exists);
    if (latestExisting) state.currentArtifact = latestExisting.filename;
  }
  await loadArtifact(state.currentArtifact);
}

function renderHeader() {
  const r = state.currentRun;
  $("#ws-title").textContent = `${r.company} (${r.ticker})`;
  $("#ws-run-id").textContent = r.run_id;

  const pInfo = PIPELINE_STATUS_LABELS[r.pipeline_status] || PIPELINE_STATUS_LABELS.idle;
  const badge = $("#ws-pipeline-badge");
  badge.textContent = pInfo.text;
  badge.className = `badge ${pInfo.cls}`;

  const primaryBtn = $("#btn-primary-action");
  const cancelBtn = $("#btn-cancel-run");
  const modeSel = $("#ws-data-mode");
  if (modeSel) {
    modeSel.value = r.data_mode || "local_raw";
    modeSel.disabled = Boolean(r.is_running || r.pipeline_status === "running");
  }

  if (r.is_running || r.pipeline_status === "running") {
    primaryBtn.classList.add("hidden");
    cancelBtn.classList.remove("hidden");
  } else {
    primaryBtn.classList.remove("hidden");
    cancelBtn.classList.add("hidden");
    if (r.pipeline_status === "awaiting_checkpoint_1") {
      primaryBtn.textContent = "确认数据，运行阶段 2";
      primaryBtn.dataset.action = "phase_2";
    } else if (r.pipeline_status === "awaiting_checkpoint_2") {
      primaryBtn.textContent = "确认参数，运行阶段 3 → 4";
      primaryBtn.dataset.action = "phase_3";
    } else if (r.pipeline_status === "error" && r.current_stage) {
      const lbl = (state.meta.stages[r.current_stage] || {}).label || r.current_stage;
      if (r.current_stage === "3") {
        primaryBtn.textContent = "重试阶段 3 → 4";
        primaryBtn.dataset.action = "phase_3";
      } else {
        primaryBtn.textContent = `重试阶段 ${lbl}`;
        primaryBtn.dataset.action = `retry:${r.current_stage}`;
      }
    } else if (r.pipeline_status === "completed") {
      primaryBtn.textContent = "下载 04_report.md";
      primaryBtn.dataset.action = "download_report";
    } else {
      const dm = r.data_mode || "local_raw";
      if (dm === "fast_reuse") {
        primaryBtn.textContent = "⚡ 模式 A 极速复用（至检查点 1）";
      } else if (dm === "force_online") {
        primaryBtn.textContent = "运行 1A → 1D（模式 C 强制联网）";
      } else {
        primaryBtn.textContent = "运行 1A → 1D（至检查点 1）";
      }
      primaryBtn.dataset.action = "phase_1";
    }
  }

  const alertBar = $("#global-alert");
  if (r.error_message) {
    alertBar.textContent = r.error_message;
    alertBar.className = `alert-bar ${r.pipeline_status === "blocked" ? "warn" : "error"}`;
  } else {
    alertBar.className = "alert-bar hidden";
  }
}

function renderStepper() {
  const el = $("#pipeline-stepper");
  const r = state.currentRun;
  const order = state.meta.stage_order;
  const stagesMeta = state.meta.stages;
  const html = [];

  for (const sid of order) {
    const sm = stagesMeta[sid];
    const st = r.stages[sid] || { status: "pending" };
    const isSelected = ARTIFACT_TO_STAGE[state.currentArtifact] === sid;
    let statusBadge = "";
    if (st.status === "running") {
      statusBadge = '<span class="badge badge-running">运行中</span>';
    } else if (st.artifact_status === "OK") {
      statusBadge = '<span class="badge badge-ok">OK</span>';
    } else if (st.artifact_status === "PARTIAL") {
      statusBadge = '<span class="badge badge-partial">PARTIAL</span>';
    } else if (st.artifact_status === "BLOCKED") {
      statusBadge = '<span class="badge badge-blocked">BLOCKED</span>';
    } else if (st.status === "error") {
      statusBadge = '<span class="badge badge-error">错误</span>';
    }

    html.push(`
      <div class="step-card ${st.status} ${isSelected ? "active" : ""}" data-stage="${sid}" title="${escapeHtml(sm.description)}">
        <span class="step-code">${escapeHtml(sm.label)}</span>
        <span class="step-title">${escapeHtml(sm.title)}</span>
        ${statusBadge}
      </div>
    `);

    if (sm.checkpoint_after === "checkpoint_1") {
      const waitCls = r.pipeline_status === "awaiting_checkpoint_1" ? "waiting" : "";
      html.push(`<div class="step-cp ${waitCls}">◆ 检查点 1</div>`);
    } else if (sm.checkpoint_after === "checkpoint_2") {
      const waitCls = r.pipeline_status === "awaiting_checkpoint_2" ? "waiting" : "";
      html.push(`<div class="step-cp ${waitCls}">◆ 检查点 2</div>`);
    } else if (sid !== "4") {
      html.push('<span class="arrow">→</span>');
    }
  }

  el.innerHTML = html.join("");
  el.querySelectorAll(".step-card").forEach((card) => {
    card.addEventListener("click", () => {
      const targetArt = STAGE_PRIMARY_ARTIFACT[card.dataset.stage];
      if (targetArt) loadArtifact(targetArt);
    });
  });
}

function renderCheckpoints() {
  const r = state.currentRun;
  const cp1 = $("#cp1-banner");
  const cp2 = $("#cp2-banner");

  const showCp1 = r.pipeline_status === "awaiting_checkpoint_1";
  const showCp2 = r.pipeline_status === "awaiting_checkpoint_2";
  cp1.classList.toggle("hidden", !showCp1);
  cp2.classList.toggle("hidden", !showCp2);

  if (showCp2) {
    const cfg = r.stage3_config || {};
    $("#s3-target-return").value = cfg.target_return_pct ?? 10;
    $("#s3-margin-safety").value = cfg.margin_of_safety_pct ?? 30;
    $("#s3-overrides").value = cfg.company_overrides || "";
  }
}

function renderArtifactTabs() {
  const el = $("#artifact-tabs");
  el.innerHTML = state.artifacts
    .map((a) => {
      const active = a.filename === state.currentArtifact ? "active" : "";
      let dotCls = "";
      if (a.status === "OK") dotCls = "ok";
      else if (a.status === "PARTIAL") dotCls = "partial";
      else if (a.status === "BLOCKED") dotCls = "blocked";
      else if (a.exists) dotCls = "exists";
      const lock = a.isolated_from_1c_2 ? " 🔒" : "";
      return `
        <button class="art-tab ${active}" data-file="${escapeHtml(a.filename)}" type="button">
          <span class="art-dot ${dotCls}"></span>
          <span>${escapeHtml(a.filename)}${lock}</span>
        </button>
      `;
    })
    .join("");

  el.querySelectorAll(".art-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      if (state.dirty && !confirm("当前文件有未保存的修改，确认切换吗？")) return;
      state.dirty = false;
      loadArtifact(tab.dataset.file);
    });
  });
}

async function loadArtifact(filename) {
  state.currentArtifact = filename;
  renderArtifactTabs();
  renderStepper();

  const meta = state.artifacts.find((a) => a.filename === filename) || { exists: false };
  $("#current-artifact-name").textContent = filename;
  $("#current-artifact-isolation").classList.toggle("hidden", !meta.isolated_from_1c_2);

  const stEl = $("#current-artifact-status");
  if (!meta.exists) {
    stEl.textContent = "未生成";
    stEl.className = "badge badge-muted";
  } else if (meta.status === "OK") {
    stEl.textContent = "STATUS: OK";
    stEl.className = "badge badge-ok";
  } else if (meta.status === "PARTIAL") {
    stEl.textContent = `STATUS: PARTIAL${meta.reason ? " · " + meta.reason.slice(0, 32) : ""}`;
    stEl.className = "badge badge-partial";
  } else if (meta.status === "BLOCKED") {
    stEl.textContent = `STATUS: BLOCKED${meta.reason ? " · " + meta.reason.slice(0, 32) : ""}`;
    stEl.className = "badge badge-blocked";
  } else {
    stEl.textContent = `${meta.size} bytes`;
    stEl.className = "badge badge-muted";
  }

  const stageId = ARTIFACT_TO_STAGE[filename];
  $("#btn-rerun-stage").textContent = `重跑阶段 ${state.meta.stages[stageId].label}`;
  $("#btn-rerun-stage").disabled = Boolean(state.currentRun.is_running);

  $("#btn-run-model").classList.toggle("hidden", !(filename === "03_model.py" && meta.exists));
  $("#btn-download-artifact").disabled = !meta.exists;

  if (filename === "03_model.py" && state.modelOutput) {
    $("#model-output-pre").textContent = state.modelOutput;
    $("#model-output-panel").classList.remove("hidden");
  } else {
    $("#model-output-panel").classList.add("hidden");
  }

  if (!meta.exists) {
    state.artifactContent = "";
    setViewMode("preview");
    $("#artifact-preview").innerHTML = `
      <div class="placeholder-box">
        <p><strong>${escapeHtml(filename)}</strong> 尚未生成。</p>
        <p class="muted">点击顶部主按钮按流程推进，或点击右上角「重跑阶段 ${escapeHtml(state.meta.stages[stageId].label)}」单独运行该阶段；也可以切到「编辑」模式手动粘贴内容。</p>
      </div>
    `;
    $("#artifact-editor").value = "";
    return;
  }

  const data = await api(
    `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/${encodeURIComponent(filename)}`
  );
  state.artifactContent = data.content || "";
  state.artifactProvenance = data.provenance || null;
  $("#artifact-editor").value = state.artifactContent;
  renderArtifactBody();
}

function renderArtifactBody() {
  const preview = $("#artifact-preview");
  const provBadge = $("#provenance-count-badge");
  hideProvenancePopover(true);
  if (state.currentArtifact.endsWith(".py")) {
    preview.innerHTML = `<pre><code>${escapeHtml(state.artifactContent)}</code></pre>`;
    provBadge.classList.add("hidden");
  } else {
    const rendered = renderMarkdown(state.artifactContent, state.artifactProvenance);
    preview.innerHTML = rendered.html;
    if (rendered.provCount > 0) {
      provBadge.textContent = `📖 已关联 ${rendered.provCount} 处金融指标 · 点击展开查询表`;
      provBadge.classList.remove("hidden");
    } else {
      provBadge.classList.add("hidden");
    }
  }
}

/* Right Slide-Over Metric Lookup & Interactive DAG Drawer */
function metricNodeClass(m) {
  if (!m) return "";
  const nt = m.node_type || "derived";
  return `nt-${nt}${nt === "derived" && m.depends_on_assumption ? " dep-assumption" : ""}`;
}

function scenarioClassKey(sc) {
  if (sc === "悲观") return "sc-bear";
  if (sc === "乐观") return "sc-bull";
  return "sc-base";
}

function metricValueInScenario(m, sc) {
  if (!m) return "";
  const sv = m.scenario_values || {};
  return sv[sc] || m.current_value || "";
}

function renderKatexBox(tex, fallbackText, extraCls = "", enableSymLinks = false) {
  const cleanTex = String(tex || "").trim();
  if (cleanTex && typeof window !== "undefined" && window.katex) {
    try {
      const opts = {
        displayMode: true,
        throwOnError: false,
        strict: false,
      };
      if (enableSymLinks) {
        opts.trust = (ctx) => ctx.command === "\\htmlData" || ctx.command === "\\htmlClass";
      }
      const rendered = window.katex.renderToString(cleanTex, opts);
      return `<div class="katex-box ${extraCls}">${rendered}</div>`;
    } catch {
      /* fallback to plain mono box */
    }
  }
  return `<div class="metric-box mono-box">${escapeHtml(fallbackText || "")}</div>`;
}

function renderInlineKatexSym(tex) {
  const cleanTex = String(tex || "").trim();
  if (!cleanTex) return "";
  if (typeof window !== "undefined" && window.katex) {
    try {
      return window.katex.renderToString(cleanTex, {
        displayMode: false,
        throwOnError: false,
        strict: false,
      });
    } catch {
      /* fallback */
    }
  }
  return escapeHtml(cleanTex);
}

function metricTypePillsHtml(m) {
  const nt = m.node_type || "derived";
  if (nt === "fact") return '<span class="nt-pill fact">🟦 事实底座</span>';
  if (nt === "assumption") return '<span class="nt-pill assumption">🟧 主观假设</span>';
  if (m.depends_on_assumption) {
    const cnt = (m.assumption_ancestors || []).length;
    return `<span class="nt-pill derived">🟩 计算合成</span><span class="nt-pill dep-assump">🟠 递归依赖 ${cnt} 项假设</span>`;
  }
  return '<span class="nt-pill derived">🟩 纯事实计算</span>';
}

function setDrawerTab(tab, focusId = null) {
  state.drawerTab = tab;
  const drawer = $("#metric-drawer");
  if (drawer) drawer.classList.toggle("wide", tab === "dag");
  document.querySelectorAll("[data-drawer-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.drawerTab === tab);
  });
  if (tab === "dag") {
    renderMetricDag(focusId || state.drawerHistory[state.drawerHistory.length - 1] || null);
  } else if (tab === "directory") {
    renderMetricDirectory("");
  } else {
    const targetId =
      focusId ||
      state.drawerHistory[state.drawerHistory.length - 1] ||
      (state.metricsById.has("buy_cap") ? "buy_cap" : (state.metricsLedger?.metrics?.[0]?.id || null));
    if (targetId && state.metricsById.has(targetId)) {
      if (!state.drawerHistory.length) state.drawerHistory = [targetId];
      renderMetricDetail(targetId);
    } else {
      renderMetricDirectory("");
    }
  }
}

function openMetricDrawer(metricId = null) {
  const drawer = $("#metric-drawer");
  const backdrop = $("#metric-drawer-backdrop");
  const tickerBadge = $("#drawer-ticker-badge");
  if (state.metricsLedger) {
    tickerBadge.textContent = state.metricsLedger.ticker || "";
  }
  drawer.classList.remove("hidden");
  backdrop.classList.remove("hidden");
  if (metricId && state.metricsById.has(metricId)) {
    state.drawerHistory = [metricId];
    setDrawerTab("detail", metricId);
  } else {
    setDrawerTab("dag", state.drawerHistory[state.drawerHistory.length - 1] || null);
  }
}

function navigateMetricDetail(metricId) {
  if (!metricId || !state.metricsById.has(metricId)) return;
  const idx = state.drawerHistory.indexOf(metricId);
  if (idx >= 0) {
    state.drawerHistory = state.drawerHistory.slice(0, idx + 1);
  } else {
    state.drawerHistory.push(metricId);
    if (state.drawerHistory.length > 10) state.drawerHistory = state.drawerHistory.slice(-10);
  }
  setDrawerTab("detail", metricId);
  const body = $("#drawer-body");
  if (body) body.scrollTop = 0;
}

function closeMetricDrawer() {
  $("#metric-drawer").classList.add("hidden");
  $("#metric-drawer-backdrop").classList.add("hidden");
}

function renderMetricDetail(metricId) {
  const m = state.metricsById.get(metricId);
  if (!m) {
    renderMetricDirectory("");
    return;
  }
  const body = $("#drawer-body");
  const sc = state.activeScenario || "基准";
  const scCls = scenarioClassKey(sc);
  const scVal = metricValueInScenario(m, sc);
  const scCalc = (m.scenario_calculations && m.scenario_calculations[sc]) || {
    latex: "",
    text: m.calculation || "",
    delta_vs_base: "",
  };
  const hasMultiScen =
    Boolean(m.changed_in_scenario && (m.changed_in_scenario["悲观"] || m.changed_in_scenario["乐观"])) ||
    (m.scenarios && Object.keys(m.scenarios).length > 0);

  // 1. Breadcrumb trail
  const crumbs = state.drawerHistory.filter((id) => state.metricsById.has(id));
  if (!crumbs.length || crumbs[crumbs.length - 1] !== metricId) crumbs.push(metricId);
  const crumbItemsHtml = crumbs
    .map((cid, idx) => {
      const cm = state.metricsById.get(cid);
      const lbl = cm ? cm.short_name || cm.name : cid;
      if (idx === crumbs.length - 1) {
        return `<span class="metric-crumb-cur">${escapeHtml(lbl)}</span>`;
      }
      return `<button class="metric-crumb-btn" data-crumb-id="${escapeHtml(cid)}" type="button">${escapeHtml(lbl)}</button><span class="metric-crumb-sep">›</span>`;
    })
    .join("");

  const backBtnHtml =
    crumbs.length > 1
      ? `<button id="btn-metric-back" class="btn btn-ghost btn-xs" type="button">← 上一步</button>`
      : "";

  const breadcrumbHtml = `
    <div class="metric-breadcrumb-bar">
      <div class="metric-breadcrumbs">${backBtnHtml}${crumbItemsHtml}</div>
      <button id="btn-locate-in-dag" class="btn btn-ghost btn-xs" type="button" title="在计算链全景图中高亮此节点">🕸️ 全景定位</button>
    </div>
  `;

  // 2. Interactive 3-Scenario Tabs (Way A: switch active scenario cleanly)
  let scenTabsHtml = "";
  if (hasMultiScen) {
    const tabBtns = ["悲观", "基准", "乐观"]
      .map((sk) => {
        const kCls = scenarioClassKey(sk);
        const active = sk === sc ? " active" : "";
        const valDisplay = (m.scenarios && m.scenarios[sk]) || metricValueInScenario(m, sk);
        return `
          <button class="metric-scen-tab ${kCls}${active}" data-select-scenario="${sk}" type="button">
            <div class="metric-scen-k">${sk}情景${sk === sc ? " ●" : ""}</div>
            <div class="metric-scen-v">${escapeHtml(valDisplay)}</div>
          </button>
        `;
      })
      .join("");
    scenTabsHtml = `
      <div class="metric-section">
        <div class="metric-section-label">切换情景（点击切换下方 LaTeX 推导与变动来源）</div>
        <div class="metric-scen-tabs">${tabBtns}</div>
      </div>
    `;
  }

  // 3. Scenario Diff Panel (when viewing 悲观 or 乐观: explicitly list what changed vs 基准)
  let scenDiffHtml = "";
  if (sc !== "基准") {
    const diffInfo = (m.scenario_diffs && m.scenario_diffs[sc]) || {
      direct: [],
      assumptions: [],
      unchanged_direct: [],
    };
    const isSelfChanged = Boolean(m.changed_in_scenario && m.changed_in_scenario[sc]);

    if (m.node_type === "assumption") {
      const bVal = metricValueInScenario(m, "基准");
      scenDiffHtml = `
        <div class="sc-diff-panel ${scCls}">
          <div class="sc-diff-head">${sc}情景相对基准的假设调整</div>
          <div class="sc-diff-list">
            <div class="sc-diff-row" style="cursor:default;">
              <span class="sc-diff-name">${escapeHtml(m.short_name || m.name)}（底层主观假设）</span>
              <span class="sc-diff-vals">
                <span class="sc-diff-base">${escapeHtml(bVal)}</span>
                <span class="sc-diff-arrow">→</span>
                <span class="sc-diff-new">${escapeHtml(scVal)}</span>
              </span>
            </div>
          </div>
          ${!isSelfChanged ? '<div class="sc-diff-unchanged">该假设在当前情景与基准一致，未作调整。</div>' : ""}
        </div>
      `;
    } else if (m.node_type === "derived") {
      const directHtml = diffInfo.direct.length
        ? `
          <div>
            <div class="sc-diff-sub">直接上游指标变动（${diffInfo.direct.length} 项）</div>
            <div class="sc-diff-list">
              ${diffInfo.direct
                .map(
                  (d) => `
                <button class="sc-diff-row" data-jump-metric="${escapeHtml(d.id)}" type="button">
                  <span class="sc-diff-name">${escapeHtml(d.short_name)}</span>
                  <span class="sc-diff-vals">
                    <span class="sc-diff-base">${escapeHtml(d.base_val)}</span>
                    <span class="sc-diff-arrow">→</span>
                    <span class="sc-diff-new">${escapeHtml(d.sc_val)}</span>
                  </span>
                </button>`
                )
                .join("")}
            </div>
          </div>
        `
        : "";

      const assumpHtml = diffInfo.assumptions.length
        ? `
          <div>
            <div class="sc-diff-sub">追根溯源：底层主观假设变动（${diffInfo.assumptions.length} 项 · 点击直达）</div>
            <div class="sc-diff-list">
              ${diffInfo.assumptions
                .map(
                  (d) => `
                <button class="sc-diff-row" data-jump-metric="${escapeHtml(d.id)}" type="button">
                  <span class="sc-diff-name">🟧 ${escapeHtml(d.short_name)}</span>
                  <span class="sc-diff-vals">
                    <span class="sc-diff-base">${escapeHtml(d.base_val)}</span>
                    <span class="sc-diff-arrow">→</span>
                    <span class="sc-diff-new">${escapeHtml(d.sc_val)}</span>
                  </span>
                </button>`
                )
                .join("")}
            </div>
          </div>
        `
        : "";

      const unchangedHtml = diffInfo.unchanged_direct.length
        ? `<div class="sc-diff-unchanged">未变动的直接上游：${escapeHtml(diffInfo.unchanged_direct.join("、"))}</div>`
        : "";

      const emptyNote =
        !directHtml && !assumpHtml
          ? `<div class="sc-diff-unchanged">该指标的所有上游在「${sc}」与「基准」情景下均保持一致。</div>`
          : "";

      scenDiffHtml = `
        <div class="sc-diff-panel ${scCls}">
          <div class="sc-diff-head">🔍 为什么「${sc}」不同于「基准」？（变动指标清单）</div>
          ${directHtml}
          ${assumpHtml}
          ${emptyNote}
          ${unchangedHtml}
        </div>
      `;
    }
  }

  // 4. Upstream Inputs & Iterative Couplings (showing values in active scenario)
  const allUpstream = [
    ...(m.inputs || []).map((r) => ({ ...r, coupling: false })),
    ...(m.couplings || []).map((r) => ({ ...r, coupling: true })),
  ].filter((r) => state.metricsById.has(r.id));

  let upstreamHtml = "";
  if (allUpstream.length) {
    const cards = allUpstream
      .map((r) => {
        const pm = state.metricsById.get(r.id);
        const cls = `${metricNodeClass(pm)}${r.coupling ? " coupling" : ""}`;
        const pVal = metricValueInScenario(pm, sc);
        const pChanged = sc !== "基准" && pm.changed_in_scenario && pm.changed_in_scenario[sc];
        const chgTag = pChanged
          ? `<span class="dag-chg-tag ${sc === "悲观" ? "bear" : "bull"}">Δ变动</span>`
          : "";
        const roleTag = r.coupling ? `虚线迭代耦合 · ${r.role || "反馈"}` : (r.role || "上游输入");
        const symTex = r.symbol_latex || pm.symbol_latex || "";
        const symBadgeHtml = symTex
          ? `<span class="dag-io-sym" title="对应上方公式中的符号">${renderInlineKatexSym(symTex)}</span>`
          : "";
        return `
          <button class="dag-io-card ${cls}" data-jump-metric="${escapeHtml(pm.id)}" type="button">
            <div class="dag-io-left-wrap">
              ${symBadgeHtml}
              <div class="dag-io-left">
                <span class="dag-io-role">${escapeHtml(roleTag)}</span>
                <span class="dag-io-name">${escapeHtml(pm.short_name || pm.name)}</span>
              </div>
            </div>
            <div class="dag-io-right">
              ${chgTag}
              <span class="dag-io-val">${escapeHtml(pVal)}</span>
              <span class="dag-io-arrow">→</span>
            </div>
          </button>
        `;
      })
      .join("");
    upstreamHtml = `
      <div class="metric-section">
        <div class="metric-section-label">由以下指标算出（${sc}情景上游 · 点击继续下钻）</div>
        <div class="dag-io-list">${cards}</div>
      </div>
    `;
  }

  // 5. Recursive Assumption Ancestors Warning Box
  let assumpWarnHtml = "";
  if (m.node_type === "derived" && m.depends_on_assumption && (m.assumption_ancestors || []).length) {
    const chips = m.assumption_ancestors
      .map((aid) => state.metricsById.get(aid))
      .filter(Boolean)
      .map(
        (am) =>
          `<button class="dag-chip nt-assumption" data-jump-metric="${escapeHtml(am.id)}" type="button">${escapeHtml(am.short_name || am.name)} · ${escapeHtml(metricValueInScenario(am, sc))}</button>`
      )
      .join("");
    assumpWarnHtml = `
      <div class="assump-warn-box">
        <div class="assump-warn-title">🟠 递归依赖的主观假设（共 ${m.assumption_ancestors.length} 项，橙框标识 · 点击直达）</div>
        <div class="dag-chip-row">${chips}</div>
      </div>
    `;
  }

  // 6. Option C Nested Detail Table (B0 segments / Normalization / Bridge)
  let detailTableHtml = "";
  const dt = m.detail_table;
  if (dt && dt.headers && dt.rows && dt.rows.length) {
    detailTableHtml = `
      <div class="metric-section">
        <div class="metric-section-label">下钻明细 · ${escapeHtml(dt.title || "明细表")}（${escapeHtml(dt.source || "")}）</div>
        <div class="metric-detail-tbl-wrap">
          <table class="metric-detail-tbl">
            <thead><tr>${dt.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>
            <tbody>
              ${dt.rows.map((row) => `<tr>${row.map((c) => `<td>${escapeHtml(c)}</td>`).join("")}</tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  // 7. Timeline & Rationale
  let timelineHtml = "";
  if (m.timeline && m.timeline.length) {
    timelineHtml = `
      <div class="metric-section">
        <div class="metric-section-label">时间演变路径</div>
        <table class="metric-timeline-tbl">
          <thead><tr><th>阶段</th><th>数值</th><th>说明</th></tr></thead>
          <tbody>
            ${m.timeline.map((t) => `<tr><td>${escapeHtml(t.stage)}</td><td class="mono">${escapeHtml(t.value)}</td><td>${escapeHtml(t.note || "")}</td></tr>`).join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  let ratHtml = "";
  if (m.rationale) {
    ratHtml = `
      <div class="metric-section">
        <div class="metric-section-label">阶段 2 推导依据</div>
        <div class="metric-box">${escapeHtml(m.rationale)}</div>
      </div>
    `;
  }

  // 8. Downstream Outputs
  const outs = (m.outputs || []).filter((r) => state.metricsById.has(r.id));
  let downstreamHtml = "";
  if (outs.length) {
    const outChips = outs
      .map((r) => {
        const cm = state.metricsById.get(r.id);
        return `<button class="dag-chip ${metricNodeClass(cm)}" data-jump-metric="${escapeHtml(cm.id)}" type="button">${escapeHtml(cm.short_name || cm.name)} →</button>`;
      })
      .join("");
    downstreamHtml = `
      <div class="metric-section">
        <div class="metric-section-label">参与计算了哪些指标（下游影响 · 点击顺流跳转）</div>
        <div class="dag-chip-row">${outChips}</div>
      </div>
    `;
  }

function buildArtifactJumpHtml(sourceText, fallbackKeyword) {
  const src = String(sourceText || "");
  const re = /\b((?:01a_core|01b_history|01_market|01_data|01d_audit|02_assumptions|03_valuation|03b_critique|04_report)\.md)(?:\s*§\s*([A-Za-z0-9.]+))?/g;
  const seen = new Set();
  const chips = [];
  let m;
  while ((m = re.exec(src)) !== null) {
    const file = m[1];
    const sec = m[2] || "";
    const key = `${file}#${sec}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const label = sec ? `${file} §${sec}` : file;
    chips.push(
      `<button type="button" class="artifact-jump-btn" data-jump-file="${escapeHtml(file)}" data-jump-sec="${escapeHtml(sec)}" data-jump-kw="${escapeHtml(fallbackKeyword || "")}" title="点击切换并在左侧定位到 ${escapeHtml(label)}">📍 定位 ${escapeHtml(label)}</button>`
    );
  }
  return chips.length ? `<div class="artifact-jump-row">${chips.join("")}</div>` : "";
}

async function jumpToArtifactSection(filename, sectionRef, fallbackKeyword) {
  const exists = state.artifacts.some((a) => a.filename === filename && a.exists);
  if (!exists) {
    showToast(`文件 ${filename} 尚未生成`, 2600);
    return;
  }
  closeMetricDrawer();
  const previewBtn = $("#btn-mode-preview");
  if (previewBtn && !previewBtn.classList.contains("active")) {
    previewBtn.click();
  }
  if (state.currentArtifact !== filename) {
    await loadArtifact(filename);
  }
  const container = $("#artifact-preview");
  if (!container) return;

  let targetEl = null;
  if (sectionRef) {
    const secEsc = sectionRef.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const headingRe = new RegExp(`^\\s*(?:第\\s*)?${secEsc}(?:[\\.\\s、：:章篇节]|$)`, "i");
    const headings = Array.from(container.querySelectorAll("h1, h2, h3, h4"));
    targetEl = headings.find((h) => headingRe.test((h.textContent || "").trim())) || null;
  }
  if (!targetEl && fallbackKeyword) {
    const kws = fallbackKeyword
      .replace(/[（()）]/g, " ")
      .split(/\s+/)
      .filter((k) => k.length >= 2);
    if (kws.length) {
      const blocks = Array.from(container.querySelectorAll("h2, h3, h4, tr, p, li"));
      targetEl = blocks.find((el) => kws.some((kw) => (el.textContent || "").includes(kw))) || null;
    }
  }
  if (!targetEl) {
    targetEl = container.firstElementChild;
  }
  if (targetEl) {
    targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
    targetEl.classList.remove("artifact-jump-highlight");
    void targetEl.offsetWidth;
    targetEl.classList.add("artifact-jump-highlight");
    setTimeout(() => targetEl.classList.remove("artifact-jump-highlight"), 2800);
    showToast(`已定位到 ${filename}${sectionRef ? " §" + sectionRef : ""}`, 2200);
  }
}

  const linkHtml = m.url
    ? ` · <a class="prov-pop-link" href="${escapeHtml(m.url)}" target="_blank" rel="noopener noreferrer">打开原始来源 ↗</a>`
    : "";
  const artifactJumpsHtml = buildArtifactJumpHtml(`${m.source || ""} ${scVal || ""}`, m.short || m.name);

  const deltaBadgeHtml =
    sc !== "基准" && scCalc.delta_vs_base
      ? `<span class="sc-delta-badge ${sc === "悲观" ? "bear" : "bull"}">${escapeHtml(scCalc.delta_vs_base)}</span>`
      : "";

  body.innerHTML = `
    ${breadcrumbHtml}
    <div class="metric-hero ${metricNodeClass(m)}">
      <div class="metric-badge-row">
        <span class="metric-card-cat">${escapeHtml(m.category)}</span>
        ${metricTypePillsHtml(m)}
      </div>
      <h3 class="metric-card-name">${escapeHtml(m.name)}</h3>
      <div>
        <span class="metric-card-val">${escapeHtml(scVal)}</span>
        ${deltaBadgeHtml}
      </div>
    </div>
    ${scenTabsHtml}
    <div class="metric-section">
      <div class="metric-section-label">计算公式${allUpstream.length ? ' <span class="muted" style="font-weight:400;">（悬停符号可双向高亮，点击符号直达对应指标）</span>' : ""}</div>
      ${renderKatexBox(m.formula_latex_linked || m.formula_latex, m.formula, "formula-linked-box", true)}
    </div>
    <div class="metric-section">
      <div class="metric-section-label">本次公司具体计算（${sc}情景）${deltaBadgeHtml}</div>
      ${renderKatexBox(scCalc.latex, scCalc.text || m.calculation, `calc-box ${scCls}`)}
    </div>
    ${scenDiffHtml}
    ${upstreamHtml}
    ${assumpWarnHtml}
    <div class="metric-section">
      <div class="metric-section-label">指标定义</div>
      <div class="metric-box">${escapeHtml(m.definition)}</div>
    </div>
    ${detailTableHtml}
    ${timelineHtml}
    ${ratHtml}
    ${downstreamHtml}
    <div class="metric-section">
      <div class="metric-section-label">数据出处</div>
      <div class="metric-box">${escapeHtml(m.source || "本次估值流水线")}${linkHtml}${artifactJumpsHtml}</div>
    </div>
  `;

  body.querySelectorAll("[data-select-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeScenario = btn.dataset.selectScenario;
      renderMetricDetail(metricId);
    });
  });
  body.querySelectorAll("[data-jump-metric]").forEach((btn) => {
    btn.addEventListener("click", () => navigateMetricDetail(btn.dataset.jumpMetric));
  });

  // Bidirectional hover highlight & click-to-jump between formula symbols and upstream cards
  const formulaSymNodes = Array.from(body.querySelectorAll(".formula-linked-box [data-sym-ids]"));
  const upstreamCardNodes = Array.from(body.querySelectorAll(".dag-io-card[data-jump-metric]"));

  function clearSymHighlights() {
    formulaSymNodes.forEach((el) => el.classList.remove("sym-active"));
    upstreamCardNodes.forEach((el) => el.classList.remove("card-sym-active"));
  }

  function highlightForMetricId(targetId) {
    clearSymHighlights();
    if (!targetId) return;
    formulaSymNodes.forEach((el) => {
      const ids = (el.dataset.symIds || "").split(",").filter(Boolean);
      if (ids.includes(targetId)) el.classList.add("sym-active");
    });
    upstreamCardNodes.forEach((el) => {
      if (el.dataset.jumpMetric === targetId) el.classList.add("card-sym-active");
    });
  }

  upstreamCardNodes.forEach((card) => {
    const midTarget = card.dataset.jumpMetric;
    card.addEventListener("mouseenter", () => highlightForMetricId(midTarget));
    card.addEventListener("mouseleave", clearSymHighlights);
  });

  formulaSymNodes.forEach((symEl) => {
    const ids = (symEl.dataset.symIds || "").split(",").filter(Boolean);
    if (!ids.length) return;
    const names = ids
      .map((id) => state.metricsById.get(id))
      .filter(Boolean)
      .map((pm) => pm.short_name || pm.name);
    if (names.length) {
      symEl.setAttribute("title", `对应指标：${names.join(" / ")}（点击下钻查看）`);
    }
    symEl.addEventListener("mouseenter", () => {
      clearSymHighlights();
      // Highlight all occurrences of the same symbol group + all mapped upstream cards
      formulaSymNodes.forEach((el) => {
        const elIds = (el.dataset.symIds || "").split(",").filter(Boolean);
        if (ids.some((id) => elIds.includes(id))) el.classList.add("sym-active");
      });
      upstreamCardNodes.forEach((card) => {
        if (ids.includes(card.dataset.jumpMetric)) card.classList.add("card-sym-active");
      });
    });
    symEl.addEventListener("mouseleave", clearSymHighlights);
    symEl.addEventListener("click", (ev) => {
      ev.stopPropagation();
      navigateMetricDetail(ids[0]);
    });
  });
  body.querySelectorAll("[data-jump-file]").forEach((btn) => {
    btn.addEventListener("click", () =>
      jumpToArtifactSection(btn.dataset.jumpFile, btn.dataset.jumpSec, btn.dataset.jumpKw)
    );
  });
  body.querySelectorAll("[data-crumb-id]").forEach((btn) => {
    btn.addEventListener("click", () => navigateMetricDetail(btn.dataset.crumbId));
  });
  const backBtn = $("#btn-metric-back");
  if (backBtn) {
    backBtn.addEventListener("click", () => {
      if (state.drawerHistory.length > 1) {
        state.drawerHistory.pop();
        setDrawerTab("detail", state.drawerHistory[state.drawerHistory.length - 1]);
      }
    });
  }
  const locateBtn = $("#btn-locate-in-dag");
  if (locateBtn) {
    locateBtn.addEventListener("click", () => setDrawerTab("dag", m.id));
  }
}

function getVisibleDagSubset(branch) {
  const allMetrics = (state.metricsLedger && state.metricsLedger.metrics) || [];
  const allEdges = (state.metricsLedger && state.metricsLedger.edges) || [];
  if (branch === "all") {
    return { metrics: allMetrics, edges: allEdges };
  }
  const rootsByBranch = {
    dcf: ["margin_of_safety", "mos_buy_price", "equity_value", "buy_cap"],
    irr: ["irr", "return_buy_price", "buy_cap"],
    aux: ["reverse_dcf", "equity_bond", "rel_pe_val", "rel_ev_ebit_val", "relative_val"],
  };
  const seeds = (rootsByBranch[branch] || []).filter((id) => state.metricsById.has(id));
  const keep = new Set(seeds);
  const queue = [...seeds];
  while (queue.length) {
    const cur = queue.shift();
    for (const e of allEdges) {
      if (e.to === cur && !keep.has(e.from)) {
        if (branch === "irr" && cur === "buy_cap" && (e.from === "margin_of_safety" || e.from === "mos_buy_price")) continue;
        if (branch === "dcf" && cur === "buy_cap" && (e.from === "irr" || e.from === "return_buy_price")) continue;
        keep.add(e.from);
        queue.push(e.from);
      }
    }
  }
  return {
    metrics: allMetrics.filter((m) => keep.has(m.id)),
    edges: allEdges.filter((e) => keep.has(e.from) && keep.has(e.to)),
  };
}

function renderMetricDag(focusId = null) {
  const body = $("#drawer-body");
  if (!state.metricsLedger || !(state.metricsLedger.metrics || []).length) {
    body.innerHTML = '<div class="empty-hint">暂无指标计算链数据</div>';
    return;
  }
  const sc = state.activeScenario || "基准";
  const { metrics, edges } = getVisibleDagSubset(state.dagBranch);
  const layerLabels = state.metricsLedger.layer_labels || [];

  // Group nodes by layer (collapse empty layers automatically)
  const byLayer = new Map();
  for (const m of metrics) {
    const l = Number(m.layer || 0);
    if (!byLayer.has(l)) byLayer.set(l, []);
    byLayer.get(l).push(m);
  }
  const sortedLayers = [...byLayer.keys()].sort((a, b) => a - b);

  const filterButtons = [
    { key: "all", label: "全部计算链" },
    { key: "dcf", label: "DCF 内在价值链" },
    { key: "irr", label: "股东回报 IRR 链" },
    { key: "aux", label: "反向与辅助校验" },
  ]
    .map(
      (b) =>
        `<button class="dag-filter-btn ${state.dagBranch === b.key ? "active" : ""}" data-dag-branch="${b.key}" type="button">${b.label}</button>`
    )
    .join("");

  const scenButtons = ["悲观", "基准", "乐观"]
    .map((sk) => {
      const kCls = scenarioClassKey(sk);
      const act = sk === sc ? " active" : "";
      return `<button class="dag-scen-btn ${kCls}${act}" data-dag-scenario="${sk}" type="button">${sk}</button>`;
    })
    .join("");

  const renderNode = (m) => {
    const valInSc = metricValueInScenario(m, sc);
    const baseVal = metricValueInScenario(m, "基准");
    const isChanged = sc !== "基准" && Boolean(m.changed_in_scenario && m.changed_in_scenario[sc]);
    const chgCls = isChanged ? (sc === "悲观" ? " sc-changed-bear" : " sc-changed-bull") : "";
    const isCur = focusId && m.id === focusId ? " dag-current" : "";
    const assumpTag =
      m.node_type === "derived" && m.depends_on_assumption
        ? `<span class="dag-assump-tag">含${(m.assumption_ancestors || []).length}假设</span>`
        : "";
    const chgTag = isChanged
      ? `<span class="dag-chg-tag ${sc === "悲观" ? "bear" : "bull"}">Δ变动</span>`
      : "";
    const detTag = m.detail_table ? '<span class="dag-detail-tag">▾明细</span>' : "";
    const metaRow = assumpTag || chgTag || detTag ? `<div class="dag-node-meta">${assumpTag}${chgTag}${detTag}</div>` : "";
    const tipDiff = isChanged ? `（基准 ${baseVal} → ${sc} ${valInSc}）` : `（${valInSc}）`;
    return `
      <button class="dag-node ${metricNodeClass(m)}${chgCls}${isCur}" data-dag-node="${escapeHtml(m.id)}" type="button" title="${escapeHtml(m.name)}${escapeHtml(tipDiff)} — 悬停看上下游血缘，点击查看计算详情">
        <span class="dag-node-name">${escapeHtml(m.short_name || m.name)}</span>
        <span class="dag-node-val">${escapeHtml(valInSc)}</span>
        ${metaRow}
      </button>
    `;
  };

  const colsHtml = sortedLayers
    .map((layerIdx) => {
      const items = byLayer.get(layerIdx) || [];
      let nodesHtml = "";
      if (layerIdx === 0) {
        const facts = items.filter((m) => m.node_type === "fact");
        const assumps = items.filter((m) => m.node_type === "assumption");
        nodesHtml = facts.map(renderNode).join("");
        if (assumps.length) {
          nodesHtml += `<div class="dag-sub-divider">主观假设 (${assumps.length})</div>` + assumps.map(renderNode).join("");
        }
      } else {
        nodesHtml = items.map(renderNode).join("");
      }
      const colTitle = layerLabels[layerIdx] || `Layer ${layerIdx}`;
      return `
        <div class="dag-col" data-dag-layer="${layerIdx}">
          <div class="dag-col-head">${escapeHtml(colTitle)}</div>
          ${nodesHtml}
        </div>
      `;
    })
    .join("");

  body.innerHTML = `
    <div class="dag-toolbar">
      <div class="dag-filter-group">${filterButtons}</div>
      <div class="dag-scen-seg" role="group" aria-label="切换情景">${scenButtons}</div>
      <div class="dag-legend">
        <span class="dag-legend-item"><i class="dag-swatch fact"></i>事实底座</span>
        <span class="dag-legend-item"><i class="dag-swatch assumption"></i>主观假设</span>
        <span class="dag-legend-item"><i class="dag-swatch derived-pure"></i>纯事实计算</span>
        <span class="dag-legend-item"><i class="dag-swatch derived-assump"></i>含假设依赖(递归橙框)</span>
        ${sc !== "基准" ? `<span class="dag-legend-item"><span class="dag-chg-tag ${sc === "悲观" ? "bear" : "bull"}">Δ变动</span>相对基准变化</span>` : ""}
      </div>
    </div>
    <div id="dag-viewport" class="dag-viewport">
      <div id="dag-canvas" class="dag-canvas">
        <svg id="dag-svg" class="dag-svg"></svg>
        ${colsHtml}
      </div>
    </div>
  `;

  // Bind branch filters & global scenario toggle
  body.querySelectorAll("[data-dag-branch]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dagBranch = btn.dataset.dagBranch;
      renderMetricDag(focusId);
    });
  });
  body.querySelectorAll("[data-dag-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeScenario = btn.dataset.dagScenario;
      renderMetricDag(focusId);
    });
  });

  // Build adjacency for hover lineage highlighting
  const inAdj = new Map();
  const outAdj = new Map();
  for (const e of edges) {
    if (!inAdj.has(e.to)) inAdj.set(e.to, []);
    inAdj.get(e.to).push(e.from);
    if (!outAdj.has(e.from)) outAdj.set(e.from, []);
    outAdj.get(e.from).push(e.to);
  }

  function collectReachable(startId, adj) {
    const res = new Set();
    const q = [startId];
    while (q.length) {
      const cur = q.shift();
      for (const nxt of adj.get(cur) || []) {
        if (!res.has(nxt) && nxt !== startId) {
          res.add(nxt);
          q.push(nxt);
        }
      }
    }
    return res;
  }

  function drawEdges() {
    const canvas = $("#dag-canvas");
    const svg = $("#dag-svg");
    if (!canvas || !svg) return;
    const cRect = canvas.getBoundingClientRect();
    if (cRect.width < 10 || cRect.height < 10) return;

    const w = Math.ceil(canvas.scrollWidth);
    const h = Math.ceil(canvas.scrollHeight);
    svg.style.width = `${w}px`;
    svg.style.height = `${h}px`;
    svg.setAttribute("width", String(w));
    svg.setAttribute("height", String(h));
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "none");

    const pos = new Map();
    canvas.querySelectorAll("[data-dag-node]").forEach((el) => {
      const r = el.getBoundingClientRect();
      pos.set(el.dataset.dagNode, {
        x: r.left - cRect.left,
        y: r.top - cRect.top,
        w: r.width,
        h: r.height,
      });
    });

    const paths = edges
      .map((e) => {
        const a = pos.get(e.from);
        const b = pos.get(e.to);
        if (!a || !b) return "";
        const x1 = a.x + a.w;
        const y1 = a.y + a.h / 2;
        const x2 = b.x;
        const y2 = b.y + b.h / 2;
        const dx = Math.max(24, Math.abs(x2 - x1) * 0.45);
        const d =
          e.kind === "dashed" && x2 <= x1
            ? `M ${a.x + a.w / 2} ${a.y} C ${a.x + a.w / 2} ${Math.min(a.y, b.y) - 34}, ${b.x + b.w / 2} ${Math.min(a.y, b.y) - 34}, ${b.x + b.w / 2} ${b.y}`
            : `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
        const fromNode = state.metricsById.get(e.from);
        const isAssumpEdge =
          fromNode && (fromNode.node_type === "assumption" || fromNode.depends_on_assumption)
            ? " assump-edge"
            : "";
        return `<path class="dag-edge ${e.kind === "dashed" ? "dashed" : ""}${isAssumpEdge}" data-from="${escapeHtml(e.from)}" data-to="${escapeHtml(e.to)}" d="${d}" />`;
      })
      .join("");
    svg.innerHTML = paths;
  }

  requestAnimationFrame(() => {
    drawEdges();
    if (focusId) {
      const targetEl = body.querySelector(`[data-dag-node="${CSS.escape(focusId)}"]`);
      if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", inline: "center", block: "center" });
    }
  });
  // Re-sync after drawer width transition finishes or layout changes
  setTimeout(drawEdges, 230);
  const canvasEl = $("#dag-canvas");
  if (canvasEl && typeof ResizeObserver !== "undefined") {
    if (state._dagResizeObs) state._dagResizeObs.disconnect();
    state._dagResizeObs = new ResizeObserver(() => drawEdges());
    state._dagResizeObs.observe(canvasEl);
  }

  // Hover lineage highlighting + Click to open detail
  const nodeEls = body.querySelectorAll("[data-dag-node]");
  const clearHighlight = () => {
    nodeEls.forEach((el) => el.classList.remove("dag-focus", "dag-ancestor", "dag-descendant", "dag-dim"));
    body.querySelectorAll(".dag-edge").forEach((el) => el.classList.remove("dag-ancestor", "dag-descendant", "dag-dim"));
  };

  nodeEls.forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const id = el.dataset.dagNode;
      const anc = collectReachable(id, inAdj);
      const desc = collectReachable(id, outAdj);
      nodeEls.forEach((n) => {
        const nid = n.dataset.dagNode;
        n.classList.remove("dag-focus", "dag-ancestor", "dag-descendant", "dag-dim");
        if (nid === id) n.classList.add("dag-focus");
        else if (anc.has(nid)) n.classList.add("dag-ancestor");
        else if (desc.has(nid)) n.classList.add("dag-descendant");
        else n.classList.add("dag-dim");
      });
      body.querySelectorAll(".dag-edge").forEach((p) => {
        const f = p.dataset.from;
        const t = p.dataset.to;
        p.classList.remove("dag-ancestor", "dag-descendant", "dag-dim");
        if ((anc.has(f) || f === id) && (anc.has(t) || t === id) && t !== f && (t === id || anc.has(t))) {
          p.classList.add("dag-ancestor");
        } else if ((desc.has(t) || t === id) && (desc.has(f) || f === id) && (f === id || desc.has(f))) {
          p.classList.add("dag-descendant");
        } else {
          p.classList.add("dag-dim");
        }
      });
    });
    el.addEventListener("mouseleave", clearHighlight);
    el.addEventListener("click", () => navigateMetricDetail(el.dataset.dagNode));
  });
}

function renderMetricDirectory(filterText = "") {
  const body = $("#drawer-body");
  const all = (state.metricsLedger && state.metricsLedger.metrics) || [];
  const q = filterText.trim().toLowerCase();
  const filtered = q
    ? all.filter((m) =>
        `${m.name} ${m.short_name || ""} ${m.category} ${(m.aliases || []).join(" ")} ${m.definition}`.toLowerCase().includes(q)
      )
    : all;

  const grouped = new Map();
  for (const m of filtered) {
    if (!grouped.has(m.category)) grouped.set(m.category, []);
    grouped.get(m.category).push(m);
  }

  let listHtml = "";
  for (const [cat, items] of grouped.entries()) {
    listHtml += `
      <div class="metric-dir-group">
        <div class="metric-dir-group-title">${escapeHtml(cat)}（${items.length}）</div>
        ${items
          .map((m) => {
            const inCnt = (m.inputs || []).length;
            const outCnt = (m.outputs || []).length;
            const depTag =
              m.node_type === "derived" && m.depends_on_assumption
                ? ` · 🟠含${(m.assumption_ancestors || []).length}项假设`
                : "";
            const ntLabel =
              m.node_type === "fact" ? "事实" : m.node_type === "assumption" ? "假设" : "计算";
            return `
              <button class="metric-dir-item ${metricNodeClass(m)}" data-open-metric="${escapeHtml(m.id)}" type="button">
                <div>
                  <div class="metric-dir-name">${escapeHtml(m.name)}</div>
                  <div class="metric-dir-meta">${ntLabel} · 上游 ${inCnt} / 下游 ${outCnt}${depTag}</div>
                </div>
                <span class="metric-dir-val">${escapeHtml(m.current_value)}</span>
              </button>`;
          })
          .join("")}
      </div>
    `;
  }
  if (!listHtml) listHtml = '<div class="empty-hint">未找到匹配的金融指标</div>';

  body.innerHTML = `
    <input id="metric-dir-search" class="metric-dir-search" type="text" placeholder="搜索指标（如 WACC、再投资率、IRR、EV...）" value="${escapeHtml(filterText)}" />
    ${listHtml}
  `;

  const searchInput = $("#metric-dir-search");
  if (searchInput) {
    searchInput.addEventListener("input", (e) => renderMetricDirectory(e.target.value));
    if (filterText) {
      searchInput.focus();
      searchInput.setSelectionRange(filterText.length, filterText.length);
    }
  }
  body.querySelectorAll("[data-open-metric]").forEach((btn) => {
    btn.addEventListener("click", () => navigateMetricDetail(btn.dataset.openMetric));
  });
}

/* Floating Provenance Popover Controller */
let _provHideTimer = null;

function showProvenancePopover(targetEl, pinned = false) {
  const id = targetEl.dataset.provId;
  const entry = state.provRegistry.get(id);
  if (!entry) return;

  clearTimeout(_provHideTimer);
  const pop = $("#prov-popover");
  const badge = $("#prov-pop-badge");
  const title = $("#prov-pop-title");
  const formula = $("#prov-pop-formula");
  const source = $("#prov-pop-source");
  const link = $("#prov-pop-link");
  const closeBtn = $("#prov-pop-close");
  const hint = $("#prov-pop-pin-hint");

  badge.textContent = PROV_KIND_LABELS[entry.kind] || "[溯源]";
  badge.className = `prov-kind-badge ${entry.kind || "fact"}`;
  title.textContent = entry.label || "数据溯源";
  formula.textContent = entry.formula || "";
  source.textContent = entry.source ? `来源：${entry.source}` : "";
  source.classList.toggle("hidden", !entry.source);

  if (entry.url) {
    link.href = entry.url;
    link.classList.remove("hidden");
  } else {
    link.classList.add("hidden");
  }

  closeBtn.classList.toggle("hidden", !pinned);
  hint.textContent = pinned ? "已固定 · 点击空白处关闭" : "点击数字可固定浮窗";

  pop.classList.remove("hidden");

  // Smart viewport positioning
  const rect = targetEl.getBoundingClientRect();
  const popRect = pop.getBoundingClientRect();
  let top = rect.bottom + 8;
  if (top + popRect.height > window.innerHeight - 12) {
    top = Math.max(12, rect.top - popRect.height - 8);
  }
  let left = rect.left;
  if (left + popRect.width > window.innerWidth - 12) {
    left = Math.max(12, window.innerWidth - popRect.width - 12);
  }
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
}

function hideProvenancePopover(force = false) {
  if (!force && state.provPinnedEl) return;
  if (state.provPinnedEl) {
    state.provPinnedEl.classList.remove("pinned");
    state.provPinnedEl = null;
  }
  $("#prov-popover").classList.add("hidden");
}

function setViewMode(mode) {
  state.mode = mode;
  const isEdit = mode === "edit";
  $("#btn-mode-preview").classList.toggle("active", !isEdit);
  $("#btn-mode-edit").classList.toggle("active", isEdit);
  $("#artifact-preview").classList.toggle("hidden", isEdit);
  $("#artifact-editor").classList.toggle("hidden", !isEdit);
  $("#btn-save-artifact").classList.toggle("hidden", !isEdit);
  if (!isEdit) {
    renderArtifactBody();
  }
}

async function saveCurrentArtifact() {
  const content = $("#artifact-editor").value;
  await api(
    `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/${encodeURIComponent(state.currentArtifact)}`,
    { method: "PUT", body: JSON.stringify({ content }) }
  );
  state.artifactContent = content;
  state.dirty = false;
  $("#unsaved-indicator").classList.add("hidden");
  await refreshCurrentRun();
  showToast(`已保存 ${state.currentArtifact}`);
}

async function saveStage3Config() {
  const payload = {
    target_return_pct: parseFloat($("#s3-target-return").value || "10"),
    margin_of_safety_pct: parseFloat($("#s3-margin-safety").value || "30"),
    company_overrides: $("#s3-overrides").value || "",
  };
  await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/stage3-config`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  showToast("已保存阶段 3 配置");
}

async function startPipeline(action, stageId = null) {
  try {
    const modeSel = $("#ws-data-mode");
    const dataMode = modeSel ? modeSel.value : (state.currentRun && state.currentRun.data_mode) || "local_raw";
    await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/start`, {
      method: "POST",
      body: JSON.stringify({ action, stage_id: stageId, data_mode: dataMode }),
    });
    showToast("已启动后台执行...");
    await refreshCurrentRun();
    await loadRuns();
  } catch (err) {
    showToast(`启动失败：${err.message}`, 4000);
  }
}

/* SSE Event Streaming */
function closeEventStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function connectEventStream(runId) {
  closeEventStream();
  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  es.onmessage = async (ev) => {
    try {
      const evt = JSON.parse(ev.data);
      if (evt.type === "connected") return;
      appendLogEvent(evt);
      if (["state_updated", "stage_complete", "stage_error", "pipeline_paused", "pipeline_cancelled"].includes(evt.type)) {
        await loadRuns();
        if (!state.dirty) {
          await refreshCurrentRun();
        }
      }
    } catch {
      /* ignore keepalive parse errors */
    }
  };
  state.eventSource = es;
}

function renderRecentLogs(events) {
  const stream = $("#log-stream");
  if (!events.length) {
    stream.innerHTML =
      '<div class="log-empty">选择阶段运行后，这里会实时显示工具调用（SEC EDGAR / FRED / yfinance / Python 复算与建模）和模型进度。</div>';
    return;
  }
  stream.innerHTML = "";
  events.forEach(appendLogEvent);
}

function appendLogEvent(evt) {
  const stream = $("#log-stream");
  const empty = stream.querySelector(".log-empty");
  if (empty) empty.remove();

  const div = document.createElement("div");
  let cls = "log-entry";
  let title = `[${evt.stage || "SYS"}] ${evt.type}`;
  let body = "";

  if (evt.type === "stage_start") {
    title = `▶ 启动阶段 ${String(evt.stage).toUpperCase()} (${evt.model || ""})`;
    body = `输入: ${(evt.inputs || []).join(", ") || "无"}`;
  } else if (evt.type === "llm_turn") {
    title = `… 阶段 ${String(evt.stage).toUpperCase()} 第 ${evt.turn} 轮推理`;
  } else if (evt.type === "tool_call") {
    title = `🔧 ${evt.tool}`;
    body = JSON.stringify(evt.args || {});
  } else if (evt.type === "tool_result") {
    title = `↳ ${evt.tool} 返回`;
    body = evt.output_preview || "";
  } else if (evt.type === "library_check") {
    cls += evt.can_mode_a ? " ok" : "";
    title = `📚 本地资料库完整度体检 (${evt.ticker || ""})`;
    body = evt.can_mode_a
      ? `完整且最新（覆盖至 ${evt.latest_period_end || "最新财报"}），启用模式 A 极速复用`
      : `未通过模式 A 完整度门槛：${(evt.missing_items || []).join("；")}`;
  } else if (evt.type === "library_fallback") {
    title = `↩ 自动回退至模式 B（本地原料增量补齐）`;
    body = evt.reason || "";
  } else if (evt.type === "library_saved") {
    cls += " ok";
    title = `📚 已归档至本地公司资料库 (${evt.ticker || ""})`;
    body = `覆盖至 ${evt.latest_period_end || "最新财报"} · 文件: ${(evt.files || []).join(", ")}`;
  } else if (evt.type === "stage_complete") {
    cls += " ok";
    title = evt.reused_library
      ? `✓ 阶段 1 极速复用完成（已刷新实时股价 ${evt.trade_date || ""}）`
      : `✓ 阶段 ${String(evt.stage).toUpperCase()} 完成`;
    body = `产物: ${(evt.written_files || []).join(", ")} | Tokens: ${evt.tokens || 0}`;
  } else if (evt.type === "stage_error") {
    cls += " err";
    title = `✕ 阶段 ${String(evt.stage).toUpperCase()} 出错`;
    body = evt.error || "";
  } else if (evt.type === "warning") {
    cls += " err";
    title = `⚠️ 上游接口波动 / 自动重连 (${String(evt.stage || "SYS").toUpperCase()})`;
    body = evt.message || "";
  } else if (evt.type === "stage1_rework_triggered") {
    cls += " err";
    title = `↩ 阶段 1D 质检触发返工（第 ${evt.round || 1} 轮，条件式最多 2 轮）`;
    body = `打回目标: ${(evt.targets || []).map((s) => String(s).toUpperCase()).join(", ")} | 执行路径: ${(evt.rework_sequence || []).map((s) => String(s).toUpperCase()).join(" → ")}`;
  } else if (evt.type === "stage1_rework_skipped") {
    cls += " ok";
    title = `✓ 跳过第 ${evt.round || 2} 轮返工（确定性硬检查全通过）`;
    body = evt.reason || "";
  } else if (evt.type === "pipeline_paused") {
    cls += evt.status === "blocked" ? " err" : " ok";
    title = `◆ 流水线状态：${(PIPELINE_STATUS_LABELS[evt.status] || {}).text || evt.status}`;
    body = evt.reason || "";
  } else {
    body = JSON.stringify(evt);
  }

  div.className = cls;
  div.innerHTML = `
    <div class="log-entry-head">
      <span>${escapeHtml(title)}</span>
      <span class="muted" style="font-weight:400;font-size:10.5px;">${formatTime(evt.timestamp)}</span>
    </div>
    ${body ? `<div class="log-entry-body">${escapeHtml(body)}</div>` : ""}
  `;
  stream.appendChild(div);
  stream.scrollTop = stream.scrollHeight;
}

/* Modal Helpers */
function openModal(id) {
  $(`#${id}`).classList.remove("hidden");
}
function closeModal(id) {
  $(`#${id}`).classList.add("hidden");
}

async function openSettingsModal() {
  const s = await api("/api/settings");
  $("#set-base-url").value = s.llm_base_url || "https://api.openai.com/v1";
  $("#set-api-key").value = s.llm_api_key_masked || "";
  $("#set-model").value = s.llm_model || "gpt-4.1";
  $("#set-sec-ua").value = s.sec_user_agent || "";
  $("#set-m-1a").value = s.llm_model_stage_1a || "";
  $("#set-m-1b").value = s.llm_model_stage_1b || "";
  $("#set-m-1c").value = s.llm_model_stage_1c || "";
  $("#set-m-1d").value = s.llm_model_stage_1d || "";
  $("#set-m-2").value = s.llm_model_stage_2 || "";
  $("#set-m-3").value = s.llm_model_stage_3 || "";
  $("#set-m-3b").value = s.llm_model_stage_3b || "";
  $("#set-m-4").value = s.llm_model_stage_4 || "";
  $("#set-tavily-key").value = s.tavily_api_key_masked || "";
  const ttlEl = $("#set-data-ttl-days");
  if (ttlEl) ttlEl.value = String(s.data_ttl_days || 7);
  openModal("modal-settings");
}

/* Local Company Library Modal & New-Run Ticker Completeness Probe */
let _tickerProbeTimer = null;

async function probeTickerLibrary(tickerRaw) {
  const sym = (tickerRaw || "").trim().toUpperCase();
  const badge = $("#new-run-lib-badge");
  const hint = $("#new-run-lib-hint");
  const fastRadio = document.querySelector('input[name="new-data-mode"][value="fast_reuse"]');
  const rawRadio = document.querySelector('input[name="new-data-mode"][value="local_raw"]');
  const fastCard = $("#mode-card-fast");
  if (!badge || !hint) return;
  if (!sym) {
    badge.className = "badge badge-muted";
    badge.textContent = "输入代码后自动体检";
    hint.textContent = "支持本地资料库解耦复用；删除分析任务不会删除已下载的公司资料。";
    return;
  }
  badge.className = "badge badge-muted";
  badge.textContent = "体检本地资料...";
  try {
    const info = await api(`/api/library/${encodeURIComponent(sym)}?check_online=false`);
    if (info.can_mode_a) {
      badge.className = "badge badge-ok";
      badge.textContent = `✅ 本地资料齐全（截至 ${info.latest_period_end || "最新"} · ${info.disk_mb}MB）`;
      hint.textContent = `默认使用模式 B（本地原料重跑 1A→1D 含质检）；如需跳过阶段 1，可手动切到模式 A 极速复用（~2秒直达检查点 1）。`;
      if (rawRadio) rawRadio.checked = true;
      if (fastCard) fastCard.classList.remove("disabled");
    } else if (info.can_mode_b) {
      badge.className = "badge badge-cp";
      badge.textContent = info.status === "stale" ? "🔄 本地资料已过期/需增量更新" : `⚠️ 仅原始财报（${info.disk_mb}MB）`;
      hint.textContent = `未满足模式 A（${(info.missing_items || []).join("；")}），推荐模式 B 复用本地 SEC 原文并仅补齐缺失/过期项。`;
      if (rawRadio) rawRadio.checked = true;
      if (fastCard) fastCard.classList.add("disabled");
    } else {
      badge.className = "badge badge-muted";
      badge.textContent = "首次抓取（本地无资料）";
      hint.textContent = "阶段 1 完成后会自动归档到本地资料库，后续删除分析任务仍可复用。";
      if (rawRadio) rawRadio.checked = true;
      if (fastCard) fastCard.classList.add("disabled");
    }
  } catch {
    badge.className = "badge badge-muted";
    badge.textContent = "本地体检不可用";
  }
}

async function openLibraryModal() {
  openModal("modal-library");
  await renderLibraryModal();
}

async function renderLibraryModal() {
  const listEl = $("#library-list");
  const ttlEl = $("#lib-ttl-summary");
  listEl.innerHTML = '<div class="empty-hint">正在扫描本地公司资料库...</div>';
  try {
    const res = await api("/api/library");
    const ttl = res.ttl_days || 7;
    if (ttlEl) {
      ttlEl.textContent = `第三方/网页/利率资料自动有效期：${ttl} 天（可在设置中修改）。删除分析任务不会删除此处资料。`;
    }
    const items = res.companies || [];
    if (!items.length) {
      listEl.innerHTML = '<div class="empty-hint">本地资料库为空。运行任意公司阶段 1 后会自动归档到这里。</div>';
      return;
    }
    const statusBadge = (c) => {
      if (c.status === "complete") return '<span class="badge badge-ok">✅ 齐全 · 支持模式 A 极速复用</span>';
      if (c.status === "stale") return '<span class="badge badge-cp">🔄 已过期 / 有新财报</span>';
      return '<span class="badge badge-muted">⚠️ 仅原始财报 · 支持模式 B</span>';
    };
    listEl.innerHTML = items
      .map((c) => {
        const chk = c.checks || {};
        const ageTxt = c.snapshot_age_days != null ? `快照 ${c.snapshot_age_days} 天前` : "尚无阶段 1 快照";
        const missHtml = (c.missing_items || []).length
          ? `<div class="lib-missing-box">待补项：${escapeHtml(c.missing_items.join("；"))}</div>`
          : "";
        const noticeHtml = (c.notice_items || []).length
          ? `<div class="lib-missing-box" style="color:#1e40af;background:#eff6ff;border-color:#bfdbfe;">${escapeHtml(c.notice_items.join("；"))}</div>`
          : "";
        return `
          <div class="lib-card" data-lib-ticker="${escapeHtml(c.ticker)}">
            <div class="lib-card-head">
              <div class="lib-card-title">
                <span class="lib-ticker">${escapeHtml(c.ticker)}</span>
                <span class="lib-company">${escapeHtml(c.company)}</span>
                ${statusBadge(c)}
              </div>
              <div class="lib-card-actions">
                <button class="btn btn-secondary btn-xs" data-lib-check="${escapeHtml(c.ticker)}" type="button">联网检查最新财报</button>
                <button class="btn btn-danger btn-xs" data-lib-delete="${escapeHtml(c.ticker)}" type="button">删除资料</button>
              </div>
            </div>
            <div class="lib-meta-row">
              <span>财报期：<strong>${escapeHtml(c.latest_period_end || "未知")}</strong></span>
              <span>SEC 原文：${chk.sec_text_count || 0} 份</span>
              <span>${escapeHtml(ageTxt)}</span>
              <span>占用空间：${c.disk_mb} MB</span>
            </div>
            ${missHtml}
            ${noticeHtml}
          </div>
        `;
      })
      .join("");

    listEl.querySelectorAll("[data-lib-check]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sym = btn.dataset.libCheck;
        btn.disabled = true;
        btn.textContent = "检查中...";
        try {
          const info = await api(`/api/library/${encodeURIComponent(sym)}/check`, { method: "POST" });
          showToast(
            info.can_mode_a
              ? `${sym} 联网核对通过：无更新财报，支持模式 A 极速复用`
              : `${sym} 联网核对完成：${(info.missing_items || []).join("；") || info.status}`,
            4200
          );
          await renderLibraryModal();
        } catch (err) {
          showToast(`检查失败：${err.message}`, 4000);
          btn.disabled = false;
          btn.textContent = "联网检查最新财报";
        }
      });
    });

    listEl.querySelectorAll("[data-lib-delete]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sym = btn.dataset.libDelete;
        if (!confirm(`确定删除 ${sym} 的全部本地资料库与 SEC 财报缓存吗？\n\n注：不会删除左侧已有的历史分析报告，但下次分析 ${sym} 时需要重新联网下载资料。`)) return;
        await api(`/api/library/${encodeURIComponent(sym)}`, { method: "DELETE" });
        showToast(`已删除 ${sym} 的本地公司资料`);
        await renderLibraryModal();
      });
    });
  } catch (err) {
    listEl.innerHTML = `<div class="empty-hint">加载失败：${escapeHtml(err.message)}</div>`;
  }
}

/* Event Bindings */
document.addEventListener("DOMContentLoaded", () => {
  init().catch((e) => showToast(`初始化失败：${e.message}`, 4000));

  $("#btn-new-run").addEventListener("click", () => {
    openModal("modal-new-run");
    probeTickerLibrary($("#new-ticker").value);
  });
  $("#btn-empty-new").addEventListener("click", () => {
    openModal("modal-new-run");
    probeTickerLibrary($("#new-ticker").value);
  });
  $("#btn-open-library").addEventListener("click", openLibraryModal);
  $("#btn-lib-refresh-all").addEventListener("click", renderLibraryModal);
  const wsModeSel = $("#ws-data-mode");
  if (wsModeSel) {
    wsModeSel.addEventListener("change", () => {
      if (state.currentRun) {
        state.currentRun.data_mode = wsModeSel.value;
        renderHeader();
      }
    });
  }
  $("#btn-open-settings").addEventListener("click", openSettingsModal);
  $("#btn-empty-settings").addEventListener("click", openSettingsModal);

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.close));
  });

  $("#new-ticker").addEventListener("input", () => {
    clearTimeout(_tickerProbeTimer);
    _tickerProbeTimer = setTimeout(() => probeTickerLibrary($("#new-ticker").value), 260);
  });

  $("#btn-quick-mcd").addEventListener("click", () => {
    $("#new-company").value = "McDonald's";
    $("#new-ticker").value = "MCD";
    probeTickerLibrary("MCD");
  });
  $("#btn-quick-goog").addEventListener("click", () => {
    $("#new-company").value = "Google";
    $("#new-ticker").value = "GOOG";
    probeTickerLibrary("GOOG");
  });
  $("#btn-quick-aapl").addEventListener("click", () => {
    $("#new-company").value = "Apple";
    $("#new-ticker").value = "AAPL";
    probeTickerLibrary("AAPL");
  });
  $("#btn-quick-msft").addEventListener("click", () => {
    $("#new-company").value = "Microsoft";
    $("#new-ticker").value = "MSFT";
    probeTickerLibrary("MSFT");
  });

  document.querySelectorAll("[data-preset-url]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#set-base-url").value = btn.dataset.presetUrl;
      $("#set-model").value = btn.dataset.presetModel;
    });
  });

  $("#form-new-run").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const modeEl = document.querySelector('input[name="new-data-mode"]:checked');
      const payload = {
        company: $("#new-company").value.trim(),
        ticker: $("#new-ticker").value.trim().toUpperCase(),
        target_return_pct: parseFloat($("#new-target-return").value || "10"),
        margin_of_safety_pct: parseFloat($("#new-margin-safety").value || "30"),
        data_mode: modeEl ? modeEl.value : "local_raw",
      };
      const res = await api("/api/runs", { method: "POST", body: JSON.stringify(payload) });
      closeModal("modal-new-run");
      await loadRuns();
      await selectRun(res.run.run_id);
      showToast(`已创建 ${res.run.company} (${res.run.ticker})`);
    } catch (err) {
      showToast(`创建失败：${err.message}`, 4000);
    }
  });

  $("#form-settings").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const payload = {
        llm_base_url: $("#set-base-url").value.trim(),
        llm_api_key: $("#set-api-key").value.trim(),
        llm_model: $("#set-model").value.trim(),
        sec_user_agent: $("#set-sec-ua").value.trim(),
        llm_model_stage_1a: $("#set-m-1a").value.trim(),
        llm_model_stage_1b: $("#set-m-1b").value.trim(),
        llm_model_stage_1c: $("#set-m-1c").value.trim(),
        llm_model_stage_1d: $("#set-m-1d").value.trim(),
        llm_model_stage_2: $("#set-m-2").value.trim(),
        llm_model_stage_3: $("#set-m-3").value.trim(),
        llm_model_stage_3b: $("#set-m-3b").value.trim(),
        llm_model_stage_4: $("#set-m-4").value.trim(),
        tavily_api_key: $("#set-tavily-key").value.trim(),
        data_ttl_days: parseInt($("#set-data-ttl-days").value || "7", 10),
      };
      const updated = await api("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
      updateSettingsIndicator(updated);
      closeModal("modal-settings");
      showToast("模型与接口设置已保存");
    } catch (err) {
      showToast(`保存失败：${err.message}`, 4000);
    }
  });

  $("#btn-primary-action").addEventListener("click", async () => {
    const action = $("#btn-primary-action").dataset.action;
    if (action === "download_report") {
      window.open(
        `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/04_report.md/download`,
        "_blank"
      );
      return;
    }
    if (action && action.startsWith("retry:")) {
      await startPipeline("single", action.slice(6));
      return;
    }
    if (action === "phase_3" && !$("#cp2-banner").classList.contains("hidden")) {
      await saveStage3Config();
    }
    await startPipeline(action);
  });

  $("#btn-cancel-run").addEventListener("click", async () => {
    await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/cancel`, { method: "POST" });
    showToast("已请求停止运行");
    await refreshCurrentRun();
  });

  $("#btn-refresh").addEventListener("click", async () => {
    await loadRuns();
    await refreshCurrentRun();
    showToast("状态已刷新");
  });

  $("#btn-cp1-edit").addEventListener("click", async () => {
    await loadArtifact("01_data.md");
    setViewMode("edit");
  });
  $("#btn-cp1-proceed").addEventListener("click", async () => {
    if (state.dirty) await saveCurrentArtifact();
    await startPipeline("phase_2");
  });

  $("#btn-cp2-edit").addEventListener("click", async () => {
    await loadArtifact("02_assumptions.md");
    setViewMode("edit");
  });
  $("#btn-fill-mcd-override").addEventListener("click", () => {
    $("#s3-overrides").value = state.meta.mcd_override_example || "";
  });
  $("#btn-save-s3-cfg").addEventListener("click", saveStage3Config);
  $("#btn-cp2-proceed").addEventListener("click", async () => {
    if (state.dirty) await saveCurrentArtifact();
    await saveStage3Config();
    await startPipeline("phase_3");
  });

  $("#btn-mode-preview").addEventListener("click", () => setViewMode("preview"));
  $("#btn-mode-edit").addEventListener("click", () => setViewMode("edit"));
  $("#btn-save-artifact").addEventListener("click", saveCurrentArtifact);

  $("#artifact-editor").addEventListener("input", () => {
    state.dirty = true;
    $("#unsaved-indicator").classList.remove("hidden");
  });

  $("#artifact-editor").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      saveCurrentArtifact();
    }
  });

  $("#btn-rerun-stage").addEventListener("click", async () => {
    const sid = ARTIFACT_TO_STAGE[state.currentArtifact];
    if (!sid) return;
    if (sid === "3" && !$("#cp2-banner").classList.contains("hidden")) {
      await saveStage3Config();
    }
    await startPipeline("single", sid);
  });

  $("#btn-download-artifact").addEventListener("click", () => {
    window.open(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/artifacts/${encodeURIComponent(state.currentArtifact)}/download`,
      "_blank"
    );
  });

  $("#btn-run-model").addEventListener("click", async () => {
    try {
      if (state.dirty && state.currentArtifact === "03_model.py") {
        await saveCurrentArtifact();
      }
      showToast("正在运行 03_model.py...");
      const res = await api(`/api/runs/${encodeURIComponent(state.currentRunId)}/run-model`, {
        method: "POST",
      });
      state.modelOutput = res.stdout + (res.stderr ? `\n--- STDERR ---\n${res.stderr}` : "");
      $("#model-output-pre").textContent = state.modelOutput || "(无输出)";
      $("#model-output-panel").classList.remove("hidden");
      showToast(`03_model.py 运行结束（exit=${res.exit_code}, ${res.elapsed_seconds}s）`);
    } catch (err) {
      showToast(`运行出错：${err.message}`, 4000);
    }
  });

  $("#btn-close-model-output").addEventListener("click", () => {
    $("#model-output-panel").classList.add("hidden");
  });

  $("#btn-clear-logs").addEventListener("click", () => {
    $("#log-stream").innerHTML = '<div class="log-empty">日志已清空。</div>';
  });

  // Toggle right log & isolation pane (persisted in localStorage)
  function applyLogPaneHidden(hidden) {
    const pane = $("#log-pane");
    const btn = $("#btn-toggle-log-pane");
    if (!pane || !btn) return;
    pane.classList.toggle("collapsed", hidden);
    btn.textContent = hidden ? "显示日志栏" : "隐藏日志栏";
    try { localStorage.setItem("stock_agent_hide_log_pane", hidden ? "1" : "0"); } catch {}
  }
  let initHidden = false;
  try { initHidden = localStorage.getItem("stock_agent_hide_log_pane") === "1"; } catch {}
  applyLogPaneHidden(initHidden);

  $("#btn-toggle-log-pane").addEventListener("click", () => {
    const pane = $("#log-pane");
    applyLogPaneHidden(!pane.classList.contains("collapsed"));
  });
  $("#btn-collapse-log-pane").addEventListener("click", () => applyLogPaneHidden(true));

  // Data provenance hover & click-to-pin interactions
  const previewEl = $("#artifact-preview");
  const popEl = $("#prov-popover");

  previewEl.addEventListener("mouseover", (e) => {
    if (state.provPinnedEl) return;
    const tok = e.target.closest(".prov-token");
    if (tok) showProvenancePopover(tok, false);
  });

  previewEl.addEventListener("mouseout", (e) => {
    if (state.provPinnedEl) return;
    const tok = e.target.closest(".prov-token");
    if (tok) {
      clearTimeout(_provHideTimer);
      _provHideTimer = setTimeout(() => hideProvenancePopover(false), 160);
    }
  });

  previewEl.addEventListener("click", (e) => {
    const mLink = e.target.closest(".metric-link");
    if (mLink) {
      e.stopPropagation();
      openMetricDrawer(mLink.dataset.metricId);
      return;
    }
    const tok = e.target.closest(".prov-token");
    if (!tok) return;
    e.stopPropagation();
    if (state.provPinnedEl === tok) {
      hideProvenancePopover(true);
      return;
    }
    if (state.provPinnedEl) state.provPinnedEl.classList.remove("pinned");
    state.provPinnedEl = tok;
    tok.classList.add("pinned");
    showProvenancePopover(tok, true);
  });

  $("#btn-open-metrics-drawer").addEventListener("click", () => openMetricDrawer(null));
  document.querySelectorAll("[data-drawer-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setDrawerTab(btn.dataset.drawerTab));
  });
  $("#btn-drawer-close").addEventListener("click", closeMetricDrawer);
  $("#metric-drawer-backdrop").addEventListener("click", closeMetricDrawer);
  $("#btn-drawer-download").addEventListener("click", () => {
    if (!state.currentRunId) return;
    window.open(`/api/runs/${encodeURIComponent(state.currentRunId)}/metrics/download`, "_blank");
  });

  popEl.addEventListener("mouseenter", () => clearTimeout(_provHideTimer));
  popEl.addEventListener("mouseleave", () => {
    if (!state.provPinnedEl) {
      _provHideTimer = setTimeout(() => hideProvenancePopover(false), 160);
    }
  });
  $("#prov-pop-close").addEventListener("click", () => hideProvenancePopover(true));
  document.addEventListener("click", (e) => {
    if (state.provPinnedEl && !e.target.closest("#prov-popover") && !e.target.closest(".prov-token")) {
      hideProvenancePopover(true);
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.provPinnedEl) hideProvenancePopover(true);
      closeMetricDrawer();
    }
  });
});
