# Stock Agent — 6 阶段隔离基本面估值工作台

基于 6 个严格隔离的独立会话与双人工检查点，实现美股基本面数据提取、独立核验、盲测参数推导、Python 估值建模与最终报告撰写，内置 Web UI 可视化审阅与在线编辑。

## 核心设计

### 1. 严格信息隔离与运行顺序

| 阶段 | 输入文件 | 产物 | 工具权限与隔离保证 |
|---|---|---|---|
| **1A 核心数据** | 无 | `01a_core.md` | 仅 SEC EDGAR 法定文件工具；**禁用行情与同业工具** |
| **1B 历史与市场** | `01a_core.md` | `01b_history.md`、`01_market.md` | SEC EDGAR + FRED 利率 + yfinance 行情/同业 + 网页搜索；历史表与当前市场严格分文件 |
| **1C 核验合并** | `01a_core.md`、`01b_history.md` | `01_data.md` | 重新查验 SEC 法定文件 + Python 复算核验；**物理隔离 `01_market.md`** |
| **◆ 检查点 1** | 人工审阅/编辑 `01_data.md` | — | 检查估值路线、正常化利润、净负债与股数 |
| **2 参数推导** | `01_data.md` | `02_assumptions.md` | 仅行业/指引检索（拦截股价/倍数查询）；**物理隔离 `01_market.md`** |
| **◆ 检查点 2** | 人工审阅/编辑 `02_assumptions.md` + 设定阶段 3 参数 | `03_overrides.md`（可选） | 检查增长率、再投资率、折现率、期末倍数；可设置目标收益率、安全边际与“本次公司参数” |
| **3 估值计算** | `01_data.md`、`01_market.md`、`02_assumptions.md` | `03_model.py`、`03_valuation.md` | **必须实际编写并运行 `03_model.py`（退出码为 0）**后才允许生成 `03_valuation.md` |
| **4 最终报告** | `01_data.md`、`01_market.md`、`02_assumptions.md`、`03_valuation.md` | `04_report.md` | **零检索、零代码执行**，仅汇总上游 4 份产物 |

### 2. 美股公开数据源

- **SEC EDGAR** (`src/stock_agent/data/sec_edgar.py`)：CIK 映射、10-K/10-Q/8-K 列表与附件索引、11 年 XBRL 财务数据提取、HTML 财报表格结构化解析与关键词检索、本地磁盘缓存与合规限速。
- **FRED** (`src/stock_agent/data/fred.py`)：直连 St. Louis Fed 公开 CSV 接口，免 Key 获取 10 年期美债（`DGS10`）、Moody's Aaa/Baa 企业债（`AAA`/`BAA`）及 ICE BofA AAA 有效收益率。
- **Yahoo Finance (`yfinance`)** (`src/stock_agent/data/market.py`)：当前股价/市值/Beta/估值倍数、最新资产负债表日之后的分红记录、12 年财年末历史股价、同业一致口径快照。

## 快速开始

### 1. 配置环境变量

复制 `.env.example` 为 `.env`（或直接在 Web UI 左下角「模型与接口设置」填写）：

```bash
cp .env.example .env
```

支持任意 OpenAI 兼容接口（OpenAI、OpenRouter、DeepSeek、自建代理等），并支持分阶段指定不同模型（例如阶段 2/3 使用更强的推理模型）。

### 2. 启动 Web UI

```bash
.venv/bin/stock-agent web --host 127.0.0.1 --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000`：
1. 点击「+ 新建估值分析」，可一键填入 `McDonald's (MCD)` 创建任务。
2. 点击「运行 1A → 1C（至检查点 1）」，在右侧实时日志观察 SEC / FRED / yfinance / Python 复算过程。
3. 在 **检查点 1** 审阅并在线编辑 `01_data.md`，确认后点击「确认无误，运行阶段 2」。
4. 在 **检查点 2** 审阅并编辑 `02_assumptions.md`，按需修改目标收益率、安全边际与“本次公司参数”，点击「保存配置并运行阶段 3 & 4」。
5. 完成后可直接查看/重跑 `03_model.py`，并导出最终估值报告 `04_report.md`。

### 3. CLI 命令

```bash
# 验证公开数据源连通性（SEC EDGAR + FRED + yfinance）
.venv/bin/stock-agent probe MCD

# 创建分析任务
.venv/bin/stock-agent new MCD --company "McDonald's"

# 单独运行某个阶段
.venv/bin/stock-agent run-stage <run_id> 1a
```

## 运行测试

```bash
.venv/bin/pytest -v
```
