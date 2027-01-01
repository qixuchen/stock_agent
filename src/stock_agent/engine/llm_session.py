"""Isolated single-stage LLM session runner using OpenAI-compatible Chat Completions."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError

LLM_CONNECT_TIMEOUT_S = 30.0
LLM_FIRST_BYTE_TIMEOUT_S = 150.0   # Reasoning models may think before emitting first token
LLM_STREAM_IDLE_TIMEOUT_S = 120.0  # Detect mid-stream TCP/proxy stalls promptly
LLM_TURN_TOTAL_TIMEOUT_S = 360.0   # Hard wall-clock ceiling for a single turn

from stock_agent.config import Settings
from stock_agent.engine.company_library import CompanyLibrary
from stock_agent.engine.pre_stage4_audit import PreStage4AuditResult, run_pre_stage4_audit
from stock_agent.engine.stage1_audit import build_stage1_coverage_dossier
from stock_agent.engine.stage3b_diagnostics import build_stage3b_diagnostics
from stock_agent.engine.stages import STAGES, render_stage_prompt
from stock_agent.tools.toolkit import StageToolkit


EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


SYSTEM_PROMPT_BASE = """你是一名严谨的机构级基本面证券分析师与估值建模专家。
你当前处于多阶段隔离工作流中的单个独立阶段。
严格遵守以下原则：
1. 严格遵循提示词中的格式、标签（[事实]/[计算]/[第三方]）、STATUS 首行规则、篇幅与隔离要求。
2. 禁止编造任何数字；缺失项必须先查验工具数据，确认无披露后再如实标“缺失”并注明查过的位置。
3. 必须调用工具 `write_stage_artifact` 将最终产物写入指定文件名；阶段 3 必须先调用 `write_and_run_model` 运行 `03_model.py` 并确认退出码为 0。
4. 仅使用系统明确提供给本阶段的输入文件与工具，不要猜测未提供的信息。
"""


@dataclass
class StageExecutionResult:
    stage_id: str
    model: str
    written_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    python_executed_ok: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    turns: int = 0
    final_message: str = ""


class IsolatedStageSession:
    """Runs one stage in a brand-new conversation with strict input & tool isolation."""

    def __init__(
        self,
        stage_id: str,
        company: str,
        ticker: str,
        run_dir: Path,
        settings: Settings,
        target_return_pct: float = 10.0,
        margin_of_safety_pct: float = 30.0,
        company_overrides: str = "",
        rework_feedback: str = "",
        rework_round: int = 0,
        data_mode: str = "local_raw",
        library: CompanyLibrary | None = None,
        max_turns: int = 32,
        on_event: EventCallback | None = None,
    ) -> None:
        self.stage_id = stage_id
        self.spec = STAGES[stage_id]
        self.company = company
        self.ticker = ticker.upper()
        self.run_dir = run_dir
        self.settings = settings
        self.target_return_pct = target_return_pct
        self.margin_of_safety_pct = margin_of_safety_pct
        self.company_overrides = company_overrides
        self.rework_feedback = rework_feedback
        self.rework_round = rework_round
        self.data_mode = data_mode
        self.library = library
        self.max_turns = max_turns
        self.on_event = on_event

    async def _emit(self, event_type: str, **payload: Any) -> None:
        if self.on_event:
            await self.on_event(
                {
                    "type": event_type,
                    "stage": self.stage_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    **payload,
                }
            )

    def build_initial_messages(self, extra_audit_banner: str = "") -> list[dict[str, Any]]:
        """Assemble fresh isolated messages containing ONLY allowed input files."""
        stage_prompt = render_stage_prompt(
            stage_id=self.stage_id,
            prompts_dir=self.settings.prompts_dir,
            company=self.company,
            ticker=self.ticker,
            target_return_pct=self.target_return_pct,
            margin_of_safety_pct=self.margin_of_safety_pct,
            company_overrides=self.company_overrides,
        )

        # Strictly enforce that forbidden files are NEVER attached
        input_sections: list[str] = []
        for fname in self.spec.input_files:
            assert fname not in self.spec.forbidden_files, f"Isolation violation: {fname}"
            fpath = self.run_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Missing required input file '{fname}' for stage {self.stage_id}."
                )
            content = fpath.read_text(encoding="utf-8")
            input_sections.append(f"===== INPUT FILE: {fname} =====\n{content}\n===== END OF {fname} =====")

        for fname in self.spec.optional_input_files:
            assert fname not in self.spec.forbidden_files, f"Isolation violation: {fname}"
            fpath = self.run_dir / fname
            if fpath.exists():
                content = fpath.read_text(encoding="utf-8")
                input_sections.append(f"===== INPUT FILE: {fname} =====\n{content}\n===== END OF {fname} =====")

        user_parts = [stage_prompt]
        if extra_audit_banner:
            user_parts.append("\n\n" + extra_audit_banner)
        if input_sections:
            user_parts.append("\n\n以下是本阶段允许读取的全部输入文件：\n\n" + "\n\n".join(input_sections))

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        user_parts.append(f"\n\n[系统元数据] 当前 UTC 日期：{today_str}；分析对象：{self.company}（{self.ticker}）。")

        return [
            {"role": "system", "content": SYSTEM_PROMPT_BASE},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

    async def run(self) -> StageExecutionResult:
        if not self.settings.llm_api_key:
            raise ValueError("未配置 LLM_API_KEY。请在右上角「设置」中填入 API Key 或在 .env 中配置。")

        model = self.settings.model_for_stage(self.stage_id)
        toolkit = StageToolkit(
            stage_id=self.stage_id,
            ticker=self.ticker,
            run_dir=self.run_dir,
            settings=self.settings,
            data_mode=self.data_mode,
            library=self.library,
        )

        audit_banner = ""
        if self.stage_id == "1d":
            audit_banner = build_stage1_coverage_dossier(
                run_dir=self.run_dir,
                ticker=self.ticker,
                cache_dir=self.settings.cache_dir,
                rework_round=self.rework_round,
                library_dir=self.library.library_dir if self.library else self.settings.library_dir,
            )
        elif self.rework_feedback.strip():
            # Targeted 1-round Stage 1D rework pass: attach feedback + prior draft so good data isn't lost
            rework_parts = [
                "===== [SYSTEM_STAGE1D_REWORK_INSTRUCTIONS] =====",
                f"阶段 1D 质检审计员发现以下可由法定文件补全的遗漏，请你在保留原有全部有效数据的前提下，按以下指令定向补全并重新写入完整产物（第 {max(1, self.rework_round)} 轮补充，最终轮）：",
                self.rework_feedback.strip(),
            ]
            for out_fname in self.spec.output_files:
                if out_fname in self.spec.forbidden_files:
                    continue
                prior_path = self.run_dir / out_fname
                if prior_path.exists():
                    prior_txt = prior_path.read_text(encoding="utf-8", errors="replace")
                    rework_parts.append(
                        f"\n----- 上一版 {out_fname}（请在此基础上补充修正，切勿丢失已有有效表格） -----\n{prior_txt}"
                    )
            rework_parts.append("===== END OF SYSTEM_STAGE1D_REWORK_INSTRUCTIONS =====")
            audit_banner = "\n".join(rework_parts)
        elif self.stage_id == "3b":
            diag_3b = build_stage3b_diagnostics(self.run_dir)
            audit_banner = diag_3b.prompt_banner
        elif self.stage_id == "4":
            audit: PreStage4AuditResult = run_pre_stage4_audit(self.run_dir)
            if not audit.passed:
                raise RuntimeError(
                    "阶段 4 前置 Python 审计未通过（确定性拦截，未消耗 LLM）："
                    + "；".join(audit.hard_errors)
                )
            audit_banner = audit.prompt_banner
            toolkit.pre_stage4_audit_passed = True

        if self.stage_id in ("1a", "1b") and self.library is not None:
            comp = await self.library.assess_completeness(
                self.ticker,
                ttl_days=self.settings.data_ttl_days,
                check_online=False,
            )
            if self.data_mode == "force_online":
                lib_note = (
                    f"[本地资料库模式：强制联网刷新 (模式 C)] 所有 SEC 元数据、同业、利率与网页检索均将联网拉取最新数据并更新本地资料库 `library/{self.ticker}/`。"
                )
            elif comp.get("can_mode_b"):
                miss_str = "；".join(comp.get("missing_items") or []) or "核心原料完整"
                lib_note = (
                    f"[本地资料库模式：本地原料优先 (模式 B，第三方数据有效期 {self.settings.data_ttl_days} 天)] "
                    f"本地已存在 {self.ticker} 的 SEC XBRL 与 {comp['checks'].get('sec_text_count', 0)} 份法定文件原文（覆盖至 {comp.get('latest_period_end') or '见文件'}）。"
                    f"调用工具时系统会自动优先命中本地有效缓存，无需重复下载；缺失或过期项（{miss_str}）将自动增量联网补齐。"
                )
            else:
                lib_note = (
                    f"[本地资料库模式：首次抓取/补全] 本地尚无完整的 {self.ticker} 原始资料，调用工具拉取的数据会自动归档到 `library/{self.ticker}/` 供后续复用。"
                )
            audit_banner = (audit_banner + "\n\n" + lib_note).strip() if audit_banner else lib_note

        messages = self.build_initial_messages(extra_audit_banner=audit_banner)
        tools = toolkit.openai_tools()

        client = AsyncOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            timeout=LLM_FIRST_BYTE_TIMEOUT_S,  # Plain float works with both httpx and httpx2
            max_retries=0,  # Route all retries through _call_completion_with_retry with UI logs
        )

        log_dir = self.run_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = log_dir / f"stage_{self.stage_id}.jsonl"
        if transcript_path.exists() and transcript_path.stat().st_size > 0:
            prev_idx = 1
            while (log_dir / f"stage_{self.stage_id}_prev_{prev_idx}.jsonl").exists():
                prev_idx += 1
            transcript_path.rename(log_dir / f"stage_{self.stage_id}_prev_{prev_idx}.jsonl")
        transcript_path.write_text("", encoding="utf-8")

        def _append_log(record: dict[str, Any]) -> None:
            with transcript_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        _append_log({"event": "session_start", "stage": self.stage_id, "model": model, "inputs": list(self.spec.input_files)})

        await self._emit(
            "stage_start",
            model=model,
            inputs=list(self.spec.input_files),
            outputs=list(self.spec.output_files),
        )

        result = StageExecutionResult(stage_id=self.stage_id, model=model)
        required_md_outputs = [f for f in self.spec.output_files if f != "03_model.py"]

        for turn in range(1, self.max_turns + 1):
            result.turns = turn
            await self._emit("llm_turn", turn=turn, model=model)

            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.1,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            msg_content, msg_tool_calls, usage_tuple = await self._call_completion_with_retry(
                client, kwargs
            )
            p_tok, c_tok, t_tok = usage_tuple
            result.prompt_tokens += p_tok
            result.completion_tokens += c_tok
            result.total_tokens += t_tok

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg_content}
            if msg_tool_calls:
                assistant_entry["tool_calls"] = msg_tool_calls
            messages.append(assistant_entry)
            _append_log({"turn": turn, "assistant": assistant_entry})

            if msg_content:
                result.final_message = msg_content

            if msg_tool_calls:
                for tc in msg_tool_calls:
                    fn_name = tc["function"]["name"]
                    try:
                        fn_args = json.loads(tc["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}

                    preview_args = {
                        k: (v[:160] + "..." if isinstance(v, str) and len(v) > 160 else v)
                        for k, v in fn_args.items()
                    }
                    await self._emit("tool_call", turn=turn, tool=fn_name, args=preview_args)

                    tool_output = await toolkit.execute(fn_name, fn_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": tool_output,
                        }
                    )
                    _append_log(
                        {
                            "turn": turn,
                            "tool": fn_name,
                            "args": preview_args,
                            "output_preview": tool_output[:1000],
                        }
                    )
                    await self._emit(
                        "tool_result",
                        turn=turn,
                        tool=fn_name,
                        output_preview=tool_output[:400],
                    )
                continue

            # No tool calls in this turn — check whether all required outputs were written!
            missing = [f for f in required_md_outputs if f not in toolkit.written_artifacts]
            if not missing and (not self.spec.requires_python_exec or toolkit.python_executed_ok):
                break

            # Fallback for single-output non-code stages if model replied with full artifact directly
            if (
                len(required_md_outputs) == 1
                and not self.spec.requires_python_exec
                and msg_content
                and ("STATUS:" in msg_content[:200] or self.stage_id == "4")
                and len(msg_content) > 300
            ):
                fname = required_md_outputs[0]
                toolkit._write_artifact(fname, msg_content)
                if fname in toolkit.written_artifacts:
                    await self._emit("artifact_written", filename=fname, fallback=True)
                    break

            # Otherwise nudge the model to finish required tool actions
            nudge_parts = []
            if self.spec.requires_python_exec and not toolkit.python_executed_ok:
                tool_needed = "write_and_run_model" if self.stage_id == "3" else "run_python_verification"
                nudge_parts.append(f"你尚未成功运行 `{tool_needed}`（需要退出码为 0）。")
            if missing:
                nudge_parts.append(f"你尚未通过 `write_stage_artifact` 写入必需文件：{', '.join(missing)}。")
            messages.append(
                {
                    "role": "user",
                    "content": " ".join(nudge_parts) + " 请现在完成相应工具调用，不要只输出文字说明。",
                }
            )

        result.written_files = list(toolkit.written_artifacts.keys())
        result.warnings = list(toolkit.warnings)
        result.python_executed_ok = toolkit.python_executed_ok

        # Final validation check
        missing_final = [f for f in required_md_outputs if not (self.run_dir / f).exists()]
        if missing_final:
            raise RuntimeError(
                f"阶段 {self.stage_id} 结束但缺少必需输出文件：{', '.join(missing_final)}"
            )
        if self.stage_id == "3" and not (self.run_dir / "03_model.py").exists():
            raise RuntimeError("阶段 3 结束但未生成 03_model.py。")

        await self._emit(
            "stage_complete",
            written_files=result.written_files,
            warnings=result.warnings,
            tokens=result.total_tokens,
        )
        return result

    async def _call_completion_with_retry(
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
        max_attempts: int = 4,
        *,
        first_byte_timeout_s: float = LLM_FIRST_BYTE_TIMEOUT_S,
        idle_timeout_s: float = LLM_STREAM_IDLE_TIMEOUT_S,
        turn_timeout_s: float = LLM_TURN_TOTAL_TIMEOUT_S,
    ) -> tuple[str, list[dict[str, Any]], tuple[int, int, int]]:
        """Stream chat completion with first-byte, per-chunk idle, and total-turn stall protection."""
        req_kwargs = dict(kwargs)
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            resp: Any = None
            try:
                turn_start = time.monotonic()
                try:
                    resp = await asyncio.wait_for(
                        client.chat.completions.create(**req_kwargs),
                        timeout=first_byte_timeout_s,
                    )
                except asyncio.TimeoutError as exc:
                    raise TimeoutError(
                        f"等待模型首字节响应超时（>{first_byte_timeout_s:.0f}s）"
                    ) from exc

                # Non-streaming response (e.g., unit test mocks or fallback)
                if not hasattr(resp, "__aiter__"):
                    msg = resp.choices[0].message
                    tcs = [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in (msg.tool_calls or [])
                    ]
                    u = resp.usage
                    usage = (
                        (u.prompt_tokens or 0, u.completion_tokens or 0, u.total_tokens or 0)
                        if u
                        else (0, 0, 0)
                    )
                    return (msg.content or ""), tcs, usage

                content_parts: list[str] = []
                tool_map: dict[int, dict[str, Any]] = {}
                usage = (0, 0, 0)

                aiter = resp.__aiter__()
                while True:
                    elapsed = time.monotonic() - turn_start
                    remaining_turn = turn_timeout_s - elapsed
                    if remaining_turn <= 0:
                        raise TimeoutError(
                            f"单轮流式推理总耗时超过 {turn_timeout_s:.0f}s，主动断开重连"
                        )
                    wait_chunk_s = min(idle_timeout_s, remaining_turn)
                    try:
                        chunk = await asyncio.wait_for(aiter.__anext__(), timeout=wait_chunk_s)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError as exc:
                        if remaining_turn <= idle_timeout_s:
                            raise TimeoutError(
                                f"单轮流式推理总耗时超过 {turn_timeout_s:.0f}s，主动断开重连"
                            ) from exc
                        raise TimeoutError(
                            f"流式响应空闲超时（超过 {idle_timeout_s:.0f}s 未收到新数据，疑似中转站假死）"
                        ) from exc

                    if getattr(chunk, "usage", None):
                        u = chunk.usage
                        usage = (
                            u.prompt_tokens or 0,
                            u.completion_tokens or 0,
                            u.total_tokens or 0,
                        )
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = choices[0].delta
                    if getattr(delta, "content", None):
                        content_parts.append(delta.content)
                    if getattr(delta, "tool_calls", None):
                        for tc_delta in delta.tool_calls:
                            idx = tc_delta.index if tc_delta.index is not None else 0
                            entry = tool_map.setdefault(
                                idx,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if getattr(tc_delta, "id", None):
                                entry["id"] = tc_delta.id
                            if getattr(tc_delta, "type", None):
                                entry["type"] = tc_delta.type
                            fn = getattr(tc_delta, "function", None)
                            if fn:
                                if getattr(fn, "name", None):
                                    entry["function"]["name"] += fn.name
                                if getattr(fn, "arguments", None):
                                    entry["function"]["arguments"] += fn.arguments

                tool_calls = [tool_map[k] for k in sorted(tool_map.keys())]
                return "".join(content_parts), tool_calls, usage

            except Exception as exc:
                last_exc = exc
                err_lower = str(exc).lower()
                # Strip unsupported optional params immediately without burning retries
                if "stream_options" in err_lower and "stream_options" in req_kwargs:
                    req_kwargs.pop("stream_options", None)
                    continue
                if "temperature" in err_lower and "temperature" in req_kwargs:
                    req_kwargs.pop("temperature", None)
                    continue

                is_transient = isinstance(
                    exc, (APIConnectionError, APITimeoutError, InternalServerError, TimeoutError, asyncio.TimeoutError)
                ) or any(
                    k in err_lower
                    for k in ("connection", "timeout", "超时", "remoteprotocol", "incomplete chunked", "reset by peer", "502", "503", "504")
                )
                if is_transient and attempt < max_attempts:
                    wait_s = 3 * attempt
                    await self._emit(
                        "warning",
                        message=f"上游接口波动/假死（{type(exc).__name__}: {exc}），{wait_s}s 后进行第 {attempt + 1}/{max_attempts} 次重连...",
                    )
                    await asyncio.sleep(wait_s)
                    continue
                raise
            finally:
                if resp is not None and hasattr(resp, "close"):
                    try:
                        maybe_coro = resp.close()
                        if asyncio.iscoroutine(maybe_coro):
                            await maybe_coro
                    except Exception:
                        pass

        assert last_exc is not None
        raise last_exc
