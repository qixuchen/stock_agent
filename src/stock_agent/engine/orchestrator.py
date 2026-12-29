"""Pipeline orchestrator managing isolated stage execution, checkpoints, and SSE event streams."""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone
from typing import Any

from stock_agent.config import Settings, load_settings
from stock_agent.engine.llm_session import IsolatedStageSession
from stock_agent.engine.run_store import RunStore
from stock_agent.engine.stage1_audit import parse_stage1d_verdict
from stock_agent.engine.stages import STAGES, parse_artifact_status


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PipelineOrchestrator:
    """Executes single stages or checkpoint-bounded phases with live event broadcasting."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.store = RunStore(self.settings.runs_dir)
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._recent_events: dict[str, list[dict[str, Any]]] = {}

    def reload_settings(self) -> Settings:
        self.settings = load_settings()
        return self.settings

    def is_running(self, run_id: str) -> bool:
        task = self._active_tasks.get(run_id)
        return task is not None and not task.done()

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.setdefault(run_id, set()).add(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(run_id)
        if subs and q in subs:
            subs.discard(q)

    def recent_events(self, run_id: str) -> list[dict[str, Any]]:
        return list(self._recent_events.get(run_id, []))

    async def _broadcast(self, run_id: str, event: dict[str, Any]) -> None:
        buf = self._recent_events.setdefault(run_id, [])
        buf.append(event)
        if len(buf) > 250:
            del buf[: len(buf) - 250]

        for q in list(self._subscribers.get(run_id, set())):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def _check_upstream_gates(self, run_id: str, stage_id: str) -> None:
        spec = STAGES[stage_id]
        rdir = self.store.run_dir(run_id)
        for fname in spec.input_files:
            fpath = rdir / fname
            if not fpath.exists():
                raise RuntimeError(f"阶段 {spec.label} 缺少上游输入文件：{fname}")
            content = fpath.read_text(encoding="utf-8", errors="replace")
            art_status, reason = parse_artifact_status(content)
            if art_status == "BLOCKED":
                raise RuntimeError(
                    f"上游文件 {fname} 状态为 BLOCKED（{reason or '见文件内容'}），已按规则中止阶段 {spec.label}。"
                )

    async def run_stage_sync(
        self,
        run_id: str,
        stage_id: str,
        *,
        rework_feedback: str = "",
        rework_round: int = 0,
    ) -> dict[str, Any]:
        """Run a single isolated stage and update persistent run state."""
        self.reload_settings()
        state = self.store.get_state(run_id)
        spec = STAGES[stage_id]
        rdir = self.store.run_dir(run_id)

        self._check_upstream_gates(run_id, stage_id)

        state["pipeline_status"] = "running"
        state["current_stage"] = stage_id
        state["error_message"] = ""
        st = state["stages"][stage_id]
        st["status"] = "running"
        st["started_at"] = _now_iso()
        st["finished_at"] = None
        st["error"] = ""
        st["warnings"] = []
        self.store.save_state(run_id, state)

        s3_cfg = state.get("stage3_config", {})

        async def _on_event(evt: dict[str, Any]) -> None:
            await self._broadcast(run_id, evt)

        try:
            session = IsolatedStageSession(
                stage_id=stage_id,
                company=state["company"],
                ticker=state["ticker"],
                run_dir=rdir,
                settings=self.settings,
                target_return_pct=float(s3_cfg.get("target_return_pct", 10.0)),
                margin_of_safety_pct=float(s3_cfg.get("margin_of_safety_pct", 30.0)),
                company_overrides=str(s3_cfg.get("company_overrides", "")),
                rework_feedback=rework_feedback,
                rework_round=rework_round,
                on_event=_on_event,
            )
            exec_result = await session.run()

            # Inspect primary markdown output status
            primary_md = [f for f in spec.output_files if f.endswith(".md")][0]
            md_content = (rdir / primary_md).read_text(encoding="utf-8", errors="replace")
            art_status, art_reason = parse_artifact_status(md_content)

            # For Stage 1B, also inspect 01_market.md status
            if stage_id == "1b" and (rdir / "01_market.md").exists():
                mkt_status, mkt_reason = parse_artifact_status(
                    (rdir / "01_market.md").read_text(encoding="utf-8", errors="replace")
                )
                if mkt_status == "BLOCKED":
                    art_status, art_reason = "BLOCKED", f"01_market.md: {mkt_reason}"
                elif mkt_status == "PARTIAL" and art_status == "OK":
                    art_status, art_reason = "PARTIAL", f"01_market.md: {mkt_reason}"

            state = self.store.get_state(run_id)
            st = state["stages"][stage_id]
            st["artifact_status"] = art_status
            st["artifact_reason"] = art_reason
            st["warnings"] = exec_result.warnings
            st["model"] = exec_result.model
            st["tokens"] = exec_result.total_tokens
            st["turns"] = exec_result.turns
            st["finished_at"] = _now_iso()
            st["status"] = "blocked" if art_status == "BLOCKED" else "done"
            self.store.save_state(run_id, state)

            await self._broadcast(
                run_id,
                {
                    "type": "state_updated",
                    "stage": stage_id,
                    "artifact_status": art_status,
                    "timestamp": _now_iso(),
                },
            )
            return state
        except Exception as exc:
            state = self.store.get_state(run_id)
            st = state["stages"][stage_id]
            st["status"] = "error"
            st["error"] = str(exc)
            st["finished_at"] = _now_iso()
            state["pipeline_status"] = "error"
            state["error_message"] = str(exc)
            self.store.save_state(run_id, state)
            await self._broadcast(
                run_id,
                {
                    "type": "stage_error",
                    "stage": stage_id,
                    "error": str(exc),
                    "timestamp": _now_iso(),
                },
            )
            raise

    async def _run_sequence(
        self,
        run_id: str,
        stage_ids: list[str],
        end_status: str,
        *,
        allow_stage1_rework: bool = True,
    ) -> None:
        try:
            # Reset rework round counter when starting a fresh full Phase 1 sequence
            if stage_ids and stage_ids[0] == "1a" and "1d" in stage_ids:
                init_state = self.store.get_state(run_id)
                init_state["stage1_rework_rounds"] = 0
                self.store.save_state(run_id, init_state)

            for sid in stage_ids:
                state = await self.run_stage_sync(run_id, sid)
                if state["stages"][sid]["status"] == "blocked":
                    state["pipeline_status"] = "blocked"
                    state["error_message"] = (
                        f"阶段 {STAGES[sid].label} 返回 BLOCKED："
                        f"{state['stages'][sid].get('artifact_reason') or '请查看产物并先解决阻塞项。'}"
                    )
                    self.store.save_state(run_id, state)
                    await self._broadcast(
                        run_id,
                        {
                            "type": "pipeline_paused",
                            "status": "blocked",
                            "reason": state["error_message"],
                            "timestamp": _now_iso(),
                        },
                    )
                    return

                # Stage 1D QA Audit: trigger at most 1 automatic targeted rework round if VERDICT: REWORK
                if sid == "1d" and allow_stage1_rework:
                    cur_state = self.store.get_state(run_id)
                    rework_rounds = int(cur_state.get("stage1_rework_rounds", 0))
                    audit_path = self.store.run_dir(run_id) / "01d_audit.md"
                    if audit_path.exists() and rework_rounds < 1:
                        audit_text = audit_path.read_text(encoding="utf-8", errors="replace")
                        verdict = parse_stage1d_verdict(audit_text)
                        if verdict.verdict == "REWORK" and verdict.targets:
                            # Archive Round 1 audit report before rework overwrites 01d_audit.md
                            logs_dir = self.store.run_dir(run_id) / "logs"
                            logs_dir.mkdir(parents=True, exist_ok=True)
                            (logs_dir / "01d_audit_round1.md").write_text(audit_text, encoding="utf-8")

                            next_round = rework_rounds + 1
                            cur_state["stage1_rework_rounds"] = next_round
                            self.store.save_state(run_id, cur_state)

                            rework_seq: list[str] = []
                            if "1a" in verdict.targets:
                                rework_seq.append("1a")
                            if "1b" in verdict.targets:
                                rework_seq.append("1b")
                            # Always re-merge via 1c and run final 1d pass (rework_round=1 -> forced PASS)
                            rework_seq.append("1c")
                            rework_seq.append("1d")

                            await self._broadcast(
                                run_id,
                                {
                                    "type": "stage1_rework_triggered",
                                    "stage": "1d",
                                    "round": next_round,
                                    "targets": verdict.targets,
                                    "rework_sequence": rework_seq,
                                    "timestamp": _now_iso(),
                                },
                            )

                            for rsid in rework_seq:
                                fb = verdict.instructions_by_stage.get(rsid, "")
                                if not fb and rsid == "1c":
                                    fb = (
                                        "上游阶段已完成 1D 质检返工补充，请基于更新后的 01a_core.md 与 "
                                        "01b_history.md 重新核验并完整合并生成 01_data.md。"
                                    )
                                elif not fb and rsid in verdict.targets:
                                    fb = audit_text

                                r_state = await self.run_stage_sync(
                                    run_id,
                                    rsid,
                                    rework_feedback=fb if rsid != "1d" else "",
                                    rework_round=next_round,
                                )
                                if r_state["stages"][rsid]["status"] == "blocked":
                                    r_state["pipeline_status"] = "blocked"
                                    r_state["error_message"] = (
                                        f"阶段 {STAGES[rsid].label}（返工补充）返回 BLOCKED："
                                        f"{r_state['stages'][rsid].get('artifact_reason') or '请查看产物并先解决阻塞项。'}"
                                    )
                                    self.store.save_state(run_id, r_state)
                                    await self._broadcast(
                                        run_id,
                                        {
                                            "type": "pipeline_paused",
                                            "status": "blocked",
                                            "reason": r_state["error_message"],
                                            "timestamp": _now_iso(),
                                        },
                                    )
                                    return

            state = self.store.get_state(run_id)
            state["pipeline_status"] = end_status
            state["current_stage"] = None
            self.store.save_state(run_id, state)
            await self._broadcast(
                run_id,
                {
                    "type": "pipeline_paused",
                    "status": end_status,
                    "timestamp": _now_iso(),
                },
            )
        except asyncio.CancelledError:
            state = self.store.get_state(run_id)
            state["pipeline_status"] = "idle"
            state["error_message"] = "运行已手动取消。"
            self.store.save_state(run_id, state)
            await self._broadcast(
                run_id,
                {"type": "pipeline_cancelled", "timestamp": _now_iso()},
            )
            raise
        except Exception:
            # Already recorded in state by run_stage_sync
            pass

    def start_background(self, run_id: str, action: str, stage_id: str | None = None) -> dict[str, Any]:
        """Launch a stage or checkpoint-bounded phase in the background."""
        if self.is_running(run_id):
            raise RuntimeError("当前分析任务正在运行中，请等待完成或先取消。")

        allow_rework = False
        if action == "phase_1":
            seq, end_status = ["1a", "1b", "1c", "1d"], "awaiting_checkpoint_1"
            allow_rework = True
        elif action == "phase_2":
            seq, end_status = ["2"], "awaiting_checkpoint_2"
        elif action == "phase_3":
            seq, end_status = ["3", "4"], "completed"
        elif action == "single":
            if not stage_id or stage_id not in STAGES:
                raise ValueError(f"无效的阶段 ID：{stage_id}")
            end_map = {
                "1d": "awaiting_checkpoint_1",
                "2": "awaiting_checkpoint_2",
                "4": "completed",
            }
            seq, end_status = [stage_id], end_map.get(stage_id, "idle")
            allow_rework = False
        else:
            raise ValueError(f"未知的运行动作：{action}")

        task = asyncio.create_task(
            self._run_sequence(run_id, seq, end_status, allow_stage1_rework=allow_rework)
        )
        self._active_tasks[run_id] = task
        return {"run_id": run_id, "action": action, "stages": seq}

    def cancel_run(self, run_id: str) -> bool:
        task = self._active_tasks.get(run_id)
        if task and not task.done():
            task.cancel()
            return True
        return False

    async def execute_saved_model(self, run_id: str) -> dict[str, Any]:
        """Manually re-run 03_model.py from the Web UI and capture stdout/stderr."""
        rdir = self.store.run_dir(run_id)
        model_path = rdir / "03_model.py"
        if not model_path.exists():
            raise FileNotFoundError("03_model.py 尚未生成。")

        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(model_path),
            cwd=str(rdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=60.0)
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError("03_model.py 运行超时（超过 60 秒）。")

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        (rdir / "logs").mkdir(exist_ok=True)
        (rdir / "logs" / "03_model_stdout.txt").write_text(
            stdout + ("\n--- STDERR ---\n" + stderr if stderr else ""),
            encoding="utf-8",
        )
        return {
            "exit_code": proc.returncode,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "stdout": stdout,
            "stderr": stderr,
        }
