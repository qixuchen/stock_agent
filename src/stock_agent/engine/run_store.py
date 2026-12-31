"""Persistent run workspace and state store under runs/{run_id}/."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stock_agent.engine.stages import ALL_ARTIFACTS, STAGE_ORDER, parse_artifact_status


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_ticker(ticker: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "", ticker.strip().upper())
    return clean or "UNKNOWN"


class RunStore:
    """Manages persistent runs, state.json, and stage artifacts on disk."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        safe_id = Path(run_id).name
        return self.runs_dir / safe_id

    def state_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "state.json"

    def create_run(
        self,
        company: str,
        ticker: str,
        target_return_pct: float = 10.0,
        margin_of_safety_pct: float = 30.0,
        company_overrides: str = "",
        data_mode: str = "local_raw",
    ) -> dict[str, Any]:
        sym = _sanitize_ticker(ticker)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"{ts}_{sym}"
        rdir = self.run_dir(run_id)
        idx = 1
        while rdir.exists():
            run_id = f"{ts}_{sym}_{idx}"
            rdir = self.run_dir(run_id)
            idx += 1

        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "logs").mkdir(exist_ok=True)

        now = _now_iso()
        state: dict[str, Any] = {
            "run_id": run_id,
            "company": company.strip() or sym,
            "ticker": sym,
            "created_at": now,
            "updated_at": now,
            "pipeline_status": "idle",  # idle | running | awaiting_checkpoint_1 | awaiting_checkpoint_2 | completed | blocked | error
            "current_stage": None,
            "error_message": "",
            "data_mode": data_mode if data_mode in ("fast_reuse", "local_raw", "force_online") else "local_raw",
            "stage1_rework_rounds": 0,
            "stage3_config": {
                "target_return_pct": float(target_return_pct),
                "margin_of_safety_pct": float(margin_of_safety_pct),
                "company_overrides": company_overrides,
            },
            "stages": {
                sid: {
                    "status": "pending",  # pending | running | done | blocked | error
                    "artifact_status": "",  # OK | PARTIAL | BLOCKED | ""
                    "artifact_reason": "",
                    "warnings": [],
                    "model": "",
                    "tokens": 0,
                    "turns": 0,
                    "started_at": None,
                    "finished_at": None,
                    "error": "",
                }
                for sid in STAGE_ORDER
            },
        }
        self.save_state(run_id, state)
        return state

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.runs_dir.exists():
            return runs
        for entry in sorted(self.runs_dir.iterdir(), reverse=True):
            sp = entry / "state.json"
            if entry.is_dir() and sp.exists():
                try:
                    data = json.loads(sp.read_text(encoding="utf-8"))
                    runs.append(data)
                except Exception:
                    continue
        return runs

    def get_state(self, run_id: str) -> dict[str, Any]:
        sp = self.state_path(run_id)
        if not sp.exists():
            raise FileNotFoundError(f"Run '{run_id}' not found.")
        state = json.loads(sp.read_text(encoding="utf-8"))
        state.setdefault("stage1_rework_rounds", 0)
        state.setdefault("data_mode", "local_raw")
        stages_map = state.setdefault("stages", {})
        for sid in STAGE_ORDER:
            if sid not in stages_map:
                stages_map[sid] = {
                    "status": "pending",
                    "artifact_status": "",
                    "artifact_reason": "",
                    "warnings": [],
                    "model": "",
                    "tokens": 0,
                    "turns": 0,
                    "started_at": None,
                    "finished_at": None,
                    "error": "",
                }
        return state

    def save_state(self, run_id: str, state: dict[str, Any]) -> None:
        state["updated_at"] = _now_iso()
        sp = self.state_path(run_id)
        tmp = sp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(sp)

    def delete_run(self, run_id: str) -> None:
        import shutil

        rdir = self.run_dir(run_id)
        if rdir.exists():
            shutil.rmtree(rdir)

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        rdir = self.run_dir(run_id)
        items: list[dict[str, Any]] = []
        for fname in ALL_ARTIFACTS:
            fpath = rdir / fname
            exists = fpath.exists()
            status = ""
            reason = ""
            size = 0
            mtime = None
            if exists:
                text = fpath.read_text(encoding="utf-8", errors="replace")
                size = len(text.encode("utf-8"))
                mtime = datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat()
                if fname.endswith(".md"):
                    status, reason = parse_artifact_status(text)
            items.append(
                {
                    "filename": fname,
                    "exists": exists,
                    "size": size,
                    "updated_at": mtime,
                    "status": status,
                    "reason": reason,
                    "isolated_from_1c_2": fname == "01_market.md",
                }
            )
        return items

    def read_artifact(self, run_id: str, filename: str) -> str:
        clean = Path(filename).name
        if clean not in ALL_ARTIFACTS:
            raise ValueError(f"Unsupported artifact filename: {filename}")
        fpath = self.run_dir(run_id) / clean
        if not fpath.exists():
            raise FileNotFoundError(f"Artifact '{clean}' does not exist in run '{run_id}'.")
        return fpath.read_text(encoding="utf-8", errors="replace")

    def write_artifact(self, run_id: str, filename: str, content: str) -> dict[str, Any]:
        clean = Path(filename).name
        if clean not in ALL_ARTIFACTS:
            raise ValueError(f"Unsupported artifact filename: {filename}")
        fpath = self.run_dir(run_id) / clean
        fpath.write_text(content, encoding="utf-8")

        status, reason = parse_artifact_status(content) if clean.endswith(".md") else ("", "")
        state = self.get_state(run_id)
        # Keep stage artifact_status in sync if user edited a primary artifact
        artifact_to_stage = {
            "01a_core.md": "1a",
            "01b_history.md": "1b",
            "01_data.md": "1c",
            "01d_audit.md": "1d",
            "02_assumptions.md": "2",
            "03_valuation.md": "3",
            "04_report.md": "4",
        }
        sid = artifact_to_stage.get(clean)
        if sid and sid in state["stages"]:
            state["stages"][sid]["artifact_status"] = status
            state["stages"][sid]["artifact_reason"] = reason
            if state["stages"][sid]["status"] == "blocked" and status in ("OK", "PARTIAL"):
                state["stages"][sid]["status"] = "done"
                if state["pipeline_status"] == "blocked":
                    state["pipeline_status"] = "idle"
            self.save_state(run_id, state)

        return {"filename": clean, "status": status, "reason": reason, "size": len(content.encode("utf-8"))}

    def update_stage3_config(
        self,
        run_id: str,
        target_return_pct: float,
        margin_of_safety_pct: float,
        company_overrides: str,
    ) -> dict[str, Any]:
        state = self.get_state(run_id)
        state["stage3_config"] = {
            "target_return_pct": float(target_return_pct),
            "margin_of_safety_pct": float(margin_of_safety_pct),
            "company_overrides": company_overrides,
        }
        self.save_state(run_id, state)
        # Also save a readable 03_overrides.md snapshot when non-empty
        override_path = self.run_dir(run_id) / "03_overrides.md"
        if company_overrides.strip():
            override_path.write_text(company_overrides.strip() + "\n", encoding="utf-8")
        elif override_path.exists():
            override_path.unlink()
        return state["stage3_config"]

    def read_model_output(self, run_id: str) -> str:
        p = self.run_dir(run_id) / "logs" / "03_model_stdout.txt"
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8", errors="replace")
