"""FastAPI application exposing pipeline orchestration, artifact editing, and SSE live logs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from stock_agent.data.fred import FREDClient
from stock_agent.data.sec_edgar import SECEdgarClient
from stock_agent.engine.metrics_ledger import build_metrics_ledger, render_metrics_ledger_markdown
from stock_agent.engine.orchestrator import PipelineOrchestrator
from stock_agent.engine.provenance import build_artifact_provenance
from stock_agent.engine.stages import MCD_OVERRIDE_EXAMPLE, STAGE_ORDER, STAGES


STATIC_DIR = Path(__file__).resolve().parent / "static"


class CreateRunRequest(BaseModel):
    company: str = Field(..., min_length=1)
    ticker: str = Field(..., min_length=1)
    target_return_pct: float = Field(default=10.0, gt=0, le=100)
    margin_of_safety_pct: float = Field(default=30.0, ge=0, lt=100)
    company_overrides: str = ""
    data_mode: str = Field(default="local_raw", description="fast_reuse | local_raw | force_online")


class SaveArtifactRequest(BaseModel):
    content: str


class Stage3ConfigRequest(BaseModel):
    target_return_pct: float = Field(default=10.0, gt=0, le=100)
    margin_of_safety_pct: float = Field(default=30.0, ge=0, lt=100)
    company_overrides: str = ""


class StartActionRequest(BaseModel):
    action: str = Field(..., description="phase_1 | phase_2 | phase_3 | single")
    stage_id: str | None = None
    data_mode: str | None = None


class UpdateSettingsRequest(BaseModel):
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_model_stage_1a: str | None = None
    llm_model_stage_1b: str | None = None
    llm_model_stage_1c: str | None = None
    llm_model_stage_1d: str | None = None
    llm_model_stage_2: str | None = None
    llm_model_stage_3: str | None = None
    llm_model_stage_3b: str | None = None
    llm_model_stage_4: str | None = None
    sec_user_agent: str | None = None
    tavily_api_key: str | None = None
    fred_api_key: str | None = None
    data_ttl_days: int | None = None


def create_app(orchestrator: PipelineOrchestrator | None = None) -> FastAPI:
    app = FastAPI(title="Stock Agent", version="0.1.0")
    orch = orchestrator or PipelineOrchestrator()
    app.state.orchestrator = orch

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        settings = orch.reload_settings()
        return {
            "status": "ok",
            "llm_configured": bool(settings.llm_api_key),
            "llm_model": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
        }

    @app.get("/api/meta")
    async def get_meta() -> dict[str, Any]:
        settings = orch.reload_settings()
        return {
            "stage_order": list(STAGE_ORDER),
            "stages": {
                sid: {
                    "id": spec.id,
                    "label": spec.label,
                    "title": spec.title,
                    "input_files": list(spec.input_files),
                    "output_files": list(spec.output_files),
                    "forbidden_files": list(spec.forbidden_files),
                    "blind_to_market": spec.blind_to_market,
                    "requires_python_exec": spec.requires_python_exec,
                    "checkpoint_after": spec.checkpoint_after,
                    "description": spec.description,
                }
                for sid, spec in STAGES.items()
            },
            "mcd_override_example": MCD_OVERRIDE_EXAMPLE,
            "settings": settings.public_dict(),
        }

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return orch.reload_settings().public_dict()

    @app.put("/api/settings")
    async def update_settings(payload: UpdateSettingsRequest) -> dict[str, Any]:
        settings = orch.reload_settings()
        settings.save_runtime_overrides(payload.model_dump(exclude_none=True))
        return orch.reload_settings().public_dict()

    @app.get("/api/runs")
    async def list_runs() -> dict[str, Any]:
        runs = orch.store.list_runs()
        for r in runs:
            r["is_running"] = orch.is_running(r["run_id"])
        return {"runs": runs}

    @app.post("/api/runs")
    async def create_run(payload: CreateRunRequest) -> dict[str, Any]:
        state = orch.store.create_run(
            company=payload.company,
            ticker=payload.ticker,
            target_return_pct=payload.target_return_pct,
            margin_of_safety_pct=payload.margin_of_safety_pct,
            company_overrides=payload.company_overrides,
            data_mode=payload.data_mode,
        )
        return {
            "run": state,
            "artifacts": orch.store.list_artifacts(state["run_id"]),
        }

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        try:
            state = orch.store.get_state(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return {
            "run": state,
            "is_running": orch.is_running(run_id),
            "artifacts": orch.store.list_artifacts(run_id),
            "recent_events": orch.recent_events(run_id),
            "model_output": orch.store.read_model_output(run_id),
        }

    @app.delete("/api/runs/{run_id}")
    async def delete_run(run_id: str) -> dict[str, Any]:
        if orch.is_running(run_id):
            orch.cancel_run(run_id)
        orch.store.delete_run(run_id)
        return {"deleted": run_id}

    @app.get("/api/runs/{run_id}/metrics")
    async def get_run_metrics(run_id: str) -> dict[str, Any]:
        try:
            orch.store.get_state(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        ledger = build_metrics_ledger(orch.store.run_dir(run_id))
        return ledger

    @app.get("/api/runs/{run_id}/metrics/download")
    async def download_run_metrics(run_id: str) -> PlainTextResponse:
        try:
            orch.store.get_state(run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        ledger = build_metrics_ledger(orch.store.run_dir(run_id))
        md = render_metrics_ledger_markdown(ledger)
        ticker = ledger.get("ticker", "stock")
        return PlainTextResponse(
            content=md,
            headers={"Content-Disposition": f'attachment; filename="{ticker}_metrics_glossary.md"'},
        )

    @app.get("/api/runs/{run_id}/artifacts/{filename}")
    async def get_artifact(run_id: str, filename: str) -> dict[str, Any]:
        try:
            content = orch.store.read_artifact(run_id, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Artifact '{filename}' not found")
        provenance = build_artifact_provenance(
            orch.store.run_dir(run_id),
            filename,
            cache_dir=orch.settings.cache_dir,
            library_dir=orch.library.library_dir,
        )
        return {"filename": filename, "content": content, "provenance": provenance}

    @app.get("/api/runs/{run_id}/artifacts/{filename}/download")
    async def download_artifact(run_id: str, filename: str) -> PlainTextResponse:
        try:
            content = orch.store.read_artifact(run_id, filename)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return PlainTextResponse(
            content=content,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.put("/api/runs/{run_id}/artifacts/{filename}")
    async def save_artifact(run_id: str, filename: str, payload: SaveArtifactRequest) -> dict[str, Any]:
        try:
            info = orch.store.write_artifact(run_id, filename, payload.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"saved": info, "artifacts": orch.store.list_artifacts(run_id)}

    @app.put("/api/runs/{run_id}/stage3-config")
    async def update_stage3_config(run_id: str, payload: Stage3ConfigRequest) -> dict[str, Any]:
        try:
            cfg = orch.store.update_stage3_config(
                run_id=run_id,
                target_return_pct=payload.target_return_pct,
                margin_of_safety_pct=payload.margin_of_safety_pct,
                company_overrides=payload.company_overrides,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return {"stage3_config": cfg}

    @app.post("/api/runs/{run_id}/start")
    async def start_run(run_id: str, payload: StartActionRequest) -> dict[str, Any]:
        try:
            orch.store.get_state(run_id)
            res = orch.start_background(
                run_id,
                action=payload.action,
                stage_id=payload.stage_id,
                data_mode=payload.data_mode,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return res

    @app.get("/api/library")
    async def list_library() -> dict[str, Any]:
        settings = orch.reload_settings()
        items = await orch.library.list_companies(
            ttl_days=settings.data_ttl_days,
            runs_dir=settings.runs_dir,
        )
        return {"ttl_days": settings.data_ttl_days, "companies": items}

    @app.get("/api/library/{ticker}")
    async def get_library_company(ticker: str, check_online: bool = False) -> dict[str, Any]:
        settings = orch.reload_settings()
        orch.library.backfill_from_runs(settings.runs_dir)
        sec = (
            SECEdgarClient(
                settings.sec_user_agent,
                settings.cache_dir,
                library_dir=orch.library.library_dir,
                ticker=ticker,
            )
            if check_online
            else None
        )
        return await orch.library.assess_completeness(
            ticker,
            ttl_days=settings.data_ttl_days,
            check_online=check_online,
            sec_client=sec,
        )

    @app.post("/api/library/{ticker}/check")
    async def check_library_company_online(ticker: str) -> dict[str, Any]:
        settings = orch.reload_settings()
        sec = SECEdgarClient(
            settings.sec_user_agent,
            settings.cache_dir,
            library_dir=orch.library.library_dir,
            ticker=ticker,
        )
        return await orch.library.assess_completeness(
            ticker,
            ttl_days=settings.data_ttl_days,
            check_online=True,
            sec_client=sec,
        )

    @app.delete("/api/library/{ticker}")
    async def delete_library_company(ticker: str) -> dict[str, Any]:
        return orch.library.delete_company(ticker)

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        cancelled = orch.cancel_run(run_id)
        return {"cancelled": cancelled}

    @app.post("/api/runs/{run_id}/run-model")
    async def run_saved_model(run_id: str) -> dict[str, Any]:
        try:
            return await orch.execute_saved_model(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/runs/{run_id}/events")
    async def stream_events(run_id: str, request: Request) -> StreamingResponse:
        q = orch.subscribe(run_id)

        async def _gen():
            try:
                yield f"data: {json.dumps({'type': 'connected', 'run_id': run_id})}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                orch.unsubscribe(run_id, q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/api/data/probe/{ticker}")
    async def probe_public_data(ticker: str) -> dict[str, Any]:
        """Quick connectivity check against SEC EDGAR & FRED for a US ticker."""
        settings = orch.reload_settings()
        sec = SECEdgarClient(
            settings.sec_user_agent,
            settings.cache_dir,
            library_dir=orch.library.library_dir,
            ticker=ticker,
        )
        fred = FREDClient(
            settings.cache_dir,
            api_key=settings.fred_api_key,
            library_dir=orch.library.library_dir,
        )
        company = await sec.lookup_company(ticker)
        yields = await fred.get_discount_rate_benchmarks()
        return {
            "company": company.__dict__,
            "fred_dgs10": yields["series"].get("DGS10", {}).get("latest"),
            "fred_aaa": yields["series"].get("AAA", {}).get("latest"),
        }

    return app


app = create_app()
