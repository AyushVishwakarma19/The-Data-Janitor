"""FastAPI entrypoint for The Data Janitor."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Literal, Optional
from urllib.parse import quote

from fastapi import (
    APIRouter, BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from .config import get_settings
from .database import DEFAULT_CLIENT_ID, Database
from .models import (
    ChatRequest,
    ChatResponse,
    CleaningRecipe,
    GridQueryResponse,
    ManualOperationRequest,
    ProcessingStageInfo,
    SessionOverview,
    SessionSummary,
    SystemMetrics,
    WorkbookInspectResponse,
    WorksheetInfo,
)
from .orchestrator import SessionManager
from .profiler import inspect_xlsx_workbook

settings = get_settings()
db = Database(settings.resolved_database_path)
manager = SessionManager(settings, db)


async def _periodic_session_cleanup_loop() -> None:
    while True:
        await asyncio.sleep(3600)
        try:
            manager.cleanup_expired_sessions()
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        manager.cleanup_expired_sessions()
    except Exception:
        pass
    cleanup_task = asyncio.create_task(_periodic_session_cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


app = FastAPI(
    title="The Data Janitor API",
    description="Autonomous AI-powered data cleaning platform backend.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def api_access_token_guard(request: Request, call_next: Any) -> Response:
    expected = (settings.api_access_token or "").strip()
    if expected and request.method != "OPTIONS" and request.url.path.startswith("/api/"):
        auth_header = (request.headers.get("authorization") or "").strip()
        bearer_token = (
            auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        )
        api_key_header = (request.headers.get("x-api-key") or "").strip()
        supplied = bearer_token or api_key_header
        if not supplied or not hmac.compare_digest(supplied, expected):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: valid Bearer token or X-API-Key required."},
            )
    response = await call_next(request)
    # History and metrics share URLs across clients. Keep session responses out of shared caches.
    if request.url.path.startswith("/api/sessions") or request.url.path == "/api/metrics":
        response.headers["Cache-Control"] = "private, no-store"
    return response


# Registered after auth guard so CORS headers wrap all responses including 401 errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Client-ID", "Last-Event-ID"],
)


async def _get_client_id(request: Request, x_client_id: Optional[str] = Header(None)) -> str:
    client_id = (x_client_id or "").strip()
    # EventSource and native download links cannot attach a custom header.
    if not client_id and request.method == "GET" and request.url.path.endswith(
        ("/stream", "/export", "/report", "/recipe")
    ):
        client_id = request.query_params.get("client_id", "").strip()
    return client_id or DEFAULT_CLIENT_ID


def _require_owned_session(session_id: str, client_id: str = Depends(_get_client_id)) -> Dict[str, Any]:
    sess = db.get_session(session_id, client_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    return sess


session_router = APIRouter(
    prefix="/api/sessions/{session_id}",
    dependencies=[Depends(_require_owned_session)],
)


def _session_to_summary(sess: Dict[str, Any]) -> SessionSummary:
    return manager.build_session_summary(sess)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "ai_configured": settings.is_ai_configured,
        "ai_provider": settings.ai_provider,
        "ai_model": settings.ai_model,
        "max_file_size_mb": settings.max_file_size_mb,
        "max_upload_mb": settings.max_upload_mb,
        "max_rows": settings.max_rows,
        "session_retention_hours": settings.session_retention_hours,
        "auth_required": bool((settings.api_access_token or "").strip()),
    }


@app.get("/api/metrics", response_model=SystemMetrics)
def get_system_metrics(client_id: str = Depends(_get_client_id)) -> SystemMetrics:
    return manager.get_system_metrics(client_id)


@app.post("/api/inspect-workbook", response_model=WorkbookInspectResponse)
async def inspect_workbook(file: UploadFile = File(...)) -> WorkbookInspectResponse:
    raw_bytes = await file.read()
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower().lstrip(".")
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds the {settings.max_file_size_mb} MB limit.",
        )
    if ext != "xlsx":
        return WorkbookInspectResponse(filename=filename, is_xlsx=False, sheets=[])

    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        sheets_raw = inspect_xlsx_workbook(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to inspect workbook: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    return WorkbookInspectResponse(
        filename=filename,
        is_xlsx=True,
        sheets=[WorksheetInfo.model_validate(s) for s in sheets_raw],
    )


async def _handle_dataset_upload(
    background_tasks: BackgroundTasks,
    file: UploadFile,
    sheets: Optional[str],
    recipe: Optional[str],
    recipe_file: Optional[UploadFile],
    client_id: str,
) -> Dict[str, Any]:
    raw_bytes = await file.read()

    parsed_sheets: Optional[List[str]] = None
    if sheets is not None and sheets.strip():
        try:
            loaded_s = json.loads(sheets)
            if isinstance(loaded_s, list):
                parsed_sheets = [s for s in loaded_s if isinstance(s, str) and s]
            elif isinstance(loaded_s, str) and loaded_s.strip():
                parsed_sheets = [loaded_s]
            else:
                raise HTTPException(status_code=400, detail="Select at least one worksheet.")
        except json.JSONDecodeError:
            parsed_sheets = [s.strip() for s in sheets.split(",") if s.strip()]
        if not parsed_sheets:
            raise HTTPException(status_code=400, detail="Select at least one worksheet.")

    parsed_recipe: Optional[CleaningRecipe] = None
    if recipe_file is not None or recipe is not None:
        try:
            raw_rules = (await recipe_file.read()).decode("utf-8-sig") if recipe_file else recipe
            parsed_recipe = CleaningRecipe.model_validate_json(raw_rules or "")
            if "operations" not in parsed_recipe.model_fields_set or parsed_recipe.schema_version != "1.0":
                raise ValueError("Missing operations or unsupported rules version.")
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid cleaning rules. Choose a UTF-8 JSON file saved with Export Rules (.json).",
            ) from exc

    try:
        session_id = manager.initialize_upload(
            file.filename or "",
            raw_bytes,
            sheets=parsed_sheets,
            recipe=parsed_recipe,
            client_id=client_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read uploaded dataset: {exc}") from exc

    background_tasks.add_task(manager.run_cleaning_pipeline, session_id)
    return {"session_id": session_id, "status": "queued"}


@app.post("/api/sessions/upload")
async def upload_dataset(
    background_tasks: BackgroundTasks,
    client_id: str = Depends(_get_client_id),
    file: UploadFile = File(...),
    sheets: Optional[str] = Form(None),
    recipe: Optional[str] = Form(None),
    recipe_file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    return await _handle_dataset_upload(background_tasks, file, sheets, recipe, recipe_file, client_id)


@app.post("/api/upload")
async def upload_dataset_alias(
    background_tasks: BackgroundTasks,
    client_id: str = Depends(_get_client_id),
    file: UploadFile = File(...),
    sheets: Optional[str] = Form(None),
    recipe: Optional[str] = Form(None),
    recipe_file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    return await _handle_dataset_upload(background_tasks, file, sheets, recipe, recipe_file, client_id)


@session_router.get("/status", response_model=ProcessingStageInfo)
def get_session_status(session_id: str, sess: Dict[str, Any] = Depends(_require_owned_session)) -> ProcessingStageInfo:
    return ProcessingStageInfo(
        session_id=session_id,
        status=sess["status"],
        stage_index=int(sess.get("stage_index") or 1),
        stage_name=sess.get("stage_name") or "Reading dataset",
        progress_pct=int(sess.get("progress_pct") or 0),
        ai_mode=sess.get("ai_mode") or "pending",
        ai_notice=sess.get("ai_notice") or "",
        error=sess.get("error_message"),
    )


@session_router.get("/stream")
async def stream_session_progress(
    session_id: str, request: Request, client_id: str = Depends(_get_client_id)
) -> StreamingResponse:
    def _build_payload(sess: Dict[str, Any]) -> Dict[str, Any]:
        stage_idx = int(sess.get("stage_index") or 1)
        progress = int(sess.get("progress_pct") or 0)
        return {
            "session_id": session_id,
            "status": sess["status"],
            "stage": stage_idx,
            "stage_index": stage_idx,
            "stage_name": sess.get("stage_name") or "Reading dataset",
            "progress": progress,
            "progress_pct": progress,
            "ai_mode": sess.get("ai_mode") or "pending",
            "ai_notice": sess.get("ai_notice") or "",
            "error": sess.get("error_message"),
        }

    async def event_generator() -> AsyncIterator[str]:
        evt = manager.register_stage_listener(session_id)
        last_serialized = ""
        try:
            while True:
                if await request.is_disconnected():
                    break
                cur = db.get_session(session_id, client_id)
                if not cur:
                    break
                payload = _build_payload(cur)
                serialized = json.dumps(payload)
                if serialized != last_serialized:
                    yield f"data: {serialized}\n\n"
                    last_serialized = serialized
                if payload["status"] in ("completed", "failed"):
                    break
                evt.clear()
                try:
                    await asyncio.wait_for(evt.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
        finally:
            manager.unregister_stage_listener(session_id, evt)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/sessions", response_model=List[SessionSummary])
def list_sessions(client_id: str = Depends(_get_client_id)) -> List[SessionSummary]:
    return [_session_to_summary(s) for s in db.list_sessions(client_id)]


@session_router.get("", response_model=SessionOverview)
def get_session_overview(
    session_id: str,
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    try:
        return manager.build_session_overview(session_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/operations", response_model=SessionOverview)
def apply_manual_operation(
    session_id: str,
    req: ManualOperationRequest,
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    try:
        return manager.apply_manual_operation(session_id, req, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/undo", response_model=SessionOverview)
def undo_session_operation(
    session_id: str,
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    try:
        return manager.undo_manual_operation(session_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/redo", response_model=SessionOverview)
def redo_session_operation(
    session_id: str,
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    try:
        return manager.redo_manual_operation(session_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/flags/{flag_id}/dismiss", response_model=SessionOverview)
def dismiss_session_flag(
    session_id: str,
    flag_id: str,
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    try:
        return manager.dismiss_flag(session_id, flag_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/flags/dismiss-all", response_model=SessionOverview)
def dismiss_all_session_flags(
    session_id: str,
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    try:
        return manager.dismiss_all_flags(session_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/abbreviations/dismiss", response_model=SessionOverview)
def dismiss_session_abbreviation(
    session_id: str,
    payload: Dict[str, str],
    sheet: Optional[str] = Query(None),
) -> SessionOverview:
    suggestion_id = str((payload or {}).get("suggestion_id") or "").strip()
    if not suggestion_id:
        raise HTTPException(status_code=400, detail="suggestion_id is required.")
    try:
        return manager.dismiss_abbreviation(session_id, suggestion_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.delete("")
def delete_session(session_id: str) -> Dict[str, str]:
    import shutil

    shutil.rmtree(manager.session_dir(session_id), ignore_errors=True)
    db.delete_session(session_id)
    for k in list(manager._abbr_cache.keys()):
        if k == session_id or k.startswith(f"{session_id}::"):
            manager._abbr_cache.pop(k, None)
    return {"status": "deleted"}


@session_router.get("/grid", response_model=GridQueryResponse)
def get_session_grid(
    session_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=10, le=500),
    search: str = Query(""),
    sort_by: Optional[str] = Query(None),
    sort_dir: str = Query("asc"),
    filter_mode: str = Query("all"),
    filter_col: Optional[str] = Query(None),
    sheet: Optional[str] = Query(None),
) -> GridQueryResponse:
    try:
        return manager.query_grid(
            session_id=session_id,
            page=page,
            page_size=page_size,
            search=search,
            sort_by=sort_by,
            sort_dir=sort_dir,
            filter_mode=filter_mode,
            filter_col=filter_col,
            sheet_name=sheet,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.post("/chat", response_model=ChatResponse)
async def chat_with_dataset(
    session_id: str,
    req: ChatRequest,
    sheet: Optional[str] = Query(None),
) -> ChatResponse:
    try:
        return await manager.ask_assistant(session_id, req.question, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@session_router.get("/export")
def export_cleaned_dataset(
    session_id: str,
    format: Optional[str] = Query(None, pattern="^(csv|xlsx|parquet|json)$"),
    sheet: Optional[str] = Query(None),
) -> FileResponse:
    try:
        out_path, export_name, media_type = manager.export_cleaned_file(
            session_id, export_format=format, sheet_name=sheet
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(path=str(out_path), filename=export_name, media_type=media_type)


@session_router.get("/report")
def download_cleaning_report(
    session_id: str,
    format: str = Query("md", pattern="^(md|json)$"),
    sheet: Optional[str] = Query(None),
) -> Response:
    try:
        content, report_name, media_type = manager.generate_cleaning_report(
            session_id, report_format=format, sheet_name=sheet
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(report_name)}"},
    )


@session_router.get("/recipe")
def download_cleaning_recipe(
    session_id: str,
    sheet: Optional[str] = Query(None),
) -> Response:
    try:
        content, recipe_name = manager.export_cleaning_recipe(session_id, sheet_name=sheet)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(recipe_name)}"},
    )


app.include_router(session_router)


@app.get("/api/sample-datasets/{sample_name}")
def download_sample_dataset(
    sample_name: str,
    response: Response,
    file_format: Optional[Literal["csv", "xlsx"]] = Query(None, alias="format"),
) -> Dict[str, str]:
    """Generate fresh upload content without creating a session until the usual upload."""
    if sample_name not in {"random", "hr_messy"}:
        raise HTTPException(status_code=404, detail="Sample dataset not found.")
    filename, data = manager.generate_sample(sample_name, file_format)
    response.headers["Cache-Control"] = "no-store"
    if filename.endswith(".xlsx"):
        return {"filename": filename, "content": base64.b64encode(data).decode("ascii"), "encoding": "base64"}
    return {"filename": filename, "content": data.decode("utf-8")}
