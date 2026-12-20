"""FastAPI server for 3d-meshforge jobs, downloads, and WebSocket telemetry."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..demo import build_demo_scene_ply
from ..pipeline import (
    compare_geometries,
    load_point_cloud,
    preprocess_point_cloud,
    run_conversion_pipeline,
    run_tiled_streaming,
    segment_point_cloud,
)
from .jobs import JobManager

ROOT_DIR = Path(__file__).resolve().parents[3]
_env_frontend = os.environ.get("MESHFORGE_FRONTEND_DIR")
FRONTEND_DIR = Path(_env_frontend) if _env_frontend else (ROOT_DIR / "frontend")
if not FRONTEND_DIR.exists() and (Path.cwd() / "frontend").exists():
    FRONTEND_DIR = Path.cwd() / "frontend"
DEFAULT_JOBS_DIR = Path(os.environ.get("MESHFORGE_JOBS_DIR", str(ROOT_DIR / "jobs")))


def _safe_filename(name: str | None, fallback: str) -> str:
    if not name:
        return fallback
    return Path(name).name or fallback


def _save_upload(upload: UploadFile, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        shutil.copyfileobj(upload.file, fh)
    return dest


def create_app(jobs_dir: Optional[Path] = None) -> FastAPI:
    app = FastAPI(title="3d-meshforge API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    manager = JobManager(jobs_dir or DEFAULT_JOBS_DIR)
    app.state.job_manager = manager

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "3d-meshforge"}

    @app.post("/api/jobs/convert", status_code=202)
    async def submit_convert(
        file: UploadFile = File(...),
        algo: str = Form("imls"),
        voxel_size: Optional[float] = Form(None),
        imls_resolution: int = Form(96),
        export_surfels: bool = Form(True),
        streaming: bool = Form(False),
        tile_size: float = Form(2.0),
        segment: bool = Form(False),
        depth: int = Form(9),
        colormap: str = Form("viridis"),
    ) -> JSONResponse:
        job = manager.create_job("convert")
        filename = _safe_filename(file.filename, "input.ply")
        input_path = _save_upload(file, manager.input_dir(job.job_id) / filename)

        def _task(progress_cb) -> dict:
            if streaming:
                res = run_tiled_streaming(
                    input_path,
                    job.output_dir,
                    tile_size=tile_size,
                    algo=algo,
                    depth=min(depth, 8),
                    voxel_size=voxel_size,
                    colormap=colormap,
                    progress_cb=progress_cb,
                )
            else:
                res = run_conversion_pipeline(
                    input_path,
                    job.output_dir,
                    algo=algo,
                    voxel_size=voxel_size,
                    depth=depth,
                    imls_resolution=imls_resolution,
                    export_surfel_cloud=export_surfels,
                    colormap=colormap,
                    progress_cb=progress_cb,
                )

            if segment:
                raw_pcd = load_point_cloud(input_path, colormap=colormap)
                clean_pcd, _ = preprocess_point_cloud(raw_pcd, voxel_size=voxel_size)
                del raw_pcd
                seg_res = segment_point_cloud(
                    clean_pcd,
                    job.output_dir,
                    progress_cb=progress_cb,
                )
                del clean_pcd
                res["segments"] = seg_res
            return res

        manager.run_in_background(job.job_id, _task)
        return JSONResponse(status_code=202, content={"job_id": job.job_id, "status": "queued"})

    @app.post("/api/jobs/demo", status_code=202)
    async def submit_demo(
        imls_resolution: int = Form(88),
        segment: bool = Form(True),
    ) -> JSONResponse:
        job = manager.create_job("convert")
        input_path = manager.input_dir(job.job_id) / "industrial_demo.ply"

        def _task(progress_cb) -> dict:
            build_demo_scene_ply(input_path)
            res = run_conversion_pipeline(
                input_path,
                job.output_dir,
                algo="imls",
                voxel_size=0.035,
                imls_resolution=imls_resolution,
                export_surfel_cloud=True,
                smooth_iterations=2,
                progress_cb=progress_cb,
            )
            if segment:
                raw_pcd = load_point_cloud(input_path)
                clean_pcd, _ = preprocess_point_cloud(raw_pcd, voxel_size=0.04)
                del raw_pcd
                res["segments"] = segment_point_cloud(
                    clean_pcd,
                    job.output_dir,
                    progress_cb=progress_cb,
                )
                del clean_pcd
            return res

        manager.run_in_background(job.job_id, _task)
        return JSONResponse(status_code=202, content={"job_id": job.job_id, "status": "queued"})

    @app.post("/api/jobs/compare", status_code=202)
    async def submit_compare(
        reference: UploadFile = File(...),
        target: UploadFile = File(...),
        tolerance_mm: float = Form(10.0),
        voxel_size: Optional[float] = Form(None),
    ) -> JSONResponse:
        job = manager.create_job("compare")
        in_dir = manager.input_dir(job.job_id)
        ref_path = _save_upload(reference, in_dir / _safe_filename(reference.filename, "ref.ply"))
        tgt_path = _save_upload(target, in_dir / _safe_filename(target.filename, "target.ply"))

        def _task(progress_cb) -> dict:
            return compare_geometries(
                ref_path,
                tgt_path,
                job.output_dir,
                tolerance_mm=tolerance_mm,
                preprocess_voxel=voxel_size,
                progress_cb=progress_cb,
            )

        manager.run_in_background(job.job_id, _task)
        return JSONResponse(status_code=202, content={"job_id": job.job_id, "status": "queued"})

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return rec.to_dict()

    @app.get("/api/jobs/{job_id}/files/{filename}")
    async def download_job_file(job_id: str, filename: str) -> FileResponse:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if Path(filename).name != filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = (rec.output_dir / filename).resolve()
        base = rec.output_dir.resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path=str(target), filename=filename)

    @app.websocket("/api/ws/jobs/{job_id}")
    async def job_telemetry_ws(websocket: WebSocket, job_id: str) -> None:
        rec = manager.get(job_id)
        if rec is None:
            await websocket.close(code=4404, reason="Job not found")
            return
        await websocket.accept()
        loop = asyncio.get_running_loop()
        queue = manager.subscribe(job_id, loop)
        try:
            current = rec.to_dict()
            await websocket.send_json(current)
            if current["status"] in {"completed", "failed"}:
                return
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)
                if msg.get("status") in {"completed", "failed"}:
                    return
        except WebSocketDisconnect:
            pass
        finally:
            manager.unsubscribe(job_id, queue)

    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
