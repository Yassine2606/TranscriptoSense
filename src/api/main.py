"""FastAPI application for TranscriptoSense."""
from __future__ import annotations

import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel

from src.core.config import get_config
from src.core.models import PipelineResult
from src.core.pipeline import TranscriptoPipeline

# Initialize FastAPI app
app = FastAPI(
    title="TranscriptoSense API",
    description="Automatic transcription and semantic analysis of multilingual audio",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global config and storage
config = get_config()
TEMP_DIR = Path(config.server.temp_dir)
RESULTS_DIR = Path(config.server.results_dir)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Job storage (in-memory for demo, use Redis/DB in production)
jobs: dict[str, PipelineResult] = {}


# Request/Response models
class TranscribeRequest(BaseModel):
    """Request for transcription."""

    complexity_level: str = "silver"
    language: Optional[str] = None


class AnalyzeRequest(BaseModel):
    """Request for semantic analysis."""

    job_id: str
    query: Optional[str] = None


class PipelineRequest(BaseModel):
    """Request for full pipeline."""

    complexity_level: str = "silver"
    language: Optional[str] = None
    query: Optional[str] = None
    run_semantic: bool = True


class ExportRequest(BaseModel):
    """Request for export."""

    job_id: str
    formats: list[str] = ["json"]


class JobStatus(BaseModel):
    """Job status response."""

    job_id: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    processing_time: float = 0.0
    errors: list[str] = []


@app.get("/")
async def root() -> dict:
    """Root endpoint."""
    return {
        "name": "TranscriptoSense API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/api/v1/health")
async def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/api/v1/complexity-levels")
async def get_complexity_levels() -> dict:
    """Get available complexity levels."""
    levels = {}
    for name, level_config in config.levels.items():
        levels[name] = {
            "description": level_config.description,
            "features": {
                "diarization": level_config.audio.diarization_enabled,
                "sentiment": level_config.semantic.sentiment_analysis,
                "summarization": level_config.semantic.summarization,
                "relation_extraction": level_config.semantic.relation_extraction,
            },
        }
    return {"levels": levels, "default": config.default_level}


@app.post("/api/v1/transcribe")
async def transcribe_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    complexity_level: str = Query("silver"),
    language: Optional[str] = Query(None),
) -> dict:
    """
    Transcribe an audio file.

    Args:
        file: Audio file to transcribe
        complexity_level: Pipeline complexity level
        language: Force specific language

    Returns:
        Job information with job_id
    """
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    # Check file size
    max_size = config.server.max_file_size_mb * 1024 * 1024
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {config.server.max_file_size_mb}MB",
        )

    # Save file
    job_id = str(uuid.uuid4())
    file_path = TEMP_DIR / f"{job_id}_{file.filename}"

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Create initial job entry
    job = PipelineResult(
        job_id=job_id,
        status="queued",
        audio_file=file.filename,
        complexity_level=complexity_level,
    )
    jobs[job_id] = job

    # Run transcription in background
    background_tasks.add_task(
        _run_transcription,
        job_id=job_id,
        file_path=str(file_path),
        complexity_level=complexity_level,
        language=language,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Transcription started",
    }


@app.post("/api/v1/analyze")
async def analyze_transcription(request: AnalyzeRequest) -> dict:
    """
    Run semantic analysis on existing transcription.

    Args:
        request: Analysis request with job_id

    Returns:
        Analysis results
    """
    if request.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[request.job_id]

    if job.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not ready. Current status: {job.status}",
        )

    if not job.transcription:
        raise HTTPException(status_code=400, detail="No transcription available")

    # Run semantic analysis
    pipeline = TranscriptoPipeline(complexity_level=job.complexity_level)
    semantic_result = pipeline.analyze(job.transcription, query=request.query)

    job.semantic = semantic_result

    return {
        "job_id": request.job_id,
        "semantic": semantic_result.model_dump(),
    }


@app.post("/api/v1/pipeline")
async def run_full_pipeline(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    complexity_level: str = Query("silver"),
    language: Optional[str] = Query(None),
    query: Optional[str] = Query(None),
    run_semantic: bool = Query(True),
) -> dict:
    """
    Run full pipeline (transcription + semantic analysis).

    Args:
        file: Audio file
        complexity_level: Pipeline complexity level
        language: Force specific language
        query: Query for query-focused summarization
        run_semantic: Whether to run semantic analysis

    Returns:
        Job information
    """
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    # Save file
    job_id = str(uuid.uuid4())
    file_path = TEMP_DIR / f"{job_id}_{file.filename}"

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Create job
    job = PipelineResult(
        job_id=job_id,
        status="queued",
        audio_file=file.filename,
        complexity_level=complexity_level,
    )
    jobs[job_id] = job

    # Run pipeline in background
    background_tasks.add_task(
        _run_pipeline,
        job_id=job_id,
        file_path=str(file_path),
        complexity_level=complexity_level,
        language=language,
        query=query,
        run_semantic=run_semantic,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Pipeline started",
    }


@app.get("/api/v1/status/{job_id}")
async def get_job_status(job_id: str) -> JobStatus:
    """Get status of a job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    return JobStatus(
        job_id=job_id,
        status=job.status,
        created_at=job.created_at,
        completed_at=job.completed_at,
        processing_time=job.processing_time,
        errors=job.errors,
    )


@app.get("/api/v1/result/{job_id}")
async def get_job_result(job_id: str) -> dict:
    """Get full result of a completed job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    if job.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not completed. Status: {job.status}",
        )

    return job.model_dump()


@app.post("/api/v1/export/{job_id}")
async def export_result(
    job_id: str,
    formats: list[str] = Query(["json"]),
) -> dict:
    """
    Export job results to various formats.

    Args:
        job_id: Job ID
        formats: List of formats (json, docx, pdf, csv, ics)

    Returns:
        Dictionary with download URLs
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    if job.status != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")

    # Export
    from src.export.exporter import Exporter

    exporter = Exporter(output_dir=str(RESULTS_DIR))
    export_paths = exporter.export(job, formats=formats)

    return {
        "job_id": job_id,
        "files": {fmt: f"/api/v1/download/{job_id}/{fmt}" for fmt in export_paths.keys()},
    }


@app.get("/api/v1/download/{job_id}/{format}")
async def download_export(job_id: str, format: str) -> FileResponse:
    """Download exported file."""
    # Find file
    for ext in [".json", ".docx", ".pdf", ".csv", ".ics"]:
        if format.lower() in ext or ext.replace(".", "") == format.lower():
            file_path = RESULTS_DIR / f"{job_id}{ext}"
            if file_path.exists():
                return FileResponse(
                    path=str(file_path),
                    filename=f"transcriptosense_{job_id}{ext}",
                    media_type="application/octet-stream",
                )

    raise HTTPException(status_code=404, detail="Export not found")


# Background task functions
async def _run_transcription(
    job_id: str,
    file_path: str,
    complexity_level: str,
    language: Optional[str],
) -> None:
    """Background task for transcription."""
    job = jobs[job_id]
    job.status = "processing"

    try:
        pipeline = TranscriptoPipeline(complexity_level=complexity_level)
        result = pipeline.transcribe(file_path)

        job.transcription = result
        job.status = "completed"
        job.completed_at = datetime.utcnow()

    except Exception as e:
        logger.error(f"Transcription failed for job {job_id}: {e}")
        job.status = "failed"
        job.errors.append(str(e))

    finally:
        # Cleanup temp file
        try:
            os.unlink(file_path)
        except Exception:
            pass


async def _run_pipeline(
    job_id: str,
    file_path: str,
    complexity_level: str,
    language: Optional[str],
    query: Optional[str],
    run_semantic: bool,
) -> None:
    """Background task for full pipeline."""
    job = jobs[job_id]
    job.status = "processing"

    try:
        pipeline = TranscriptoPipeline(complexity_level=complexity_level)
        result = pipeline.process(
            audio_path=file_path,
            run_transcription=True,
            run_semantic=run_semantic,
            query=query,
        )

        job.transcription = result.transcription
        job.semantic = result.semantic
        job.processing_time = result.processing_time
        job.status = "completed"
        job.completed_at = datetime.utcnow()

    except Exception as e:
        logger.error(f"Pipeline failed for job {job_id}: {e}")
        job.status = "failed"
        job.errors.append(str(e))

    finally:
        # Cleanup temp file
        try:
            os.unlink(file_path)
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=True,
    )
