"""Private PriviScan HTTP adapter. Run only on loopback behind server/scanner.ts.

Uploaded documents and results live in an OS temporary directory and RAM, never
in the web public directory. Both opaque file capabilities AND an HttpOnly
session cookie are required. A restart invalidates every previous capability.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import signal
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from backend.analyze import analyze_image, analyze_pdf
from backend.detection import ai_detector
from backend.ocr.detector import warm_up
from backend.pdf_redaction import redact_pdf
from backend.protection import SUPPORTED_METHODS, protect_image, _normalize_box
from backend.web_files import (
    MAX_DOWNLOAD_BYTES, MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, MAX_PDF_PAGES,
    MAX_UPLOAD_BYTES, generate_sample, has_real_box, inspect_upload,
    make_preview, safe_name,
)
from backend.web_store import RETENTION_SECONDS, ScanSession, TransientStore

logger = logging.getLogger("priviscan.api")
COOKIE = "priviscan_session"
TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
# Bound expensive OCR/vision work, rather than allowing concurrent 50MB jobs.
PROCESSING = threading.BoundedSemaphore(1)


class BodyLimitMiddleware:
    """Enforce the multipart envelope limit even for chunked bodies."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        limit = MAX_UPLOAD_BYTES + 1024 * 1024
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(scope, receive, send)
        if length > limit:
            return await JSONResponse({"detail": "Upload exceeds the 50MB file limit."}, status_code=413)(scope, receive, send)
        consumed = 0

        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > limit:
                    raise HTTPException(413, "Upload exceeds the 50MB file limit.")
            return message

        await self.app(scope, limited_receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = TransientStore()
    try:
        await run_in_threadpool(warm_up)
        app.state.ocr_available = True
    except Exception:
        app.state.ocr_available = False
    app.state.started_at = time.time()

    async def reaper():
        while True:
            await asyncio.sleep(2)
            parent = os.environ.get("PRIVISCAN_PARENT_PID")
            if parent and os.getppid() != int(parent):
                os.kill(os.getpid(), signal.SIGTERM)
            await run_in_threadpool(app.state.store.cleanup)

    task = asyncio.create_task(reaper())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await run_in_threadpool(app.state.store.close)


app = FastAPI(title="PriviScan private scanner", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(BodyLimitMiddleware)


@app.middleware("http")
async def session_and_privacy(request: Request, call_next):
    internal_key = os.environ.get("PRIVISCAN_INTERNAL_KEY")
    if internal_key and not secrets.compare_digest(request.headers.get("x-priviscan-internal-key", ""), internal_key):
        return JSONResponse({"detail": "Scanner access denied."}, status_code=403)
    owner = request.cookies.get(COOKIE, "")
    fresh = not TOKEN_RE.fullmatch(owner)
    if fresh:
        owner = secrets.token_urlsafe(32)
    request.state.owner = owner
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    if fresh:
        response.set_cookie(COOKIE, owner, max_age=RETENTION_SECONDS,
                            httponly=True, samesite="strict", path="/api/scanner")
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_request, _exc):
    return JSONResponse({"detail": "Missing or invalid form fields. Upload a file using the 'file' field."}, status_code=422)


@app.exception_handler(Exception)
async def unexpected_error(_request, exc):
    logger.warning("Scanner operation failed (%s)", type(exc).__name__)
    return JSONResponse({"detail": "The scanner could not process this document. Try a different file."}, status_code=500)


def store(request: Request) -> TransientStore:
    return request.app.state.store


def engine_info() -> dict:
    enabled = ai_detector.USE_GLINER and ai_detector._GLINER_MODEL is not None
    return {
        "ocr": "Tesseract 5 / pytesseract (English)",
        "ocr_adapter": "tesseract", "ocr_model_downloads": False,
        "text_detection": "original PriviScan rules" + (" + GLiNER" if enabled else " (GLiNER optional, not active)"),
        "gliner_active": enabled,
        "vision": "original OpenCV Haar face + QR detectors",
        "risk_scoring": "original PriviScan impact × likelihood, aggregate + linkability",
    }


@app.get("/api/scanner/status")
def status(request: Request):
    ready = bool(getattr(request.app.state, "ocr_available", False))
    return JSONResponse({
        "status": "ready" if ready else "unavailable", "ready": ready,
        "engine": engine_info(),
        "message": "Scanner ready." if ready else "Tesseract OCR is unavailable. Install the server runtime dependencies.",
        "limits": {"upload_mb": 50, "download_mb": 32, "pdf_pages": MAX_PDF_PAGES,
                   "image_megapixels": MAX_IMAGE_PIXELS / 1_000_000,
                   "image_max_side": MAX_IMAGE_SIDE, "retention_seconds": RETENTION_SECONDS},
        "methods": sorted(SUPPORTED_METHODS), "modes": ["automatic", "manual"],
    }, status_code=200 if ready else 503)


def protectable(detection: dict, metadata: dict, file_type: str) -> bool:
    if not has_real_box(detection):
        return False
    if file_type == "IMAGE":
        return _normalize_box(detection.get("box"), (metadata["image_height"], metadata["image_width"])) is not None
    page = detection.get("page", 1)
    if not isinstance(page, int) or page < 1 or page > len(metadata["page_sizes"]):
        return False
    size = metadata["page_sizes"][page - 1]
    for box in detection.get("boxes") or [detection.get("box")]:
        if box and len(box) == 4:
            x0, y0, x1, y1 = box
            if min(x1, size["width"]) > max(0, x0) and min(y1, size["height"]) > max(0, y0):
                return True
    return False


def analyze_session(session: ScanSession, uploaded: Path) -> dict:
    if not PROCESSING.acquire(blocking=False):
        raise HTTPException(429, "Scanner is busy. Please try again in a moment.")
    try:
        with session.lock:
            source, file_type, metadata = inspect_upload(uploaded)
            session.source, session.file_type = source, file_type
            try:
                result = analyze_pdf(source, verbose=False) if file_type == "PDF" else analyze_image(str(source), verbose=False)
            except Exception as exc:
                logger.warning("Document analysis failed (%s)", type(exc).__name__)
                raise HTTPException(422, "Analysis failed. Check that the file is readable and try again.") from exc
            # Never return internal paths, even though the original CLI results have them.
            result.pop("image_path", None)
            result["file_name"] = session.original_name
            result["final_risk_score"] = result.get("final_risk_score", result.get("risk_score", 0))
            for index, detection in enumerate(result.get("detections", [])):
                detection["index"] = index
                detection["page"] = int(detection.get("page", 1) or 1)
                detection["protectable"] = protectable(detection, metadata, file_type)
            result.update(metadata)
            result.update(source_filename=session.token, original_name=session.original_name,
                          file_type=file_type, preview_url=f"/api/scanner/preview/{session.token}",
                          engine=engine_info(), expires_at=int(session.expires_at),
                          retention_seconds=RETENTION_SECONDS,
                          warnings=["Automated detection can miss sensitive information. Review the original before sharing.",
                                    "OCR uses English Tesseract with line-level boxes; selecting a hit can protect its entire line.",
                                    "Use blackout or replacement modes for sensitive secrets; blur is visual obscuring, not a guarantee against inference."])
            session.result = result
            if uploaded != source:
                uploaded.unlink(missing_ok=True)
            return result
    finally:
        PROCESSING.release()


@app.post("/api/scanner/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    if not request.app.state.ocr_available:
        raise HTTPException(503, "Scanner OCR runtime is unavailable.")
    session = store(request).create(request.state.owner, safe_name(file.filename))
    uploaded = session.directory / "upload.bin"
    try:
        size = 0
        with uploaded.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Upload exceeds the 50MB file limit.")
                output.write(chunk)
        if size == 0:
            raise HTTPException(422, "The uploaded file is empty.")
        return await run_in_threadpool(analyze_session, session, uploaded)
    except BaseException:
        await run_in_threadpool(store(request).remove, session)
        raise
    finally:
        await file.close()


def parse_indices(raw: str, total: int) -> list[int]:
    try:
        values = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "selected_indices must be a JSON array of detection indices.") from exc
    if not isinstance(values, list) or len(values) > total or any(
        type(i) is not int or i < 0 or i >= total for i in values
    ):
        raise HTTPException(422, "selected_indices contains an invalid detection index.")
    return sorted(set(values))


def protect_session(session: ScanSession, mode: str, method: str, raw_indices: str) -> dict:
    if not PROCESSING.acquire(blocking=False):
        raise HTTPException(429, "Scanner is busy. Please try again in a moment.")
    try:
        with session.lock:
            if not session.source or not session.source.is_file():
                raise HTTPException(404, "File not found or expired. Upload it again.")
            detections = session.result.get("detections", [])
            indices = parse_indices(raw_indices, len(detections))
            if mode == "manual" and not indices:
                raise HTTPException(422, "Select at least one detection for manual protection.")
            selected = detections if mode == "automatic" else [detections[i] for i in indices]
            valid = [d for d in selected if d.get("protectable")]
            if not valid:
                raise HTTPException(422, "No valid redactions. Selected detections have no usable location.")
            if len(session.downloads) >= 20:
                raise HTTPException(429, "This scan has reached its export limit. Discard it and scan again.")
            download_token = secrets.token_urlsafe(32)
            pdf = session.file_type == "PDF"
            destination = session.directory / (download_token + (".pdf" if pdf else ".png"))
            try:
                if pdf:
                    output = redact_pdf(session.source, destination, valid, mode="automatic", method=method)
                    applied = output["redactions_applied"]
                else:
                    protect_image(str(session.source), valid, mode="automatic", method=method,
                                  output_path=str(destination))
                    applied = len(valid)
                if destination.stat().st_size >= MAX_DOWNLOAD_BYTES:
                    raise HTTPException(413, "Protected download exceeds 32MB. Use a smaller document or a non-blur method.")
                name = safe_name(Path(session.original_name).stem) + "_protected" + destination.suffix
                mime = "application/pdf" if pdf else "image/png"
                session.downloads[download_token] = (destination, name, mime)
            except HTTPException:
                destination.unlink(missing_ok=True)
                raise
            except Exception as exc:
                destination.unlink(missing_ok=True)
                logger.warning("Protection failed (%s)", type(exc).__name__)
                raise HTTPException(422, "Protection could not be applied to this document. Try a different method.") from exc
            return {"download_url": f"/api/scanner/download/{download_token}", "filename": name,
                    "download_filename": download_token, "redactions_applied": applied,
                    "selected_detections": len(selected), "detections_skipped": len(selected) - len(valid),
                    "mode": mode, "method": method, "file_type": session.file_type,
                    "secure_redaction": method != "blur", "original_content_removed": True,
                    "expires_at": int(session.expires_at), "size_bytes": destination.stat().st_size}
    finally:
        PROCESSING.release()


@app.post("/api/scanner/protect")
def protect(request: Request, source_filename: str = Form(...), mode: str = Form("automatic"),
            method: str = Form("blackout"), selected_indices: str = Form("[]")):
    mode, method = mode.strip().lower(), method.strip().lower()
    if mode not in {"automatic", "manual"}:
        raise HTTPException(422, "mode must be automatic or manual.")
    if method not in SUPPORTED_METHODS:
        raise HTTPException(422, "method must be blur, blackout, star, hashtag, or random_alphabet.")
    session = store(request).get(request.state.owner, source_filename)
    # Client-supplied detections or boxes are intentionally never read.
    return protect_session(session, mode, method, selected_indices)


@app.get("/api/scanner/preview/{source_filename}")
def preview(request: Request, source_filename: str):
    session = store(request).get(request.state.owner, source_filename)
    with session.lock:
        if not session.source or not session.source.is_file():
            raise HTTPException(404, "Preview not found or expired.")
        return Response(make_preview(session.source, session.file_type), media_type="image/png")


def download_response(path: Path, name: str, mime: str) -> Response:
    if not path.is_file():
        raise HTTPException(404, "Download not found or expired.")
    if path.stat().st_size >= MAX_DOWNLOAD_BYTES:
        raise HTTPException(413, "Download exceeds the 32MB limit.")
    # Read bounded bytes while holding the session lock, so discard cannot race FileResponse.
    return Response(path.read_bytes(), media_type=mime, headers={
        "Content-Disposition": f"attachment; filename=\"priviscan{path.suffix}\"; filename*=UTF-8''{quote(name)}"
    })


@app.get("/api/scanner/download/{filename}")
def download(request: Request, filename: str):
    session, path, name, mime = store(request).get_download(request.state.owner, filename)
    with session.lock:
        return download_response(path, name, mime)


@app.post("/api/scanner/discard")
def discard(request: Request, source_filename: str = Form(...)):
    session = store(request).get(request.state.owner, source_filename)
    store(request).remove(session)
    return {"discarded": True}


@app.get("/api/scanner/sample")
def sample(request: Request):
    session = store(request).create(request.state.owner, "priviscan_fictional_sample.pdf")
    try:
        path = session.directory / "sample.pdf"
        generate_sample(path)
        response = download_response(path, session.original_name, "application/pdf")
        response.headers["X-PriviScan-Sample"] = "fictional"
        return response
    finally:
        # The generated sample is transient even within the one-hour retention window.
        store(request).remove(session)
