"""FastAPI + WebSocket server for the ExamGuard CV Proctoring & Integrity UI.

Wires together every component of `exam_monitor`:
  - MonitoringService & MonitoringRegistry (session binding, start/stop, LiveSnapshot)
  - Camera preflight (camera_probe.check_camera)
  - Face detectors (Haar, YuNet) with bounding boxes & confidence scores
  - Identity verification (IdentityVerifier: SFace / spatial_hist / LBPH)
  - Policy-driven evidence frame storage (FrameStore / BufferedFrameStore)
  - EventBus + JsonlSink + real-time WebSocket event streaming
  - HealthMonitor real-time diagnostics
  - Post-session & live AccuracyReport, DataSufficiency, Uncertainty, DetectionIntervals

Run with:
    python ui_server.py
    # or: uvicorn ui_server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from exam_monitor.accuracy_report import AccuracyReport, compute_accuracy, compute_accuracy_from_events
from exam_monitor.backend_client import BackendAuthClient, BackendEventPublisher, IntegrationError
from exam_monitor.config import Config
from exam_monitor.detector import build_detector
from exam_monitor.event_publisher import BufferedPublisher, CallbackPublisher, EventBus
from exam_monitor.events import Event, EventType, JsonlSink
from exam_monitor.frame_store import BufferedFrameStore, FrameStoragePolicy, FrameStore
from exam_monitor.health import HealthMonitor, HealthStatus
from exam_monitor.metrics import FpsMeter, LatencyTracker, ResourceMonitor
from exam_monitor.monitoring_service import (
    CameraCheckFailed,
    LiveSnapshot,
    MonitoringService,
    MonitoringStartError,
)
from exam_monitor.overlay import blank_frame, draw_detections
from exam_monitor.pipeline import analyze_frame
from exam_monitor.recognition import IdentityVerifier, build_face_recognizer
from exam_monitor.session_binding import (
    MonitoringRegistry,
    SessionBindingError,
    SessionNotMonitored,
    validate_session_id,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("examguard.ui")

ROOT_DIR = Path(__file__).resolve().parent
UI_DIR = ROOT_DIR / "ui"
LOGS_DIR = ROOT_DIR / "logs"
EVIDENCE_DIR = ROOT_DIR / "evidence"
REFS_DIR = ROOT_DIR / "output" / "references"
SAMPLE_IMAGES_DIR = ROOT_DIR / "sample_images"
SAMPLE_VIDEOS_DIR = ROOT_DIR / "sample_videos"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
REFS_DIR.mkdir(parents=True, exist_ok=True)


def _parse_source(raw: Union[int, str]) -> Union[int, str]:
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s.isdigit():
        return int(s)
    p = Path(s)
    if not p.is_absolute() and (ROOT_DIR / p).exists():
        return str(ROOT_DIR / p)
    return s


# ---------------------------------------------------------------------------
# Global Runtime State (shared across sessions in this server process)
# ---------------------------------------------------------------------------

class _AppRuntime:
    def __init__(self) -> None:
        self.cfg = Config()
        self.health = HealthMonitor()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.ws_lock = threading.Lock()
        self.ws_subscribers: dict[str, set[asyncio.Queue]] = {}
        self.session_meta: dict[str, dict[str, Any]] = {}
        self.session_verifiers: dict[str, IdentityVerifier] = {}
        self.session_buses: dict[str, EventBus] = {}
        self.backend_client = BackendAuthClient.from_env()
        self.backend_publishers: dict[str, BackendEventPublisher] = {}
        self.pending_backend_sync: set[str] = set()

        def _sink_factory(sid: str) -> EventBus:
            log_path = LOGS_DIR / f"events_{sid}.jsonl"
            primary = JsonlSink(log_path)
            bus = EventBus(primary)
            bus.subscribe(
                CallbackPublisher(
                    lambda ev: self._on_event(sid, ev),
                    name=f"ws-{sid}",
                )
            )
            if sid in self.pending_backend_sync and self.backend_client.is_configured:
                bpub = BackendEventPublisher(self.backend_client)
                self.backend_publishers[sid] = bpub
                bus.subscribe(BufferedPublisher(bpub, max_queue_size=256))
            self.session_buses[sid] = bus
            self.health.update_event_sink(HealthStatus.HEALTHY, f"Writing to {log_path.name}")
            return bus

        self.registry = MonitoringRegistry(self.cfg, _sink_factory)
        self.service = MonitoringService(self.cfg, self.registry, health_monitor=self.health)

    def _on_event(self, sid: str, ev: Event) -> None:
        self.health.record_event()
        payload = {
            "kind": "event",
            "event": {
                "type": ev.type.value,
                "session_id": ev.session_id,
                "ts_utc": ev.ts_utc,
                "ts_mono": ev.ts_mono,
                "frame_id": ev.frame_id,
                "details": ev.details,
            },
        }
        self._broadcast(sid, payload)

    def subscribe_ws(self, sid: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        with self.ws_lock:
            self.ws_subscribers.setdefault(sid, set()).add(q)
        return q

    def unsubscribe_ws(self, sid: str, q: asyncio.Queue) -> None:
        with self.ws_lock:
            subs = self.ws_subscribers.get(sid)
            if subs:
                subs.discard(q)
                if not subs:
                    self.ws_subscribers.pop(sid, None)

    def _broadcast(self, sid: str, payload: dict[str, Any]) -> None:
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        with self.ws_lock:
            queues = list(self.ws_subscribers.get(sid, ()))
        for q in queues:
            def _put(target_q: asyncio.Queue = q) -> None:
                if target_q.full():
                    try:
                        target_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    target_q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass
            loop.call_soon_threadsafe(_put)


runtime = _AppRuntime()


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(title="ExamGuard CV Proctoring Console", version="1.0.0")

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")
app.mount("/evidence-files", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence-files")


@app.middleware("http")
async def _no_cache_ui(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.on_event("startup")
async def _on_startup() -> None:
    runtime.loop = asyncio.get_running_loop()


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    runtime.service.stop_all(timeout=3.0)


@app.get("/")
async def index() -> FileResponse:
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not built yet (ui/index.html missing)")
    return FileResponse(str(index_path))


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class ProbeRequest(BaseModel):
    source: Union[int, str] = 0


class StartSessionRequest(BaseModel):
    session_id: Optional[str] = None
    source: Union[int, str] = 0
    detector: str = "haar"
    sample_fps: float = 5.0
    process_every_n: int = 2
    process_width: int = 320
    absence_threshold: float = 10.0
    require_camera: bool = False
    enable_identity_verification: bool = False
    reference_image_path: str = ""
    identity_threshold: float = 0.60
    identity_backend: str = "auto"
    frame_storage_policy: str = "on_incident"
    frame_save_crops: bool = True
    backend_sync: bool = False
    candidate_id: Optional[str] = None
    exam_id: Optional[str] = None


class BackendConfigRequest(BaseModel):
    base_url: str = "http://127.0.0.1:5000"
    access_token: str = ""
    service_key: str = ""


class BackendLoginRequest(BaseModel):
    base_url: Optional[str] = None
    email: str
    password: str


class BackendValidateRequest(BaseModel):
    candidate_id: Optional[str] = None
    exam_id: Optional[str] = None


class BackendTransitionRequest(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# Sources & Camera Probe
# ---------------------------------------------------------------------------

@app.get("/api/sources")
async def list_sources() -> dict[str, Any]:
    videos = []
    if SAMPLE_VIDEOS_DIR.exists():
        for p in sorted(SAMPLE_VIDEOS_DIR.glob("*.mp4")):
            videos.append({"label": f"Video: {p.name}", "value": f"sample_videos/{p.name}"})

    images = []
    if SAMPLE_IMAGES_DIR.exists():
        for p in sorted(SAMPLE_IMAGES_DIR.glob("*.png")):
            images.append({"label": f"Image: {p.name}", "value": f"sample_images/{p.name}"})

    yunet_exists = (ROOT_DIR / "models" / "face_detection_yunet_2023mar.onnx").is_file()
    detectors = [{"id": "haar", "label": "Haar Cascade (Fast CPU)", "available": True}]
    detectors.append({
        "id": "yunet",
        "label": "YuNet DNN (High Accuracy ONNX)" if yunet_exists else "YuNet DNN (Model missing)",
        "available": yunet_exists,
    })

    return {
        "cameras": [
            {"label": "Browser Webcam (Works on Deployed Web)", "value": "browser"},
            {"label": "Server Webcam 0 (Local Default)", "value": "0"},
            {"label": "Server Webcam 1 (Local External)", "value": "1"},
        ],
        "videos": videos,
        "images": images,
        "detectors": detectors,
        "storage_policies": ["on_incident", "periodic", "all", "reference_only", "never"],
        "identity_backends": ["auto", "spatial_hist", "sface", "lbph"],
    }


@app.post("/api/camera/probe")
async def probe_camera(req: ProbeRequest) -> dict[str, Any]:
    src = _parse_source(req.source)
    check = await asyncio.to_thread(runtime.service.preflight_camera, src)
    return {
        "ok": check.ok,
        "problem": check.problem.value if check.problem else None,
        "permission": check.permission.value if check.permission else None,
        "detail": check.detail,
        "hint": check.hint,
    }


class UploadReferenceRequest(BaseModel):
    filename: str = "reference.jpg"
    data_base64: str


@app.post("/api/upload-reference")
async def upload_reference(req: UploadReferenceRequest) -> dict[str, Any]:
    safe_name = Path(req.filename or "reference.jpg").name
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = REFS_DIR / f"{ts}_{safe_name}"
    raw_b64 = req.data_base64.split(",", 1)[-1]
    data = base64.b64decode(raw_b64)
    dest.write_bytes(data)
    return {"path": str(dest), "filename": safe_name}


# ---------------------------------------------------------------------------
# Session Lifecycle
# ---------------------------------------------------------------------------

def _generate_session_id() -> str:
    return "DEMO-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


@app.post("/api/sessions/start")
async def start_session(req: StartSessionRequest) -> dict[str, Any]:
    sid = (req.session_id or "").strip() or _generate_session_id()
    try:
        sid = validate_session_id(sid)
    except SessionBindingError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    src = _parse_source(req.source)
    ref_path = req.reference_image_path.strip()
    if ref_path and not Path(ref_path).is_absolute() and (ROOT_DIR / ref_path).exists():
        ref_path = str(ROOT_DIR / ref_path)

    cfg = Config(
        process_every_n=max(1, req.process_every_n),
        process_width=max(160, req.process_width),
        sample_target_fps=max(0.0, req.sample_fps),
        prolonged_absence_s=max(1.0, req.absence_threshold),
        enable_identity_verification=bool(req.enable_identity_verification or ref_path),
        reference_image_path=ref_path,
        identity_threshold=req.identity_threshold,
        identity_backend=req.identity_backend,
        frame_storage_policy=req.frame_storage_policy,
        frame_storage_dir=str(EVIDENCE_DIR),
        frame_save_crops=req.frame_save_crops,
    )

    # Build verifier explicitly so we can also enroll live mid-session
    verifier: Optional[IdentityVerifier] = None
    if cfg.enable_identity_verification:
        try:
            rec = build_face_recognizer(cfg.identity_backend)
            verifier = IdentityVerifier(recognizer=rec, default_threshold=cfg.identity_threshold)
            if ref_path:
                verifier.enroll_reference_image(ref_path)
        except Exception as exc:
            log.warning("IdentityVerifier init warning: %s", exc)

    fstore: Optional[BufferedFrameStore] = None
    if cfg.frame_storage_policy != "never":
        fs = FrameStore(base_dir=EVIDENCE_DIR, jpeg_quality=cfg.frame_jpeg_quality, save_crops=cfg.frame_save_crops)
        fstore = BufferedFrameStore(
            frame_store=fs,
            policy=FrameStoragePolicy(cfg.frame_storage_policy),
            periodic_interval_s=cfg.frame_periodic_interval_s,
        )

    # If Team 1 backend sync is requested, validate the session BEFORE starting monitoring
    if req.backend_sync:
        if not runtime.backend_client.is_configured:
            raise HTTPException(
                status_code=400,
                detail="Team 1 backend is not configured. Connect via Team 1 Backend panel first.",
            )
        try:
            await asyncio.to_thread(
                runtime.backend_client.validate_session,
                sid,
                req.candidate_id.strip() if req.candidate_id else None,
                req.exam_id.strip() if req.exam_id else None,
            )
        except IntegrationError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        runtime.pending_backend_sync.add(sid)

    # Browser webcam mode (for deployed / remote visitors)
    if str(req.source).strip().lower() == "browser":
        try:
            det = build_detector(req.detector, cfg)
        except Exception as exc:
            runtime.pending_backend_sync.discard(sid)
            raise HTTPException(status_code=400, detail=f"Cannot build detector {req.detector!r}: {exc}")
        try:
            monitor = runtime.registry.bind(sid)
        except SessionBindingError as exc:
            runtime.pending_backend_sync.discard(sid)
            raise HTTPException(status_code=400, detail=str(exc))
        bsess = _BrowserSession(sid, monitor, det, cfg, verifier, fstore, runtime.health)
        _session_services[sid] = bsess
        status = monitor.status()
    else:
        # Create a session-scoped service using this session's Config, sharing registry & health
        svc = MonitoringService(cfg, runtime.registry, health_monitor=runtime.health)
        _session_services[sid] = svc

        try:
            status = await asyncio.to_thread(
                svc.start_monitoring,
                sid,
                src,
                req.detector,
                True,
                req.require_camera,
                None,
                verifier,
                fstore,
            )
        except CameraCheckFailed as exc:
            _session_services.pop(sid, None)
            runtime.pending_backend_sync.discard(sid)
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "camera_check_failed",
                    "problem": exc.check.problem.value,
                    "detail": exc.check.detail,
                    "hint": exc.check.hint,
                },
            )
        except (SessionBindingError, MonitoringStartError) as exc:
            _session_services.pop(sid, None)
            runtime.pending_backend_sync.discard(sid)
            raise HTTPException(status_code=400, detail=str(exc))

    runtime.session_meta[sid] = {
        "session_id": sid,
        "source": str(req.source),
        "detector": req.detector,
        "sample_fps": req.sample_fps,
        "absence_threshold": req.absence_threshold,
        "frame_storage_policy": req.frame_storage_policy,
        "identity_enabled": cfg.enable_identity_verification,
        "identity_enrolled": bool(verifier and verifier.is_enrolled),
        "identity_backend": verifier.recognizer.name if verifier else cfg.identity_backend,
        "identity_threshold": cfg.identity_threshold,
        "backend_sync": req.backend_sync,
        "log_path": str(LOGS_DIR / f"events_{sid}.jsonl"),
        "evidence_dir": str(EVIDENCE_DIR / sid),
    }
    if verifier is not None:
        runtime.session_verifiers[sid] = verifier

    return {
        "status": status.to_dict(),
        "meta": runtime.session_meta[sid],
    }


class _BrowserSession:
    """In-memory session handler for remote visitors streaming frames from their browser webcam."""

    def __init__(self, session_id: str, monitor, detector, cfg: Config,
                 verifier: Optional[IdentityVerifier], fstore: Optional[BufferedFrameStore],
                 health: HealthMonitor):
        self.session_id = session_id
        self._monitor = monitor
        self._detector = detector
        self._cfg = cfg
        self._verifier = verifier
        self._fstore = fstore
        self._health = health
        self._lock = threading.Lock()
        self._active = True
        self._frame_id = 0
        self._fps = FpsMeter()
        self._lat = LatencyTracker()
        self._res = ResourceMonitor()
        self._last_res_at = 0.0
        self._resources = self._res.sample()
        self._snap = LiveSnapshot(-1, (), 0.0, 0.0, 0.0, 0.0, 0.0)

    def is_running(self, sid: str) -> bool:
        return self._active and sid == self.session_id

    def snapshot(self, sid: str) -> LiveSnapshot:
        with self._lock:
            return self._snap

    def get_status(self, sid: str):
        return self._monitor.status()

    def process_frame(self, frame_bgr: np.ndarray) -> None:
        if not self._active:
            return
        now = time.monotonic()
        t0 = time.perf_counter()
        obs, found, details = analyze_frame(frame_bgr, self._detector, self._cfg, self._verifier)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        self._lat.add("analyze_ms", elapsed_ms)
        self._fps.tick()
        if now - self._last_res_at >= 1.0:
            self._resources = self._res.sample()
            self._last_res_at = now

        dets = tuple(found)
        obs_str = obs.value if hasattr(obs, "value") else str(obs)
        self._health.update_camera(HealthStatus.HEALTHY, "Browser Webcam Stream")
        self._health.update_detector(HealthStatus.HEALTHY, f"{self._detector.name} active", last_ms=round(elapsed_ms, 2))
        self._health.update_resources(HealthStatus.HEALTHY, f"FPS {self._fps.fps:.1f}", fps=round(self._fps.fps, 2))

        if self._fstore is not None:
            try:
                box = found[0].box if found else None
                self._fstore.enqueue_frame(
                    session_id=self.session_id,
                    frame_id=self._frame_id,
                    frame_bgr=frame_bgr,
                    event_type=obs_str,
                    ts_mono=now,
                    box=box,
                    details=details,
                )
            except Exception:
                pass

        try:
            self._monitor.observe(obs, now, self._frame_id, details)
        except SessionNotMonitored:
            self._active = False
            return

        stats = self._lat.stats("analyze_ms")
        shown = frame_bgr.copy()
        shown.flags.writeable = False
        snap = LiveSnapshot(
            self._frame_id, dets, self._fps.fps, stats["p50"], stats["p95"],
            self._resources["proc_cpu_pct"], self._resources["rss_mb"], shown,
            frames_read=self._frame_id + 1, frames_analysed=self._frame_id + 1,
            last_obs=obs_str, last_details=dict(details),
        )
        with self._lock:
            self._snap = snap
            self._frame_id += 1

    def stop_monitoring(self, sid: str, timeout: float = 5.0):
        from exam_monitor.monitoring_service import StopResult
        self._active = False
        if self._fstore is not None:
            try:
                self._fstore.close(timeout=2.0)
            except Exception:
                pass
        final = runtime.registry.release(sid)
        return StopResult(final, True, None)


_session_services: dict[str, Any] = {}


def _get_service(sid: str) -> MonitoringService:
    return _session_services.get(sid, runtime.service)


@app.post("/api/sessions/{session_id}/stop")
async def stop_session(session_id: str) -> dict[str, Any]:
    svc = _get_service(session_id)
    try:
        res = await asyncio.to_thread(svc.stop_monitoring, session_id, 5.0)
    except SessionNotMonitored as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    finally:
        _session_services.pop(session_id, None)

    log_path = LOGS_DIR / f"events_{session_id}.jsonl"
    report_dict = None
    if log_path.exists():
        try:
            report_dict = compute_accuracy(log_path).to_dict()
        except Exception as exc:
            log.warning("Could not compute final report for %s: %s", session_id, exc)

    bus = runtime.session_buses.get(session_id)
    if bus is not None:
        try:
            bus.close()
        except Exception:
            pass

    backend_stats = None
    backend_analytics_synced = False
    bpub = runtime.backend_publishers.get(session_id)
    if bpub is not None:
        backend_stats = bpub.snapshot_stats()
        if report_dict is not None:
            try:
                await asyncio.to_thread(runtime.backend_client.publish_analytics, session_id, report_dict)
                backend_analytics_synced = True
            except IntegrationError as exc:
                log.warning("Team 1 analytics sync skipped/failed for %s: %s", session_id, exc)
    runtime.pending_backend_sync.discard(session_id)

    return {
        "status": res.status.to_dict(),
        "worker_stopped_cleanly": res.worker_stopped_cleanly,
        "worker_error": res.worker_error,
        "report": report_dict,
        "backend_sync": backend_stats,
        "backend_analytics_synced": backend_analytics_synced,
    }


@app.post("/api/sessions/{session_id}/enroll-live")
async def enroll_live_face(session_id: str) -> dict[str, Any]:
    svc = _get_service(session_id)
    if not svc.is_running(session_id):
        raise HTTPException(status_code=404, detail="Session is not currently running")
    snap = svc.snapshot(session_id)
    if snap.frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available yet")
    if not snap.detections:
        raise HTTPException(status_code=400, detail="No face detected in current frame to enroll")

    verifier = runtime.session_verifiers.get(session_id)
    if verifier is None:
        raise HTTPException(
            status_code=400,
            detail="Identity verification was not enabled when this session started. Enable Identity Verification before starting.",
        )
    # Pick the largest/highest-confidence face
    best = max(snap.detections, key=lambda d: d.confidence)
    ok = verifier.enroll_reference_image(snap.frame.copy(), crop_box=best.box)
    if not ok:
        raise HTTPException(status_code=400, detail="Could not extract face features from current frame")

    # Record REFERENCE_ENROLLED event on the bus
    bus = runtime.session_buses.get(session_id)
    if bus is not None:
        ev = Event(
            type=EventType.REFERENCE_ENROLLED,
            session_id=session_id,
            ts_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            ts_mono=time.monotonic(),
            frame_id=snap.frame_id,
            details={
                "source": "live_capture",
                "box": list(best.box),
                "backend": verifier.recognizer.name,
                "reference_count": verifier.reference_count,
            },
        )
        bus.write(ev)

    if session_id in runtime.session_meta:
        runtime.session_meta[session_id]["identity_enrolled"] = True

    return {
        "enrolled": True,
        "reference_count": verifier.reference_count,
        "backend": verifier.recognizer.name,
        "box": list(best.box),
    }


# ---------------------------------------------------------------------------
# Live Video Stream (MJPEG) & WebSocket Telemetry
# ---------------------------------------------------------------------------

def _snapshot_to_dict(snap, meta: Optional[dict] = None) -> dict[str, Any]:
    dets = [
        {"box": list(d.box), "confidence": round(float(d.confidence), 4)}
        for d in snap.detections
    ]
    return {
        "frame_id": snap.frame_id,
        "detections": dets,
        "face_count": len(dets),
        "max_confidence": round(max((d.confidence for d in snap.detections), default=0.0), 4),
        "fps": round(snap.fps, 2),
        "analyze_p50_ms": round(snap.analyze_p50_ms, 2),
        "analyze_p95_ms": round(snap.analyze_p95_ms, 2),
        "proc_cpu_pct": round(snap.proc_cpu_pct, 1),
        "rss_mb": round(snap.rss_mb, 1),
        "frames_read": snap.frames_read,
        "frames_analysed": snap.frames_analysed,
        "last_obs": snap.last_obs,
        "last_details": snap.last_details or {},
        "meta": meta or {},
    }


@app.get("/api/sessions/{session_id}/stream")
async def stream_video(session_id: str) -> StreamingResponse:
    svc = _get_service(session_id)
    if not svc.is_running(session_id):
        raise HTTPException(status_code=404, detail="Session is not running")

    def _frame_generator():
        last_fid = -2
        while svc.is_running(session_id):
            try:
                snap = svc.snapshot(session_id)
                status = svc.get_status(session_id)
            except SessionNotMonitored:
                break

            if snap.frame_id == last_fid and snap.frame is not None:
                time.sleep(0.03)
                continue
            last_fid = snap.frame_id

            if status.state in ("CAMERA_UNAVAILABLE", "CAMERA_PERMISSION_DENIED"):
                msg = (
                    "CAMERA PERMISSION DENIED"
                    if status.state == "CAMERA_PERMISSION_DENIED"
                    else "CAMERA UNAVAILABLE"
                )
                img = blank_frame(640, 480, msg)
            elif snap.frame is not None:
                img = snap.frame.copy()
                draw_detections(
                    img,
                    list(snap.detections),
                    multi_face_alert=(status.state == "MULTIPLE_FACES"),
                )
            else:
                img = blank_frame(640, 480, "INITIALIZING CAMERA...")

            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                time.sleep(0.03)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            time.sleep(0.04)

    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/browser-ingest/{session_id}")
async def ws_browser_ingest(websocket: WebSocket, session_id: str) -> None:
    """Receives JPEG frames from a remote visitor's browser webcam and feeds analyze_frame()."""
    await websocket.accept()
    svc = _get_service(session_id)
    if not isinstance(svc, _BrowserSession) or not svc.is_running(session_id):
        await websocket.close(code=1008)
        return
    try:
        while svc.is_running(session_id):
            data = await websocket.receive_bytes()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                await asyncio.to_thread(svc.process_frame, frame)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.debug("Browser ingest closed for %s: %s", session_id, exc)


@app.websocket("/ws/live/{session_id}")
async def ws_live(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    q = runtime.subscribe_ws(session_id)
    svc = _get_service(session_id)

    async def _send_events_from_queue() -> None:
        while True:
            msg = await q.get()
            await websocket.send_json(msg)

    sender_task = asyncio.create_task(_send_events_from_queue())
    last_report_at = 0.0
    try:
        while True:
            running = svc.is_running(session_id)
            payload: dict[str, Any] = {
                "kind": "tick",
                "running": running,
                "health": runtime.health.diagnose().to_dict(),
            }
            if running:
                try:
                    snap = svc.snapshot(session_id)
                    status = svc.get_status(session_id)
                    payload["snapshot"] = _snapshot_to_dict(snap, runtime.session_meta.get(session_id))
                    payload["status"] = status.to_dict()
                    bpub = runtime.backend_publishers.get(session_id)
                    if bpub is not None:
                        payload["backend_sync"] = bpub.snapshot_stats()
                except SessionNotMonitored:
                    payload["running"] = False

            now = time.monotonic()
            if now - last_report_at >= 2.0:
                last_report_at = now
                log_path = LOGS_DIR / f"events_{session_id}.jsonl"
                if log_path.exists():
                    try:
                        payload["live_report"] = compute_accuracy(log_path).to_dict()
                    except Exception:
                        pass

            await websocket.send_json(payload)
            if not running:
                await asyncio.sleep(0.75)
            else:
                await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.debug("WebSocket closed for %s: %s", session_id, exc)
    finally:
        sender_task.cancel()
        runtime.unsubscribe_ws(session_id, q)


# ---------------------------------------------------------------------------
# Sessions, Events, Evidence & Reports
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not path.is_file():
        return events
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return events


@app.get("/api/sessions")
async def list_sessions() -> dict[str, Any]:
    sessions: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Active sessions first
    for sid, svc in list(_session_services.items()):
        seen.add(sid)
        running = svc.is_running(sid)
        st = None
        try:
            st = svc.get_status(sid).to_dict()
        except Exception:
            pass
        sessions.append({
            "session_id": sid,
            "active": running,
            "state": st.get("state") if st else None,
            "event_count": st.get("event_count", 0) if st else 0,
            "log_file": f"logs/events_{sid}.jsonl",
            "modified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

    # Historical sessions from logs/
    for p in sorted(LOGS_DIR.glob("events_*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
        sid = p.stem.removeprefix("events_")
        if sid in seen:
            continue
        seen.add(sid)
        mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
        summary = None
        try:
            rep = compute_accuracy(p)
            d = rep.to_dict()
            summary = d["summary"]
            event_count = d["counts"]["n_events"]
            final_state = d["lifecycle"]["final_state"]
        except Exception:
            event_count = sum(1 for _ in p.open(encoding="utf-8"))
            final_state = None
        sessions.append({
            "session_id": sid,
            "active": False,
            "state": final_state,
            "event_count": event_count,
            "summary": summary,
            "log_file": f"logs/{p.name}",
            "modified_utc": mtime,
        })

    return {"sessions": sessions}


def _normalize_event(ev: dict[str, Any], fallback_sid: str) -> dict[str, Any]:
    ts = ev.get("ts_utc") or ev.get("ts_local") or ""
    return {
        "type": ev.get("type", "UNKNOWN"),
        "session_id": ev.get("session_id") or fallback_sid,
        "ts_utc": ts,
        "ts_mono": ev.get("ts_mono"),
        "frame_id": ev.get("frame_id"),
        "details": ev.get("details") if isinstance(ev.get("details"), dict) else {},
    }


@app.get("/api/sessions/{session_id}/events")
async def get_session_events(session_id: str) -> dict[str, Any]:
    if session_id == "ALL":
        all_events: list[dict[str, Any]] = []
        log_files = sorted(LOGS_DIR.glob("events_*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True)
        for p in log_files:
            sid = p.stem.removeprefix("events_")
            for raw in _read_jsonl(p):
                all_events.append(_normalize_event(raw, sid))
        all_events.sort(key=lambda e: e.get("ts_utc") or "", reverse=False)
        return {
            "session_id": "ALL",
            "storage": {
                "log_path": str(LOGS_DIR),
                "log_exists": LOGS_DIR.exists(),
                "log_size_bytes": sum(p.stat().st_size for p in log_files),
                "evidence_dir": str(EVIDENCE_DIR),
                "evidence_files_count": len(list(EVIDENCE_DIR.rglob("*.jpg"))) if EVIDENCE_DIR.exists() else 0,
            },
            "summary": {
                "starts": sum(1 for e in all_events if e["type"] == "SESSION_STARTED"),
                "ends": sum(1 for e in all_events if e["type"] == "SESSION_ENDED"),
                "incidents": sum(1 for e in all_events if e["type"] in {
                    "FACE_ABSENT", "MULTIPLE_FACES", "IDENTITY_MISMATCH", "PROLONGED_ABSENCE",
                    "DETECTION_UNAVAILABLE", "DETECTION_FAILURE", "CAMERA_UNAVAILABLE", "CAMERA_PERMISSION_DENIED"
                }),
            },
            "count": len(all_events),
            "events": all_events,
        }

    log_path = LOGS_DIR / f"events_{session_id}.jsonl"
    raw_events = _read_jsonl(log_path)
    events = [_normalize_event(e, session_id) for e in raw_events]
    ev_dir = EVIDENCE_DIR / session_id
    evidence_count = len(list(ev_dir.glob("*.jpg"))) if ev_dir.exists() else 0
    return {
        "session_id": session_id,
        "storage": {
            "log_path": str(log_path),
            "log_exists": log_path.exists(),
            "log_size_bytes": log_path.stat().st_size if log_path.exists() else 0,
            "evidence_dir": str(ev_dir),
            "evidence_files_count": evidence_count,
        },
        "summary": {
            "starts": sum(1 for e in events if e["type"] == "SESSION_STARTED"),
            "ends": sum(1 for e in events if e["type"] == "SESSION_ENDED"),
            "incidents": sum(1 for e in events if e["type"] in {
                "FACE_ABSENT", "MULTIPLE_FACES", "IDENTITY_MISMATCH", "PROLONGED_ABSENCE",
                "DETECTION_UNAVAILABLE", "DETECTION_FAILURE", "CAMERA_UNAVAILABLE", "CAMERA_PERMISSION_DENIED"
            }),
        },
        "count": len(events),
        "events": events,
    }


@app.get("/api/sessions/{session_id}/evidence")
async def get_session_evidence(session_id: str) -> dict[str, Any]:
    if session_id == "ALL":
        items: list[dict[str, Any]] = []
        if EVIDENCE_DIR.exists():
            for sdir in sorted(EVIDENCE_DIR.iterdir()):
                if not sdir.is_dir():
                    continue
                sid = sdir.name
                crops = {p.name for p in sdir.glob("*_crop.jpg")}
                for p in sorted(sdir.glob("*.jpg"), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p.name.endswith("_crop.jpg"):
                        continue
                    crop_name = p.stem + "_crop.jpg"
                    items.append({
                        "session_id": sid,
                        "filename": p.name,
                        "url": f"/evidence-files/{sid}/{p.name}",
                        "crop_url": f"/evidence-files/{sid}/{crop_name}" if crop_name in crops else None,
                        "size_bytes": p.stat().st_size,
                        "modified_utc": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
                    })
        return {"session_id": "ALL", "evidence_dir": str(EVIDENCE_DIR), "count": len(items), "items": items}

    ev_dir = EVIDENCE_DIR / session_id
    items: list[dict[str, Any]] = []
    if ev_dir.exists():
        crops = {p.name for p in ev_dir.glob("*_crop.jpg")}
        for p in sorted(ev_dir.glob("*.jpg"), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.name.endswith("_crop.jpg"):
                continue
            crop_name = p.stem + "_crop.jpg"
            items.append({
                "filename": p.name,
                "url": f"/evidence-files/{session_id}/{p.name}",
                "crop_url": f"/evidence-files/{session_id}/{crop_name}" if crop_name in crops else None,
                "size_bytes": p.stat().st_size,
                "modified_utc": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
            })
    return {
        "session_id": session_id,
        "evidence_dir": str(ev_dir),
        "count": len(items),
        "items": items,
    }


@app.delete("/api/sessions/{session_id}/storage")
async def delete_session_storage(session_id: str) -> dict[str, Any]:
    import shutil

    safe_id = Path(session_id).name
    removed: list[str] = []

    ev_dir = EVIDENCE_DIR / safe_id
    if ev_dir.exists() and ev_dir.is_dir():
        shutil.rmtree(ev_dir, ignore_errors=True)
        removed.append(str(ev_dir))

    for log_file in (
        LOGS_DIR / f"events_{safe_id}.jsonl",
        LOGS_DIR / f"report_{safe_id}.json",
    ):
        if log_file.is_file():
            log_file.unlink(missing_ok=True)
            removed.append(str(log_file))

    if REFS_DIR.exists():
        for ref_file in REFS_DIR.glob(f"{safe_id}*"):
            if ref_file.is_file():
                ref_file.unlink(missing_ok=True)
                removed.append(str(ref_file))

    return {"session_id": safe_id, "removed": removed}


class DeleteEvidenceRequest(BaseModel):
    filenames: list[str] = Field(default_factory=list, description="Filenames (not paths) to delete from the session's evidence directory")


@app.delete("/api/sessions/{session_id}/evidence")
async def delete_session_evidence_files(session_id: str, body: DeleteEvidenceRequest) -> dict[str, Any]:
    """Delete specific evidence files (and their associated crop files) from a session's evidence directory."""
    safe_id = Path(session_id).name
    ev_dir = EVIDENCE_DIR / safe_id
    removed: list[str] = []
    not_found: list[str] = []

    for filename in body.filenames:
        # Reject any path traversal attempt — accept filenames only, not paths
        safe_name = Path(filename).name
        if safe_name != filename:
            continue
        file_path = ev_dir / safe_name
        if file_path.is_file():
            file_path.unlink(missing_ok=True)
            removed.append(safe_name)
        else:
            not_found.append(safe_name)

        # Also remove the matching crop file if it exists
        stem = Path(safe_name).stem
        # Handle filename pattern: frame_XXXXXX_eventtype.jpg → crop_XXXXXX_eventtype.jpg
        # and crop_XXXXXX_eventtype.jpg itself
        if safe_name.startswith("frame_"):
            crop_name = "crop_" + safe_name[len("frame_"):]
        elif safe_name.startswith("crop_"):
            crop_name = None
        else:
            crop_name = stem + "_crop.jpg"
        if crop_name:
            crop_path = ev_dir / crop_name
            if crop_path.is_file():
                crop_path.unlink(missing_ok=True)
                removed.append(crop_name)

    return {"session_id": safe_id, "removed": removed, "not_found": not_found}


@app.post("/api/sessions/{session_id}/storage/open-folder")
async def open_evidence_folder(session_id: str) -> dict[str, Any]:
    """Open the evidence directory for a session in the host OS file explorer.
    Only works when the server is running locally (not in a container)."""
    import platform
    import subprocess

    safe_id = Path(session_id).name

    if safe_id == "ALL":
        target_dir = EVIDENCE_DIR
    else:
        target_dir = EVIDENCE_DIR / safe_id

    # Ensure the directory exists before trying to open it
    target_dir.mkdir(parents=True, exist_ok=True)

    system = platform.system()
    try:
        if system == "Windows":
            subprocess.Popen(["explorer", str(target_dir)])
        elif system == "Darwin":
            subprocess.Popen(["open", str(target_dir)])
        else:
            subprocess.Popen(["xdg-open", str(target_dir)])
        return {"opened": True, "path": str(target_dir), "platform": system}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder: {exc}")


@app.get("/api/sessions/{session_id}/report")
async def get_session_report(session_id: str) -> dict[str, Any]:
    log_path = LOGS_DIR / f"events_{session_id}.jsonl"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail=f"No event log found for session {session_id}")
    try:
        report = compute_accuracy(log_path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return report.to_dict()


@app.get("/api/sessions/{session_id}/report/export")
async def export_session_report(
    session_id: str,
    format: str = Query("json", pattern="^(json|csv)$"),
) -> Response:
    log_path = LOGS_DIR / f"events_{session_id}.jsonl"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail=f"No event log found for session {session_id}")
    report = compute_accuracy(log_path)
    if format == "csv":
        row = report.to_csv_row()
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="report_{session_id}.csv"'},
        )
    return Response(
        content=report.to_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="report_{session_id}.json"'},
    )


@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    return runtime.health.diagnose().to_dict()


@app.post("/api/evaluate/sample-images")
async def evaluate_sample_images() -> dict[str, Any]:
    """Run both Haar and YuNet (if available) on sample_images/*.png to demonstrate
    bounding boxes, confidence scores, and detector comparison."""
    if not SAMPLE_IMAGES_DIR.exists():
        return {"results": []}

    detectors = ["haar"]
    if (ROOT_DIR / "models" / "face_detection_yunet_2023mar.onnx").is_file():
        detectors.append("yunet")

    built = {name: build_detector(name, runtime.cfg) for name in detectors}
    results = []
    for img_path in sorted(SAMPLE_IMAGES_DIR.glob("*.png")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        per_det = {}
        for name, det in built.items():
            t0 = time.perf_counter()
            dets = det.detect(img)
            ms = (time.perf_counter() - t0) * 1e3
            per_det[name] = {
                "faces_detected": len(dets),
                "latency_ms": round(ms, 2),
                "detections": [
                    {"box": list(d.box), "confidence": round(float(d.confidence), 4)}
                    for d in dets
                ],
            }
        results.append({
            "image": img_path.name,
            "resolution": f"{img.shape[1]}x{img.shape[0]}",
            "detectors": per_det,
        })
    return {"detectors": detectors, "results": results}


# ---------------------------------------------------------------------------
# Team 1 (examguard-backend-auth) Integration Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/backend/status")
async def backend_status() -> dict[str, Any]:
    c = runtime.backend_client
    health = None
    user = None
    error = None
    if c.base_url:
        try:
            health = await asyncio.to_thread(c.health)
        except IntegrationError as exc:
            error = str(exc)
        if c.access_token:
            try:
                user = await asyncio.to_thread(c.get_me)
            except IntegrationError as exc:
                error = str(exc)
    return {
        "configured": c.is_configured,
        "base_url": c.base_url,
        "has_token": bool(c.access_token),
        "has_service_key": bool(c.service_key),
        "health": health,
        "user": user,
        "error": error,
    }


@app.post("/api/backend/configure")
async def backend_configure(req: BackendConfigRequest) -> dict[str, Any]:
    existing = runtime.backend_client
    same_base = bool(
        existing.base_url
        and req.base_url.strip().rstrip("/") == existing.base_url.strip().rstrip("/")
    )
    access_token = req.access_token if req.access_token.strip() else (existing.access_token if same_base else "")
    service_key = req.service_key if req.service_key.strip() else (existing.service_key if same_base else "")
    try:
        client = BackendAuthClient(
            base_url=req.base_url,
            access_token=access_token,
            service_key=service_key,
        )
    except IntegrationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    runtime.backend_client = client
    return await backend_status()


@app.post("/api/backend/login")
async def backend_login(req: BackendLoginRequest) -> dict[str, Any]:
    existing = runtime.backend_client
    target_base = (req.base_url or existing.base_url or "").strip().rstrip("/")
    same_base = bool(existing.base_url and target_base == existing.base_url.strip().rstrip("/"))
    preserved_key = existing.service_key if same_base else ""
    if req.base_url:
        try:
            runtime.backend_client = BackendAuthClient(
                base_url=req.base_url,
                service_key=preserved_key,
            )
        except IntegrationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    try:
        data = await asyncio.to_thread(runtime.backend_client.login, req.email, req.password)
    except IntegrationError as exc:
        raise HTTPException(status_code=exc.status_code or 401, detail=str(exc))
    return {
        "configured": runtime.backend_client.is_configured,
        "base_url": runtime.backend_client.base_url,
        "user": data.get("user"),
    }


@app.get("/api/backend/sessions")
async def backend_list_sessions(status: Optional[str] = None) -> dict[str, Any]:
    try:
        items = await asyncio.to_thread(runtime.backend_client.list_sessions, status)
    except IntegrationError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=str(exc))
    return {"sessions": items}


@app.post("/api/backend/sessions/{session_id}/validate")
async def backend_validate_session(session_id: str, req: BackendValidateRequest) -> dict[str, Any]:
    try:
        session = await asyncio.to_thread(
            runtime.backend_client.validate_session,
            session_id,
            req.candidate_id.strip() if req.candidate_id else None,
            req.exam_id.strip() if req.exam_id else None,
        )
    except IntegrationError as exc:
        raise HTTPException(status_code=exc.status_code or 422, detail=str(exc))
    return {"valid": True, "session": session}


@app.post("/api/backend/sessions/{session_id}/transition")
async def backend_transition_session(session_id: str, req: BackendTransitionRequest) -> dict[str, Any]:
    try:
        session = await asyncio.to_thread(runtime.backend_client.transition_session, session_id, req.status)
    except IntegrationError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=str(exc))
    return {"session": session}


@app.post("/api/backend/sessions/{session_id}/sync-analytics")
async def backend_sync_analytics(session_id: str) -> dict[str, Any]:
    log_path = LOGS_DIR / f"events_{session_id}.jsonl"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail=f"No local event log for {session_id}")
    report_dict = compute_accuracy(log_path).to_dict()
    try:
        res = await asyncio.to_thread(runtime.backend_client.publish_analytics, session_id, report_dict)
    except IntegrationError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=str(exc))
    return {"synced": True, "response": res}


@app.get("/api/backend/sessions/{session_id}/events")
async def backend_remote_events(session_id: str) -> dict[str, Any]:
    try:
        events = await asyncio.to_thread(runtime.backend_client.get_remote_events, session_id)
    except IntegrationError as exc:
        raise HTTPException(status_code=exc.status_code or 400, detail=str(exc))
    return {"session_id": session_id, "count": len(events), "events": events}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ui_server:app", host="127.0.0.1", port=8000, reload=False)
