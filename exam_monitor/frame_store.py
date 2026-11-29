"""Frame and incident evidence storage for exam monitoring sessions.

Provides controlled, policy-driven frame persistence for human review,
incident verification, and audit trails without stalling the real-time pipeline.

Policies:
  * ``NEVER``: Default privacy-first mode. Frames are dropped from memory immediately.
  * ``ON_INCIDENT``: Saves keyframes when a misconduct or integrity incident occurs
    (e.g. MULTIPLE_FACES, IDENTITY_MISMATCH, PROLONGED_ABSENCE, DETECTION_UNAVAILABLE).
  * ``PERIODIC``: Saves keyframes at fixed intervals (e.g. every 60 seconds).
  * ``REFERENCE_ONLY``: Saves only the initial enrollment / reference frame.
  * ``ALL``: Persists all analyzed frames (for evaluation or audit mode).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

log = logging.getLogger(__name__)


class FrameStoragePolicy(str, Enum):
    NEVER = "never"
    ON_INCIDENT = "on_incident"
    PERIODIC = "periodic"
    REFERENCE_ONLY = "reference_only"
    ALL = "all"


INCIDENT_EVENT_TYPES = frozenset({
    "MULTIPLE_FACES",
    "IDENTITY_MISMATCH",
    "PROLONGED_ABSENCE",
    "FACE_ABSENT",
    "DETECTION_UNAVAILABLE",
    "CAMERA_UNAVAILABLE",
    "CAMERA_PERMISSION_DENIED",
    "SESSION_INTERRUPTED",
})


@dataclass(frozen=True)
class StoredFrame:
    """Metadata record of a persisted evidence frame."""
    session_id: str
    frame_id: int
    event_type: str
    ts_utc: str
    ts_mono: float
    file_path: str
    box: Optional[Tuple[int, int, int, int]] = None
    crop_path: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FrameStore:
    """Synchronous / direct frame saver to filesystem and optional database."""

    def __init__(
        self,
        base_dir: Union[str, Path] = "evidence",
        jpeg_quality: int = 85,
        save_crops: bool = True,
    ):
        self.base_dir = Path(base_dir)
        self.jpeg_quality = max(10, min(100, jpeg_quality))
        self.save_crops = save_crops

    def get_session_dir(self, session_id: str) -> Path:
        sdir = self.base_dir / session_id
        sdir.mkdir(parents=True, exist_ok=True)
        return sdir

    def save(
        self,
        session_id: str,
        frame_id: int,
        frame_bgr: np.ndarray,
        event_type: str,
        ts_utc: Optional[str] = None,
        ts_mono: Optional[float] = None,
        box: Optional[Tuple[int, int, int, int]] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> Optional[StoredFrame]:
        """Save a frame (and optional face crop) to disk."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        now_utc = ts_utc or datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        now_mono = ts_mono if ts_mono is not None else time.monotonic()
        sdir = self.get_session_dir(session_id)

        clean_type = event_type.lower()
        file_name = f"frame_{frame_id:06d}_{clean_type}.jpg"
        full_path = sdir / file_name

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        ok = cv2.imwrite(str(full_path), frame_bgr, encode_params)
        if not ok:
            log.warning("Failed to write frame to %s", full_path)
            return None

        crop_path_str: Optional[str] = None
        if self.save_crops and box is not None:
            x, y, w, h = box
            H, W = frame_bgr.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            if x2 > x1 and y2 > y1:
                crop = frame_bgr[y1:y2, x1:x2]
                crop_name = f"crop_{frame_id:06d}_{clean_type}.jpg"
                crop_full_path = sdir / crop_name
                if cv2.imwrite(str(crop_full_path), crop, encode_params):
                    crop_path_str = str(crop_full_path)

        return StoredFrame(
            session_id=session_id,
            frame_id=frame_id,
            event_type=event_type,
            ts_utc=now_utc,
            ts_mono=now_mono,
            file_path=str(full_path),
            box=box,
            crop_path=crop_path_str,
            details=dict(details or {}),
        )

    def list_session_frames(self, session_id: str) -> list[Path]:
        """List all saved frames for a given session."""
        sdir = self.base_dir / session_id
        if not sdir.exists():
            return []
        return sorted(sdir.glob("*.jpg"))

    def cleanup_session_frames(self, session_id: str) -> int:
        """Remove stored frames for a session and return count removed."""
        frames = self.list_session_frames(session_id)
        count = 0
        for f in frames:
            try:
                f.unlink()
                count += 1
            except Exception as exc:
                log.warning("Failed to delete %s: %s", f, exc)
        return count


class BufferedFrameStore:
    """Asynchronous worker that persists frames via an in-memory queue.

    Ensures that disk I/O or image compression never blocks the real-time camera loop.
    """

    def __init__(
        self,
        frame_store: Optional[FrameStore] = None,
        policy: FrameStoragePolicy = FrameStoragePolicy.ON_INCIDENT,
        periodic_interval_s: float = 60.0,
        max_queue_size: int = 128,
    ):
        self.store = frame_store or FrameStore()
        self.policy = policy
        self.periodic_interval_s = periodic_interval_s
        self.max_queue_size = max_queue_size

        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._stored_records: list[StoredFrame] = []
        self._lock = threading.Lock()
        self._last_periodic_s: dict[str, float] = {}

        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="BufferedFrameStore")
        self._worker_thread.start()

    def should_store(self, event_type: str, session_id: str, now_mono: float) -> bool:
        """Check whether the current frame matches the configured storage policy."""
        if self.policy == FrameStoragePolicy.NEVER:
            return False
        if self.policy == FrameStoragePolicy.ALL:
            return True
        if self.policy == FrameStoragePolicy.ON_INCIDENT:
            return event_type in INCIDENT_EVENT_TYPES
        if self.policy == FrameStoragePolicy.REFERENCE_ONLY:
            return event_type == "SESSION_STARTED" or event_type == "REFERENCE_ENROLLED"
        if self.policy == FrameStoragePolicy.PERIODIC:
            if event_type in INCIDENT_EVENT_TYPES:
                return True
            last = self._last_periodic_s.get(session_id, 0.0)
            if now_mono - last >= self.periodic_interval_s:
                self._last_periodic_s[session_id] = now_mono
                return True
            return False
        return False

    def enqueue_frame(
        self,
        session_id: str,
        frame_id: int,
        frame_bgr: np.ndarray,
        event_type: str,
        ts_utc: Optional[str] = None,
        ts_mono: Optional[float] = None,
        box: Optional[Tuple[int, int, int, int]] = None,
        details: Optional[dict[str, Any]] = None,
        force: bool = False,
    ) -> bool:
        """Enqueue frame for asynchronous persistence if permitted by policy."""
        mono = ts_mono if ts_mono is not None else time.monotonic()
        if not force and not self.should_store(event_type, session_id, mono):
            return False

        # Copy frame so subsequent modifications by detector or preview don't race
        frame_copy = frame_bgr.copy()
        item = (session_id, frame_id, frame_copy, event_type, ts_utc, mono, box, details)

        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            log.warning("Frame storage queue is full; frame %d dropped.", frame_id)
            return False

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            session_id, frame_id, frame_bgr, event_type, ts_utc, ts_mono, box, details = item
            try:
                record = self.store.save(
                    session_id=session_id,
                    frame_id=frame_id,
                    frame_bgr=frame_bgr,
                    event_type=event_type,
                    ts_utc=ts_utc,
                    ts_mono=ts_mono,
                    box=box,
                    details=details,
                )
                if record:
                    with self._lock:
                        self._stored_records.append(record)
            except Exception as exc:
                log.exception("Error saving evidence frame: %s", exc)
            finally:
                self._queue.task_done()

    def get_stored_records(self, session_id: Optional[str] = None) -> list[StoredFrame]:
        with self._lock:
            if session_id is None:
                return list(self._stored_records)
            return [r for r in self._stored_records if r.session_id == session_id]

    def close(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        self._worker_thread.join(timeout=timeout)
