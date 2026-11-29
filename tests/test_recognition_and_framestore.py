"""Unit and integration tests for Face Recognition, Identity Verification, and Evidence Frame Storage."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from exam_monitor.accuracy_report import AccuracyReport, compute_accuracy_from_events
from exam_monitor.config import Config
from exam_monitor.detector import Detection
from exam_monitor.events import EventType, IntegrityStateMachine, ListSink
from exam_monitor.frame_store import (
    BufferedFrameStore,
    FrameStore,
    FrameStoragePolicy,
    StoredFrame,
)
from exam_monitor.monitoring_service import MonitoringRegistry, MonitoringService
from exam_monitor.pipeline import analyze_frame
from exam_monitor.recognition import (
    IdentityMatchResult,
    IdentityVerifier,
    SpatialHistogramRecognizer,
    build_face_recognizer,
)


# Helper: create synthetic test face images
def make_synthetic_face(seed: int = 1, size: tuple[int, int] = (120, 120)) -> np.ndarray:
    rng = np.random.RandomState(seed)
    img = np.full((size[1], size[0], 3), 128, dtype=np.uint8)
    # Draw oval face
    cv = pytest.importorskip("cv2")
    cv.ellipse(img, (size[0] // 2, size[1] // 2), (size[0] // 3, size[1] // 2 - 10), 0, 0, 360, (200, 200, 200), -1)
    # Draw eyes
    cv.circle(img, (size[0] // 3, size[1] // 3), 8, (rng.randint(20, 60), rng.randint(20, 60), rng.randint(20, 60)), -1)
    cv.circle(img, (2 * size[0] // 3, size[1] // 3), 8, (rng.randint(20, 60), rng.randint(20, 60), rng.randint(20, 60)), -1)
    # Draw mouth
    cv.line(img, (size[0] // 3, 2 * size[1] // 3), (2 * size[0] // 3, 2 * size[1] // 3), (rng.randint(30, 80), rng.randint(30, 80), rng.randint(120, 200)), 3)
    return img


class TestSpatialHistogramRecognizer:
    def test_feature_extraction_and_self_match(self):
        rec = SpatialHistogramRecognizer()
        face1 = make_synthetic_face(seed=42)
        feat1 = rec.extract_feature(face1)

        assert feat1.ndim == 1
        assert len(feat1) > 0
        assert np.isfinite(feat1).all()

        # Self match must be close to 1.0
        score = rec.match(feat1, feat1)
        assert score >= 0.98

    def test_different_faces_have_lower_similarity(self):
        rec = SpatialHistogramRecognizer()
        face1 = make_synthetic_face(seed=10)
        face2 = make_synthetic_face(seed=999)

        feat1 = rec.extract_feature(face1)
        feat2 = rec.extract_feature(face2)

        self_score = rec.match(feat1, feat1)
        diff_score = rec.match(feat1, feat2)

        assert self_score > diff_score

    def test_empty_or_zero_input(self):
        rec = SpatialHistogramRecognizer()
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        feat = rec.extract_feature(empty)
        assert len(feat) == 1
        assert feat[0] == 0.0
        assert rec.match(feat, feat) == 0.0


class TestIdentityVerifier:
    def test_unregistered_identity_passes_by_default(self):
        verifier = IdentityVerifier()
        assert not verifier.is_enrolled

        face = make_synthetic_face(seed=1)
        res = verifier.verify_face_crop(face)
        assert res.verified is True
        assert res.similarity == 1.0

    def test_enrollment_and_matching(self, tmp_path):
        import cv2
        ref_face = make_synthetic_face(seed=77)
        ref_path = tmp_path / "reference_student.png"
        cv2.imwrite(str(ref_path), ref_face)

        verifier = IdentityVerifier(default_threshold=0.85)
        ok = verifier.enroll_reference_image(ref_path)
        assert ok is True
        assert verifier.is_enrolled
        assert verifier.reference_count == 1

        # Same face matches
        same_face = make_synthetic_face(seed=77)
        res = verifier.verify_face_crop(same_face)
        assert res.verified is True
        assert res.similarity >= 0.85

    def test_verify_frame_detection_with_bounding_box(self):
        verifier = IdentityVerifier(default_threshold=0.80)
        ref_face = make_synthetic_face(seed=12)
        verifier.enroll_reference_image(ref_face)

        # Place face inside a larger frame
        frame = np.full((300, 300, 3), 50, dtype=np.uint8)
        frame[50:170, 50:170] = ref_face

        res = verifier.verify_frame_detection(frame, (50, 50, 120, 120))
        assert res.verified is True
        assert res.similarity >= 0.80


class TestFrameStore:
    def test_save_and_list_frames(self, tmp_path):
        store = FrameStore(base_dir=tmp_path / "evidence", jpeg_quality=90, save_crops=True)
        session_id = "EXAM-TEST-1234"
        frame = make_synthetic_face(seed=5, size=(200, 200))

        record = store.save(
            session_id=session_id,
            frame_id=1,
            frame_bgr=frame,
            event_type="IDENTITY_MISMATCH",
            box=(20, 20, 100, 100),
            details={"reason": "low_similarity"},
        )

        assert record is not None
        assert Path(record.file_path).exists()
        assert record.crop_path is not None
        assert Path(record.crop_path).exists()
        assert record.event_type == "IDENTITY_MISMATCH"

        # Check list
        files = store.list_session_frames(session_id)
        assert len(files) == 2  # 1 full frame + 1 crop

        # Cleanup
        deleted = store.cleanup_session_frames(session_id)
        assert deleted == 2
        assert len(store.list_session_frames(session_id)) == 0


class TestBufferedFrameStore:
    def test_policy_filtering(self, tmp_path):
        store = FrameStore(base_dir=tmp_path / "evidence")
        bstore = BufferedFrameStore(frame_store=store, policy=FrameStoragePolicy.ON_INCIDENT)

        now = time.monotonic()
        # Non-incident event should be filtered out
        assert bstore.should_store("FACE_PRESENT", "SID1", now) is False
        # Incident events should be stored
        assert bstore.should_store("MULTIPLE_FACES", "SID1", now) is True
        assert bstore.should_store("IDENTITY_MISMATCH", "SID1", now) is True
        assert bstore.should_store("PROLONGED_ABSENCE", "SID1", now) is True
        assert bstore.should_store("DETECTION_UNAVAILABLE", "SID1", now) is True

        bstore.close()

    def test_asynchronous_queueing(self, tmp_path):
        store = FrameStore(base_dir=tmp_path / "evidence")
        bstore = BufferedFrameStore(frame_store=store, policy=FrameStoragePolicy.ALL)

        frame = make_synthetic_face(seed=9)
        ok = bstore.enqueue_frame(
            session_id="SID-ASYNC",
            frame_id=10,
            frame_bgr=frame,
            event_type="FACE_PRESENT",
        )
        assert ok is True

        bstore.close(timeout=2.0)
        records = bstore.get_stored_records("SID-ASYNC")
        assert len(records) == 1
        assert Path(records[0].file_path).exists()


class DummyDetector:
    name = "dummy"
    def __init__(self, detections: list[Detection]):
        self.detections = detections
    def detect(self, bgr):
        return self.detections


class TestPipelineWithIdentityVerification:
    def test_pipeline_emits_face_present_when_verified(self):
        ref_face = make_synthetic_face(seed=101)
        verifier = IdentityVerifier(default_threshold=0.80)
        verifier.enroll_reference_image(ref_face)

        cfg = Config(enable_identity_verification=True, identity_threshold=0.80)
        frame = np.full((200, 200, 3), 128, dtype=np.uint8)
        frame[20:140, 20:140] = ref_face

        detector = DummyDetector([Detection((20, 20, 120, 120), 0.95)])
        obs, dets, details = analyze_frame(frame, detector, cfg, identity_verifier=verifier)

        assert obs == EventType.FACE_PRESENT
        assert details["identity_verified"] is True
        assert details["identity_similarity"] >= 0.80

    def test_pipeline_emits_identity_mismatch_when_rejected(self):
        ref_face = make_synthetic_face(seed=1)
        verifier = IdentityVerifier(default_threshold=0.999)  # strict threshold
        verifier.enroll_reference_image(ref_face)

        cfg = Config(enable_identity_verification=True, identity_threshold=0.999)
        other_face = make_synthetic_face(seed=888)
        frame = np.full((200, 200, 3), 128, dtype=np.uint8)
        frame[20:140, 20:140] = other_face

        detector = DummyDetector([Detection((20, 20, 120, 120), 0.95)])
        obs, dets, details = analyze_frame(frame, detector, cfg, identity_verifier=verifier)

        assert obs == EventType.IDENTITY_MISMATCH
        assert details["identity_verified"] is False
        assert "identity_similarity" in details


class TestAccuracyReportIdentityMismatch:
    def test_report_aggregates_identity_mismatch_as_misconduct_signal(self):
        events = [
            {"type": "SESSION_STARTED", "session_id": "TEST-ID", "ts_mono": 100.0, "ts_utc": "2026-11-30T00:00:00Z"},
            {"type": "FACE_PRESENT", "session_id": "TEST-ID", "ts_mono": 101.0, "ts_utc": "2026-11-30T00:00:01Z", "details": {"max_confidence": 0.9}},
            {"type": "IDENTITY_MISMATCH", "session_id": "TEST-ID", "ts_mono": 110.0, "ts_utc": "2026-11-30T00:00:10Z", "details": {"identity_similarity": 0.3}},
            {"type": "SESSION_ENDED", "session_id": "TEST-ID", "ts_mono": 130.0, "ts_utc": "2026-11-30T00:00:30Z", "details": {}},
        ]
        rep = compute_accuracy_from_events("TEST-ID", events)

        assert rep.identity_mismatch_s == pytest.approx(20.0)
        assert rep.n_identity_mismatch_events == 1
        assert rep.detection_coverage_s == pytest.approx(29.0)  # 9s present + 20s mismatch

        # Check interval classification
        mismatch_iv = [iv for iv in rep.intervals if iv.state == "IDENTITY_MISMATCH"][0]
        assert mismatch_iv.is_misconduct_signal is True
        assert mismatch_iv.is_uncertain is False
