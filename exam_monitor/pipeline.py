from __future__ import annotations

from typing import Optional

from .config import Config
from .detector import Detection, FaceDetector
from .events import EventType
from .preprocess import frame_issue
from .recognition import IdentityVerifier


def analyze_frame(
    frame,
    detector: FaceDetector,
    cfg: Config,
    identity_verifier: Optional[IdentityVerifier] = None,
) -> tuple[EventType, list[Detection], dict]:
    """One frame -> (raw observation, detections, details). Never raises."""
    issue = frame_issue(frame, cfg)
    if issue:
        return EventType.DETECTION_UNAVAILABLE, [], {"reason": issue}
    try:
        dets = detector.detect(frame)
    except Exception as exc:  # detector must never take the session down
        return EventType.DETECTION_UNAVAILABLE, [], {"reason": "detector_exception", "error": type(exc).__name__}
    n = len(dets)
    details: dict = {
        "n_faces": n,
        "max_confidence": round(max((d.confidence for d in dets), default=0.0), 3),
        "detector": detector.name,
    }

    if n == 0:
        obs = EventType.FACE_ABSENT
    elif n > 1:
        obs = EventType.MULTIPLE_FACES
    else:
        # Exactly one face detected
        obs = EventType.FACE_PRESENT
        if (
            identity_verifier is not None
            and identity_verifier.is_enrolled
            and getattr(cfg, "enable_identity_verification", False)
        ):
            try:
                res = identity_verifier.verify_frame_detection(
                    frame, dets[0].box, getattr(cfg, "identity_threshold", 0.60)
                )
                details["identity_verified"] = res.verified
                details["identity_similarity"] = res.similarity
                details["identity_backend"] = res.backend
                if not res.verified:
                    obs = EventType.IDENTITY_MISMATCH
                    details["identity_threshold"] = res.threshold
            except Exception as exc:
                details["identity_error"] = str(exc)

    return obs, dets, details
