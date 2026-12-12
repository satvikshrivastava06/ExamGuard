"""Team 1 (examguard-backend-auth) REST API client and EventPublisher integration.

Follows the cross-team integration contract defined in:
  - examguard-computer-vision (branch1): docs/architecture/integration/backend-integration.md
  - examguard-computer-vision (branch1): docs/architecture/integration/event-contract.md
  - examguard-backend-auth: docs/integration/API_CONTRACT.md

Key contract rules enforced here:
  1. HTTPS is required outside localhost/127.0.0.1/::1; no credentials/query/fragment in base URL.
  2. Supports human JWT (`Authorization: Bearer <token>`) and service key (`X-Service-Key: <key>`).
  3. Validates session ownership (candidate_id, exam_id) and IN_PROGRESS status before publishing.
  4. Converts internal `exam_monitor.events.Event` objects into the Team 1 envelope:
       {
         "event_id": "<stable-uuid>",
         "source": "cv",
         "event_type": "<EVENT_TYPE>",
         "timestamp": "<UTC ISO-8601>",
         "schema_version": "1",
         "payload": {
           "severity": "low|medium|high",
           "description": "...",
           "metadata": { ... }
         }
       }
  5. Never includes raw image bytes or access tokens in event payloads or logs.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import quote, urlsplit

import requests

from .events import Event, EventType

log = logging.getLogger(__name__)


class IntegrationError(RuntimeError):
    """Raised when Team 1 backend validation, authentication, or ingestion fails."""

    def __init__(self, message: str, status_code: Optional[int] = None, code: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


_EVENT_META: dict[str, tuple[str, str]] = {
    EventType.FACE_PRESENT.value: ("low", "Candidate face detected"),
    EventType.FACE_ABSENT.value: ("medium", "Candidate face was not detected for the configured interval"),
    EventType.PROLONGED_ABSENCE.value: ("high", "Candidate face absent beyond prolonged absence threshold"),
    EventType.MULTIPLE_FACES.value: ("high", "Multiple faces detected in camera frame"),
    EventType.IDENTITY_MISMATCH.value: ("high", "Detected face does not match enrolled candidate identity"),
    EventType.DETECTION_UNAVAILABLE.value: ("medium", "Face detection unavailable due to frame quality or detector error"),
    EventType.CAMERA_UNAVAILABLE.value: ("medium", "Camera could not be opened or stopped providing frames"),
    EventType.CAMERA_PERMISSION_DENIED.value: ("medium", "Camera access denied by operating system permissions"),
    EventType.SESSION_INTERRUPTED.value: ("medium", "Monitoring loop interrupted or stalled"),
    EventType.SESSION_STARTED.value: ("low", "CV monitoring session started"),
    EventType.SESSION_ENDED.value: ("low", "CV monitoring session ended"),
    EventType.REFERENCE_ENROLLED.value: ("low", "Candidate reference face enrolled"),
    # Alias: Team 1 contract names this event type FACE_DETECTION_UNCERTAIN for CV source
    "FACE_DETECTION_UNCERTAIN": ("medium", "Face detection result was uncertain or unavailable"),
}

# Team 1 backend uses FACE_DETECTION_UNCERTAIN; internally the CV system calls it DETECTION_UNAVAILABLE.
# Map internal → contract name when publishing to the backend API.
_CV_EVENT_TYPE_REMAP: dict[str, str] = {
    EventType.DETECTION_UNAVAILABLE.value: "FACE_DETECTION_UNCERTAIN",
}


def validate_backend_url(base_url: str) -> str:
    """Validate that base_url is well-formed and uses HTTPS outside localhost."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise IntegrationError("Set BACKEND_BASE_URL before connecting to Team 1 backend.")
    parsed = urlsplit(cleaned)
    hostname = (parsed.hostname or "").lower()
    is_local_http = parsed.scheme == "http" and hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or (parsed.scheme != "https" and not is_local_http)
    ):
        raise IntegrationError("The backend URL must use HTTPS outside localhost.")
    return cleaned


def to_team1_event_envelope(event: Event, event_id: Optional[str] = None) -> dict[str, Any]:
    """Convert an internal Event into Team 1's POST /api/v1/sessions/{id}/events body."""
    etype = event.type.value if hasattr(event.type, "value") else str(event.type)

    # Remap internal event type names to the Team 1 contract names where they differ.
    # The backend contract names the CV uncertainty event FACE_DETECTION_UNCERTAIN;
    # internally the CV pipeline uses DETECTION_UNAVAILABLE.
    contract_etype = _CV_EVENT_TYPE_REMAP.get(etype, etype)

    severity, description = _EVENT_META.get(etype, _EVENT_META.get(contract_etype, ("medium", f"CV monitoring event: {etype}")))

    ts = event.ts_utc
    if not ts or ("+" not in ts and not ts.endswith("Z")):
        raise IntegrationError("Monitoring event timestamp must be timezone-aware UTC ISO-8601.")

    metadata: dict[str, Any] = {
        "observed_at": ts,
        "ts_mono": event.ts_mono,
        # Preserve the original internal event type name in the payload for full traceability
        "internal_event_type": etype,
    }
    if event.frame_id is not None:
        metadata["frame_id"] = event.frame_id
    if isinstance(event.details, dict):
        for k, v in event.details.items():
            # Never leak raw image bytes in event JSON
            if isinstance(v, (bytes, bytearray)):
                continue
            metadata[k] = v

    eid = event_id or str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"examguard:{event.session_id}:{etype}:{ts}:{event.frame_id}",
    ))

    return {
        "event_id": eid,
        "source": "cv",
        "event_type": contract_etype,
        "timestamp": ts,
        "schema_version": "1",
        "payload": {
            "severity": severity,
            "description": description,
            "metadata": metadata,
        },
    }


@dataclass
class BackendSyncStats:
    published: int = 0
    duplicates: int = 0
    failed: int = 0
    last_error: Optional[str] = None


_JWT_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$")


def _strip_bearer_prefix(value: str) -> str:
    """Strip an optional leading 'Bearer ' prefix from a token string."""
    s = (value or "").strip()
    if s.lower().startswith("bearer "):
        return s[7:].strip()
    return s


def _looks_like_jwt(value: str) -> bool:
    """Return True if value has a valid three-part JWT structure with a JSON header."""
    s = _strip_bearer_prefix(value)
    if not _JWT_SEGMENT_RE.match(s):
        return False
    header_b64 = s.split(".", 1)[0]
    padded = header_b64 + "=" * (-len(header_b64) % 4)
    try:
        decoded = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    except Exception:
        return False
    return isinstance(decoded, dict) and ("alg" in decoded or "typ" in decoded)


class BackendAuthClient:
    """REST client for Team 1's examguard-backend-auth service."""

    def __init__(
        self,
        base_url: str = "",
        access_token: str = "",
        service_key: str = "",
        timeout_seconds: float = 5.0,
    ):
        self.base_url = validate_backend_url(base_url) if base_url else ""
        token = _strip_bearer_prefix(access_token)
        key = (service_key or "").strip()
        if not token and key and (key.lower().startswith("bearer ") or _looks_like_jwt(key)):
            token = _strip_bearer_prefix(key)
            key = ""
        self.access_token = token
        self.service_key = key
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_env(cls) -> "BackendAuthClient":
        return cls(
            base_url=os.getenv("BACKEND_BASE_URL", "http://127.0.0.1:5000"),
            access_token=os.getenv("BACKEND_ACCESS_TOKEN", ""),
            service_key=os.getenv("BACKEND_SERVICE_KEY", ""),
            timeout_seconds=float(os.getenv("BACKEND_TIMEOUT_SECONDS", "5.0")),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and (self.access_token or self.service_key))

    def _headers(self, *, require_auth: bool = True, prefer_service_key: bool = True) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if prefer_service_key:
            if self.service_key:
                headers["X-Service-Key"] = self.service_key
            elif self.access_token:
                headers["Authorization"] = f"Bearer {self.access_token}"
            elif require_auth:
                raise IntegrationError(
                    "Set BACKEND_ACCESS_TOKEN or BACKEND_SERVICE_KEY before calling protected endpoints."
                )
        else:
            if self.access_token:
                headers["Authorization"] = f"Bearer {self.access_token}"
            elif self.service_key:
                headers["X-Service-Key"] = self.service_key
            elif require_auth:
                raise IntegrationError(
                    "Set BACKEND_ACCESS_TOKEN or BACKEND_SERVICE_KEY before calling protected endpoints."
                )
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[dict[str, Any]] = None,
        require_auth: bool = True,
        prefer_service_key: bool = True,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise IntegrationError("Set BACKEND_BASE_URL before calling Team 1 API.")
        base = validate_backend_url(self.base_url)
        headers = self._headers(require_auth=require_auth, prefer_service_key=prefer_service_key)
        try:
            response = requests.request(
                method,
                f"{base}{path}",
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise IntegrationError(f"Team 1 API request failed ({type(exc).__name__}); check backend availability.") from exc

        body: Any = {}
        if response.content:
            try:
                body = response.json()
            except ValueError as exc:
                if not response.ok:
                    raise IntegrationError(
                        f"Team 1 API rejected the request with HTTP {response.status_code}.",
                        status_code=response.status_code,
                    ) from exc
                raise IntegrationError("Team 1 API returned invalid JSON.") from exc

        if not response.ok:
            err_obj = body.get("error", {}) if isinstance(body, dict) else {}
            err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
            err_msg = err_obj.get("message") if isinstance(err_obj, dict) else None
            msg = err_msg or f"Team 1 API rejected the request with HTTP {response.status_code}."
            raise IntegrationError(msg, status_code=response.status_code, code=err_code)

        if not isinstance(body, dict):
            raise IntegrationError("Team 1 API returned an invalid response.")
        return body

    # ------------------------------------------------------------------ Public / Auth
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", require_auth=False)

    def login(self, email: str, password: str) -> dict[str, Any]:
        body = self._request(
            "POST",
            "/api/v1/auth/login",
            payload={"email": email.strip(), "password": password},
            require_auth=False,
        )
        data = body.get("data", {})
        token = data.get("access_token")
        if token:
            self.access_token = token
        return data

    def get_me(self) -> dict[str, Any]:
        body = self._request("GET", "/api/v1/users/me", prefer_service_key=False)
        return body.get("data", body)

    # ------------------------------------------------------------------ Sessions
    def list_sessions(self, status: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        qs = f"?limit={min(max(1, limit), 100)}"
        if status:
            qs += f"&status={quote(status.upper(), safe='')}"
        body = self._request("GET", f"/api/v1/sessions{qs}", prefer_service_key=False)
        data = body.get("data", [])
        return data if isinstance(data, list) else []

    def get_session(self, session_id: str) -> dict[str, Any]:
        encoded = quote(session_id, safe="")
        body = self._request("GET", f"/api/v1/sessions/{encoded}", prefer_service_key=False)
        data = body.get("data", body)
        if not isinstance(data, dict):
            raise IntegrationError("Team 1 API returned an invalid session resource.")
        return data

    def transition_session(self, session_id: str, status: str) -> dict[str, Any]:
        encoded = quote(session_id, safe="")
        body = self._request(
            "POST",
            f"/api/v1/sessions/{encoded}/transition",
            payload={"status": status.upper()},
            prefer_service_key=False,
        )
        return body.get("data", body)

    def validate_session(
        self,
        session_id: str,
        candidate_id: Optional[str] = None,
        exam_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Verify token role (when using user JWT) and confirm session is IN_PROGRESS."""
        if not self.service_key:
            user = self.get_me()
            roles = user.get("roles", [])
            if isinstance(roles, str):
                roles = [roles]
            if not isinstance(roles, list) or not any(
                r in {"admin", "reviewer", "candidate"} for r in roles if isinstance(r, str)
            ):
                raise IntegrationError("A valid Team 1 JWT (admin, reviewer, or candidate) is required.")

        session = self.get_session(session_id)
        if session.get("id", session.get("session_id")) != session_id:
            raise IntegrationError("Team 1 returned a different session than requested.")
        if candidate_id and session.get("candidate_id") != candidate_id:
            raise IntegrationError("The candidate ID does not own this Team 1 session.")
        if exam_id and session.get("exam_id") != exam_id:
            raise IntegrationError("The exam ID does not match the Team 1 session.")
        if session.get("status") != "IN_PROGRESS":
            raise IntegrationError(
                f"Monitoring events can only be published for an IN_PROGRESS session (current: {session.get('status')}).",
                status_code=409,
                code="SESSION_NOT_ACCEPTING_EVENTS",
            )
        return session

    # ------------------------------------------------------------------ Events & Analytics
    def publish_event(self, event: Event) -> dict[str, Any]:
        envelope = to_team1_event_envelope(event)
        encoded = quote(event.session_id, safe="")
        return self._request("POST", f"/api/v1/sessions/{encoded}/events", payload=envelope)

    def get_remote_events(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        encoded = quote(session_id, safe="")
        body = self._request("GET", f"/api/v1/sessions/{encoded}/events?limit={min(max(1, limit), 500)}")
        data = body.get("data", [])
        return data if isinstance(data, list) else []

    def publish_analytics(self, session_id: str, report_dict: dict[str, Any]) -> dict[str, Any]:
        encoded = quote(session_id, safe="")
        result_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"examguard:analytics:{session_id}:v1"))
        payload = {
            "result_id": result_id,
            "result_type": "cv_accuracy_report",
            "version": "1",
            "result": report_dict,
        }
        return self._request("POST", f"/api/v1/sessions/{encoded}/analytics", payload=payload)


class BackendEventPublisher:
    """EventPublisher adapter for EventBus / BufferedPublisher -> Team 1 REST API."""

    def __init__(self, client: BackendAuthClient):
        self.client = client
        self._lock = threading.Lock()
        self.stats = BackendSyncStats()

    def publish(self, event: Event) -> None:
        try:
            res = self.client.publish_event(event)
            with self._lock:
                if res.get("duplicate"):
                    self.stats.duplicates += 1
                else:
                    self.stats.published += 1
        except Exception as exc:
            with self._lock:
                self.stats.failed += 1
                self.stats.last_error = str(exc)
            log.warning("Team 1 event publish failed (%s): %s", event.type.value, exc)

    def snapshot_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "published": self.stats.published,
                "duplicates": self.stats.duplicates,
                "failed": self.stats.failed,
                "last_error": self.stats.last_error,
            }

    def close(self) -> None:
        pass
