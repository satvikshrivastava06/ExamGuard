from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from exam_monitor.backend_client import (
    BackendAuthClient,
    BackendEventPublisher,
    IntegrationError,
    to_team1_event_envelope,
    validate_backend_url,
)
from exam_monitor.event_publisher import BufferedPublisher, EventBus
from exam_monitor.events import Event, EventType, ListSink


def test_validate_backend_url_security_rules():
    assert validate_backend_url("http://127.0.0.1:5000/") == "http://127.0.0.1:5000"
    assert validate_backend_url("http://localhost:5000") == "http://localhost:5000"
    assert validate_backend_url("https://api.examguard.example") == "https://api.examguard.example"

    with pytest.raises(IntegrationError):
        validate_backend_url("http://api.examguard.example")
    with pytest.raises(IntegrationError):
        validate_backend_url("https://user:pass@api.examguard.example")
    with pytest.raises(IntegrationError):
        validate_backend_url("https://api.examguard.example?foo=bar")


def test_to_team1_event_envelope_contract():
    ev = Event(
        type=EventType.FACE_ABSENT,
        session_id="sess-12345678",
        ts_utc="2026-12-07T10:00:03.000+00:00",
        ts_mono=100.5,
        frame_id=42,
        details={"detector": "haar", "raw_bytes": b"\x00\x01"},
    )
    env = to_team1_event_envelope(ev)
    assert env["source"] == "cv"
    assert env["event_type"] == "FACE_ABSENT"
    assert env["timestamp"] == "2026-12-07T10:00:03.000+00:00"
    assert env["schema_version"] == "1.0"
    assert env["payload"]["severity"] == "medium"
    assert "description" in env["payload"]
    meta = env["payload"]["metadata"]
    assert meta["observed_at"] == "2026-12-07T10:00:03.000+00:00"
    assert meta["frame_id"] == 42
    assert meta["detector"] == "haar"
    assert "raw_bytes" not in meta


def _mock_resp(status_code: int, json_body: dict):
    resp = MagicMock()
    resp.ok = 200 <= status_code < 300
    resp.status_code = status_code
    resp.content = b"{}"
    resp.json.return_value = json_body
    return resp


def test_validate_session_checks_ownership_and_status():
    client = BackendAuthClient("http://127.0.0.1:5000", access_token="jwt-token")
    with patch("exam_monitor.backend_client.requests.request") as req:
        req.side_effect = [
            _mock_resp(200, {"data": {"id": "u1", "roles": ["reviewer"]}}),
            _mock_resp(200, {"data": {
                "id": "sess-12345678",
                "candidate_id": "cand-1",
                "exam_id": "exam-1",
                "status": "IN_PROGRESS",
            }}),
        ]
        s = client.validate_session("sess-12345678", candidate_id="cand-1", exam_id="exam-1")
        assert s["status"] == "IN_PROGRESS"

    with patch("exam_monitor.backend_client.requests.request") as req:
        req.side_effect = [
            _mock_resp(200, {"data": {"id": "u1", "roles": ["reviewer"]}}),
            _mock_resp(200, {"data": {
                "id": "sess-12345678",
                "candidate_id": "cand-1",
                "exam_id": "exam-1",
                "status": "CREATED",
            }}),
        ]
        with pytest.raises(IntegrationError, match="IN_PROGRESS"):
            client.validate_session("sess-12345678")


def test_event_bus_buffered_publisher_streams_to_team1():
    client = BackendAuthClient("http://127.0.0.1:5000", service_key="svc-secret")
    pub = BackendEventPublisher(client)
    primary = ListSink()
    bus = EventBus(primary)
    bus.subscribe(BufferedPublisher(pub, max_queue_size=16))

    with patch("exam_monitor.backend_client.requests.request") as req:
        req.return_value = _mock_resp(201, {"data": {"event_id": "e1"}, "duplicate": False})
        ev = Event(
            type=EventType.FACE_PRESENT,
            session_id="sess-12345678",
            ts_utc="2026-12-07T10:00:00.000+00:00",
            ts_mono=10.0,
            frame_id=1,
            details={"n_faces": 1, "max_confidence": 0.92, "detector": "yunet"},
        )
        bus.write(ev)
        bus.close()

    assert len(primary.events) == 1
    stats = pub.snapshot_stats()
    assert stats["published"] == 1
    assert stats["failed"] == 0
    assert req.call_args.kwargs["headers"]["X-Service-Key"] == "svc-secret"
    assert req.call_args.kwargs["json"]["source"] == "cv"


def _make_fake_jwt(sub: str = "u1") -> str:
    import base64
    import json

    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode()).decode().rstrip("=")
    return f"{header}.{payload}.signature"


def test_jwt_pasted_into_service_key_is_promoted_to_access_token():
    jwt_token = _make_fake_jwt("rev-1")
    client = BackendAuthClient("http://127.0.0.1:5000", service_key=jwt_token)
    assert client.access_token == jwt_token
    assert client.service_key == ""

    bearer_client = BackendAuthClient("http://127.0.0.1:5000", service_key=f"Bearer {jwt_token}")
    assert bearer_client.access_token == jwt_token
    assert bearer_client.service_key == ""

    svc_client = BackendAuthClient("http://127.0.0.1:5000", service_key="svc-real-secret-key")
    assert svc_client.service_key == "svc-real-secret-key"
    assert svc_client.access_token == ""


def test_user_endpoints_prefer_jwt_over_service_key_when_both_configured():
    jwt_token = _make_fake_jwt("adm-1")
    client = BackendAuthClient(
        "http://127.0.0.1:5000",
        access_token=jwt_token,
        service_key="svc-secret",
    )
    with patch("exam_monitor.backend_client.requests.request") as req:
        req.return_value = _mock_resp(200, {"data": {"id": "adm-1", "roles": ["admin"]}})
        me = client.get_me()
        assert me["roles"] == ["admin"]
        headers = req.call_args.kwargs["headers"]
        assert headers["Authorization"] == f"Bearer {jwt_token}"
        assert "X-Service-Key" not in headers

    with patch("exam_monitor.backend_client.requests.request") as req:
        req.return_value = _mock_resp(200, {"data": []})
        client.list_sessions()
        headers = req.call_args.kwargs["headers"]
        assert headers["Authorization"] == f"Bearer {jwt_token}"
        assert "X-Service-Key" not in headers


@pytest.mark.parametrize("role", ["admin", "reviewer", "candidate"])
def test_ui_backend_configure_accepts_jwt_in_service_key_for_all_roles(role: str):
    import asyncio
    import ui_server

    jwt_token = _make_fake_jwt(f"{role}-1")
    original_client = ui_server.runtime.backend_client
    try:
        with patch("exam_monitor.backend_client.requests.request") as req:
            req.side_effect = [
                _mock_resp(200, {"status": "ok"}),
                _mock_resp(200, {"data": {"id": f"{role}-1", "email": f"{role}@example.test", "roles": [role]}}),
                _mock_resp(200, {"data": [{"id": "sess-1", "exam_id": "exam-1", "status": "IN_PROGRESS"}]}),
            ]
            body = asyncio.run(
                ui_server.backend_configure(
                    ui_server.BackendConfigRequest(
                        base_url="http://127.0.0.1:5000",
                        service_key=jwt_token,
                    )
                )
            )
            assert body["configured"] is True
            assert body["has_token"] is True
            assert body["has_service_key"] is False
            assert body["error"] is None
            assert body["user"]["roles"] == [role]

            sess_body = asyncio.run(ui_server.backend_list_sessions())
            assert sess_body["sessions"][0]["id"] == "sess-1"
    finally:
        ui_server.runtime.backend_client = original_client
