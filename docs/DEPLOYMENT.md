# ExamGuard CV — Deployment & Team 1 Integration Guide

## 1. Architecture Overview

The **ExamGuard CV** service (`ui_server.py`) packages:
- **Live Proctoring Web UI** (`ui/index.html`, `ui/styles.css`, `ui/app.js`)
- **Real-time CV Pipeline** (`exam_monitor/monitoring_service.py`, `pipeline.py`, `detector.py`, `recognition.py`, `frame_store.py`, `health.py`)
- **Browser Webcam Ingestion** (`WS /ws/browser-ingest/{session_id}`) so remote visitors on deployed HTTPS URLs can use their own laptop/phone webcam
- **Structured Reports & Event Storage** (`accuracy_report.py`, `data_sufficiency.py`, `uncertainty.py`, `logs/events_<sid>.jsonl`)
- **Team 1 (`examguard-backend-auth`) Integration** (`exam_monitor/backend_client.py`)

---

## 2. Environment Variables

| Variable | Description | Example |
|---|---|---|
| `PORT` | HTTP port for `uvicorn` | `8000` |
| `BACKEND_BASE_URL` | Team 1 `examguard-backend-auth` base URL (HTTPS required outside localhost) | `https://auth.examguard.example.com` |
| `BACKEND_ACCESS_TOKEN` | Optional Team 1 Admin/Reviewer JWT | *(set via env or Team 1 Backend UI tab)* |
| `BACKEND_SERVICE_KEY` | Optional Team 1 `X-Service-Key` (`events:write`, `analytics:write`) | *(set via env or Team 1 Backend UI tab)* |
| `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_DATABASE` / `MYSQL_USER` / `MYSQL_PASSWORD` | Optional MySQL persistence config | `mysql` / `3306` / `exam_monitor` |

---

## 3. Deploy to Render (Public HTTPS Demo)

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository (`render.yaml` is detected automatically).
3. Configure `BACKEND_BASE_URL` (and optionally `BACKEND_SERVICE_KEY`) in Render Environment Variables.
4. Open the Render HTTPS URL → select **Browser Webcam** → **Start Monitoring**.

---

## 4. Deploy with Docker Compose (App + MySQL)

```powershell
docker compose up --build -d
```

- Web UI & API: `http://127.0.0.1:8000`
- MySQL 8.4: `127.0.0.1:3306` (auto-initialized from `setup_database.sql`)

---

## 5. Team 1 (`examguard-backend-auth`) API Contract

1. **Session Validation**: `GET /api/v1/users/me` and `GET /api/v1/sessions/{session_id}` verify role, ownership (`candidate_id`, `exam_id`), and `status == "IN_PROGRESS"`.
2. **Event Ingestion**: `POST /api/v1/sessions/{session_id}/events` with:
   - `source: "cv"`
   - `schema_version: "1"` (string `"1"`, not `"1.0"`)
   - Stable UUID `event_id`
   - Timezone-aware UTC `timestamp`
   - `event_type`: contract name (e.g. `FACE_DETECTION_UNCERTAIN` for uncertain frames — internally `DETECTION_UNAVAILABLE`, remapped automatically)
   - `payload: { "severity": "...", "description": "...", "metadata": { ... } }`
3. **Analytics Sync**: `POST /api/v1/sessions/{session_id}/analytics` with `result_type: "cv_accuracy_report"`, `version: "1"`, and `AccuracyReport.to_dict()`.
