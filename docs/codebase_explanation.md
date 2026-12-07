# Exam Monitor: Complete Codebase Architecture & Implementation Guide

This document provides a comprehensive, step-by-step walkthrough of the entire **Exam Monitor (ExamGuard)** codebase. It is designed for engineers integrating this computer-vision monitoring engine into the main production platform and backend repositories.

---

## Table of Contents
1. [Executive Overview & Philosophy](#1-executive-overview--philosophy)
2. [End-to-End Pipeline in 15 Steps](#2-end-to-end-pipeline-in-15-steps)
3. [Module-by-Module Technical Reference](#3-module-by-module-technical-reference)
   - [Core Acquisition & Preprocessing](#core-acquisition--preprocessing)
   - [Detection, Recognition & Analysis](#detection-recognition--analysis)
   - [Event Debouncing & Absence Tracking](#event-debouncing--absence-tracking)
   - [Session Binding & Service Orchestration](#session-binding--service-orchestration)
   - [Evidence Storage & MySQL Persistence](#evidence-storage--mysql-persistence)
   - [Health, Metrics & Pub/Sub](#health-metrics--pubsub)
   - [Post-Session Analytics & Uncertainty Guards](#post-session-analytics--uncertainty-guards)
   - [Evaluation, Simulation & Replay](#evaluation-simulation--replay)
4. [Event Contracts & State Machine Specification](#4-event-contracts--state-machine-specification)
5. [Database Architecture & Data Flow](#5-database-architecture--data-flow)
6. [CLI & Operational Entrypoints](#6-cli--operational-entrypoints)
7. [Integration Guide for Main Platform (Backend & Reviewer UI)](#7-integration-guide-for-main-platform-backend--reviewer-ui)

---

## 1. Executive Overview & Philosophy

The **Exam Monitor** is an asynchronous, privacy-first computer-vision subsystem built for online proctoring and integrity analytics.

```mermaid
flowchart LR
    A["Camera / Meeting Stream"] --> B["Sampler & Usability Guard"]
    B --> C["Face Detection (Haar / YuNet)"]
    C --> D["Identity Verification (SFace / Hist)"]
    D --> E["Debounced State Machine"]
    E --> F["EventBus & JSONL Sink"]
    E --> G["MySQL (Sessions, Events)"]
    D --> H["Async Evidence Frame Store"]
    E --> I["Accuracy & Sufficiency Report"]
```

### Core Design Principles
1. **Signals, Not Automated Penalties**: The monitoring engine emits factual, debounced observation signals (e.g., `FACE_ABSENT` for 3.2s, `IDENTITY_MISMATCH` for 2.0s), never definitive verdicts of cheating. Final decisions belong to human reviewers or policy evaluation services.
2. **Strict Privacy Boundaries**: Raw continuous video is never persisted to disk by default. Evidence snapshots are captured strictly upon verified policy triggers (`on_incident`, `periodic`, or `reference_only`) through a non-blocking queue.
3. **Decoupled Asynchronous Processing**: Heavy operations—such as disk writes, database inserts, and remote event publishing—are offloaded to dedicated background worker threads so that the real-time frame acquisition and inference loop never drops FPS or stutters.
4. **Resilience to Environmental Hardware Glitches**: Missing webcams, dark frames, covered lenses, and system sleep/stalls are cleanly segregated from candidate misconduct.

---

## 2. End-to-End Pipeline in 15 Steps

The monitoring lifecycle follows a deterministic 15-step sequence from camera initiation to post-session reporting:

### Step 1: Preflight & Device Diagnosis (`camera_probe.py`, `camera.py`)
Before binding a session, the system can run a preflight probe. It queries operating system APIs (Windows Registry, macOS TCC, Linux sysfs) to tell whether camera failure is caused by **missing hardware** (`CameraProblem.NO_DEVICE`) or **operating system permission denials** (`PermissionState.DENIED`).

### Step 2: Video Stream Acquisition (`camera.py`, `meet_capture.py`)
The `Camera` class wraps `cv2.VideoCapture` with multi-backend fallbacks (DirectShow `CAP_DSHOW` $\to$ Media Foundation `CAP_MSMF` $\to$ `CAP_ANY` on Windows; AVFoundation on macOS; V4L2 on Linux). It accepts:
- Physical webcam device indices (`0`, `1`, etc.)
- Prerecorded video files (`.mp4`, `.avi`) with framerate pacing
- Static still images for headless benchmarks
- Live web-meeting browser video tiles (Google Meet, Zoom, Teams, Jitsi) via headless Playwright in `MeetCapture`

### Step 3: Frame Sampling & Rate Limiting (`sampler.py`)
Acquisition runs at full camera speed (e.g. 30 FPS for smooth UI), but detection can be throttled:
- **Index-based mode**: Analyze every $N$-th frame (`process_every_n=2`).
- **Wall-clock mode**: Analyze at most $K$ frames/second (`sample_target_fps=5.0`), decoupling computational load from camera hardware FPS.

### Step 4: Frame Usability Guard (`preprocess.py`)
Before passing a frame to a detector, `preprocess.frame_issue()` measures mean grayscale luminance ($\mu_{\text{luma}}$):
- If $\mu_{\text{luma}} < \text{dark\_mean\_luma}$ (default $20.0$): returns `too_dark_or_lens_covered`.
- If $\mu_{\text{luma}} > \text{bright\_mean\_luma}$ (default $240.0$): returns `overexposed`.
- If unusable, the pipeline skips inference and immediately returns `DETECTION_UNAVAILABLE` rather than falsely reporting `FACE_ABSENT`.

### Step 5: Downscaling & Detection (`detector.py`, `pipeline.py`)
The frame is downscaled (default width: 320 px) using `cv2.INTER_AREA` to optimize CPU cache lines:
- **Haar Cascade (`HaarFaceDetector`)**: Grayscale conversion $\to$ CLAHE (Contrast Limited Adaptive Histogram Equalization) $\to$ `detectMultiScale3` with reject-level confidence filtering.
- **YuNet DNN (`YuNetDetector`)**: Uses OpenCV's ONNX-based `FaceDetectorYN` for multi-angle, occlusion-tolerant face detection.
- Detected bounding boxes are scaled back up to native capture resolution.

### Step 6: Candidate Identity Verification (`recognition.py`)
When single-face presence is detected and identity verification is enabled:
- The candidate's face crop is passed to `IdentityVerifier`.
- It computes a facial embedding using **`SFaceRecognizer`** (DNN ONNX) or **`SpatialHistogramRecognizer`** (offline texture/gradient multi-block histogram).
- The embedding is compared against the registered reference photo enrolled at session start.
- If similarity is below `identity_threshold` (e.g., $< 0.60$), the observation flips from `FACE_PRESENT` to `IDENTITY_MISMATCH`.

### Step 7: Debounced State Machine Transition (`events.py`)
A single raw detection miss or spurious reflection must not trigger false alerts. The `IntegrityStateMachine` holds raw observations in a pending candidate buffer (`_cand`):
- `FACE_PRESENT`: Requires $0.5$s persistence.
- `FACE_ABSENT`: Requires $3.0$s persistence.
- `MULTIPLE_FACES`: Requires $1.5$s persistence.
- `IDENTITY_MISMATCH`: Requires $2.0$s persistence.
- `DETECTION_UNAVAILABLE`: Requires $1.0$s persistence.
- `CAMERA_UNAVAILABLE`: Requires $2.0$s persistence.
- Events fire strictly upon **state entry** with duration and previous-state metadata.

### Step 8: System Stall Guard (`events.py`)
If the process sleeps or hangs (e.g. laptop lid closed, heavy GC pause), the gap between timestamps exceeds `stall_s` (default $2.0$s). The machine cancels pending candidates and fires `SESSION_INTERRUPTED` so outages are not counted as candidate absence.

### Step 9: Prolonged Absence Tracking (`absence.py`)
The `AbsenceTracker` observes confirmed transitions into and out of `FACE_ABSENT`:
- It tracks the exact wall-clock start and finish times.
- If the duration $\ge \text{prolonged\_absence\_s}$ (default $10.0$s), it emits a `PROLONGED_ABSENCE` point event with metadata: `duration_s`, `threshold_s`, and `end_reason` (`face_returned`, `camera_unavailable`, etc.).

### Step 10: Non-Blocking Evidence Frame Storage (`frame_store.py`)
If enabled, `BufferedFrameStore` evaluates its policy (`on_incident`, `periodic`, `all`):
- When an incident occurs (`IDENTITY_MISMATCH`, `MULTIPLE_FACES`, `PROLONGED_ABSENCE`), a deep copy of the frame is queued asynchronously.
- The background thread saves full-resolution JPEGs and face crops to `evidence/<session_id>/` and writes file records to the database.

### Step 11: Decoupled Event Publishing (`event_publisher.py`)
Events pass through an `EventBus`:
- The primary sink appends JSON Lines metadata to `logs/events_<session_id>.jsonl`.
- `BufferedPublisher` dispatches events asynchronously to downstream subscribers (WebSocket servers, webhooks, or MySQL) without stalling CV capture.

### Step 12: Real-Time Relational Persistence (`database.py`)
When `--mysql` is enabled:
- `DatabaseSink` upserts session status and logs debounced events into MySQL.
- `BufferedDetectionStore` batches raw bounding boxes ($x, y, w, h$, confidence) and issues bulk `executemany` inserts.

### Step 13: Operational Diagnostics & Health Monitoring (`health.py`, `metrics.py`)
Throughout execution, `HealthMonitor` tracks:
- Frame acquisition latency, analysis latency (p50 / p95), and FPS.
- System and process CPU % and RSS memory usage via `psutil`.
- Pipeline status: `HEALTHY`, `DEGRADED`, or `UNHEALTHY`.

### Step 14: Session Termination & Cleanup (`session_binding.py`, `monitoring_service.py`)
On `stop_monitoring()`:
- Worker thread is signaled to exit and joined cleanly.
- Camera and detector native handles are released.
- `SESSION_ENDED` event is emitted.
- All background frame and detection queues are drained.

### Step 15: Post-Session Analytics & Sufficiency Audit (`accuracy_report.py`, `data_sufficiency.py`, `uncertainty.py`)
The completed event log is analyzed:
- Computes presence ratio, camera availability ratio, and active detection coverage.
- Evaluates `DataSufficiencyCriteria` (e.g. min duration, max interruptions) $\to$ flags insufficient monitoring data.
- Evaluates `UncertaintyAssessment` $\to$ enforces the rule that camera drops and blind frames are **never** treated as misconduct.

---

## 3. Module-by-Module Technical Reference

### Core Acquisition & Preprocessing

#### `exam_monitor/config.py`
Immutable dataclass holding all operational parameters:
- `capture_width`, `capture_height`, `capture_fps`
- `process_width`, `process_every_n`, `sample_target_fps`
- `haar_scale_factor`, `haar_min_neighbors`, `haar_min_weight`
- `dnn_score_threshold`, `dnn_model_path`
- `dark_mean_luma`, `bright_mean_luma`
- `hold_*` debounce durations
- `prolonged_absence_s`, `stall_s`
- `enable_identity_verification`, `identity_backend`, `identity_threshold`
- `frame_storage_policy`, `frame_storage_dir`, `frame_jpeg_quality`

#### `exam_monitor/camera.py`
Unified abstraction over image sources:
- **`Camera`**: Wraps `cv2.VideoCapture`. Exposes non-raising `read() -> (ok, frame)` with consecutive failure tracking, pacing sleep for recorded video files, and automatic rate-limited reopening.
- **`_backends()`**: Selects OS-appropriate video capture drivers (DSHOW, MSMF, AVFoundation, V4L2).

#### `exam_monitor/camera_probe.py`
Hardware vs permission preflight diagnostics:
- **`check_camera()`**: Attempts probe capture and queries OS permissions.
- **`inspect_os()`**: Checks registry keys on Windows (`SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam`), TCC database on macOS, or `/dev/video*` permissions on Linux.
- **`hint_for()`**: Emits actionable user guidance (e.g. *"Enable camera access in Windows Settings $\to$ Privacy"*).

#### `exam_monitor/meet_capture.py`
Browser-based frame acquisition:
- **`MeetCapture`**: Playwright-driven Chromium client that joins a video conference URL (Google Meet, Zoom, Teams, Jitsi), injects a JavaScript canvas bridge into the DOM, and streams the student's local `<video>` tile back as JPEG frames.

#### `exam_monitor/preprocess.py`
OpenCV image processing utilities:
- `bgr_to_rgb()`, `to_gray()`, `resize_to_width()`
- `clahe()`: Contrast Limited Adaptive Histogram Equalization for brightening shadows.
- `gaussian_denoise()`, `median_denoise()`, `bilateral_denoise()`
- `frame_issue()`: Validates average frame luminance to guard against dark or blown-out frames.

---

### Detection, Recognition & Analysis

#### `exam_monitor/detector.py`
Face detection engine:
- **`Detection`**: Dataclass with `box: (x, y, w, h)` and `confidence: float`.
- **`FaceDetector`**: Protocol specifying `name`, `last_timing`, and `detect(bgr)`.
- **`HaarFaceDetector`**: Fast frontal face cascade classifier using integral images.
- **`YuNetDetector`**: OpenCV DNN ONNX detector (`cv2.FaceDetectorYN`) with facial landmarks.
- **`build_detector()`**: Factory function.

#### `exam_monitor/recognition.py`
Facial identity verification:
- **`IdentityVerifier`**: Enrolls student reference photos and verifies detected live face crops.
- **`SpatialHistogramRecognizer`**: Multi-region spatial texture and gradient orientation histogram embeddings. Runs 100% offline with standard OpenCV/NumPy.
- **`SFaceRecognizer`**: High-accuracy deep neural network face recognizer via `cv2.FaceRecognizerSF`.
- **`LBPHFaceRecognizerWrapper`**: Local Binary Pattern Histogram recognizer using `cv2.face`.
- **`build_face_recognizer()`**: Factory returning the optimal recognizer backend.

#### `exam_monitor/pipeline.py`
Frame analysis coordinator:
- **`analyze_frame()`**: Coordinates `frame_issue()`, `detector.detect()`, and optional `identity_verifier.verify_frame_detection()`. Returns raw observation tuple `(EventType, list[Detection], details_dict)`.

---

### Event Debouncing & Absence Tracking

#### `exam_monitor/events.py`
Event models and debounced state machine:
- **`EventType`**: Enum defining `SESSION_STARTED`, `SESSION_ENDED`, `SESSION_INTERRUPTED`, `FACE_PRESENT`, `FACE_ABSENT`, `MULTIPLE_FACES`, `IDENTITY_MISMATCH`, `DETECTION_UNAVAILABLE`, `CAMERA_UNAVAILABLE`, `CAMERA_PERMISSION_DENIED`, `PROLONGED_ABSENCE`, `REFERENCE_ENROLLED`.
- **`Event`**: Dataclass holding timestamp UTC, monotonic clock, frame ID, and details JSON.
- **`IntegrityStateMachine`**: Debouncing state machine. Compares pending observations against hold times; emits events strictly on confirmed state transitions.
- **`JsonlSink`**: Thread-safe append-only line-buffered JSON Lines sink.
- **`ListSink`**: In-memory sink for testing and unit tests.

#### `exam_monitor/absence.py`
Prolonged absence management:
- **`AbsenceEpisode`**: Record of an absence interval (`start_utc`, `end_utc`, `duration_s`, `end_reason`).
- **`AbsenceTracker`**: Tracks confirmed `FACE_ABSENT` states. Emits `PROLONGED_ABSENCE` only if duration exceeds `prolonged_absence_s`.

---

### Session Binding & Service Orchestration

#### `exam_monitor/session_binding.py`
Session association and isolation:
- **`validate_session_id()`**: Enforces regex `^[A-Za-z0-9_-]{8,64}$` to protect against path traversal and SQL injection.
- **`SessionMonitor`**: Bound coordinator ensuring every emitted event bears the validated session ID.
- **`MonitoringStatus`**: Immutable thread-safe snapshot of active monitoring state.
- **`MonitoringRegistry`**: Singleton registry preventing duplicate concurrent monitors on the same session ID.

#### `exam_monitor/monitoring_service.py`
Worker thread orchestration:
- **`MonitoringService`**: Manages `start_monitoring()` and `stop_monitoring()`.
- **`_Worker`**: Dedicated daemon thread. Owns the exclusive lifecycle of `cv2.VideoCapture`, executes frame sampling, calls `analyze_frame()`, dispatches evidence frames, and updates snapshots.

---

### Evidence Storage & MySQL Persistence

#### `exam_monitor/frame_store.py`
Incident evidence persistence:
- **`FrameStoragePolicy`**: Enum (`NEVER`, `ON_INCIDENT`, `PERIODIC`, `REFERENCE_ONLY`, `ALL`).
- **`FrameStore`**: Synchronous filesystem writer saving full frames and cropped faces.
- **`BufferedFrameStore`**: Asynchronous background thread draining an in-memory queue to eliminate I/O lag.

#### `exam_monitor/database.py`
MySQL integration:
- **`DBConfig`** & **`DatabaseManager`**: Connection pool wrapper (`mysql.connector.pooling.MySQLConnectionPool`).
- **`DatabaseSink`**: Writes `sessions` and `events` rows.
- **`DetectionStore`** & **`BufferedDetectionStore`**: Bulk-inserts per-frame raw bounding box detections.
- **`SummaryStore`**: Upserts final session accuracy reports into `session_summaries`.

#### `exam_monitor/mysql_cli.py`
CLI connection utilities:
- `add_mysql_args()`, `connect_mysql_from_args()`, `start_mysql_sync()`.

---

### Health, Metrics & Pub/Sub

#### `exam_monitor/metrics.py`
Hardware and performance measurement:
- **`LatencyTracker`**: Tracks microsecond timing for frame capture, preprocessing, inference, and debouncing (p50, p95, max).
- **`FpsMeter`**: Rolling FPS calculation over fixed time windows.
- **`ResourceMonitor`**: Measures process and system CPU % and RSS memory usage using `psutil`.

#### `exam_monitor/health.py`
Operational diagnostics:
- **`HealthMonitor`**: Real-time component health tracking (`HEALTHY`, `DEGRADED`, `UNHEALTHY`).
- **`DiagnosticReport`**: Aggregated diagnostic snapshot for REST/health-check endpoints.

#### `exam_monitor/event_publisher.py`
Decoupled Publish/Subscribe:
- **`EventBus`**: Event sink wrapper fanning out events to multiple consumers.
- **`BufferedPublisher`**: Asynchronous queue worker isolating remote consumers from the core worker thread.

---

### Post-Session Analytics & Uncertainty Guards

#### `exam_monitor/accuracy_report.py`
Session audit generation:
- **`DetectionInterval`**: Contiguous duration in a confirmed monitoring state.
- **`AccuracyReport`**: Computes total monitored duration, presence ratio, camera uptime ratio, detection coverage ratio, confidence percentiles, and aggregated interval timelines.

#### `exam_monitor/data_sufficiency.py`
Data sufficiency audit:
- **`DataSufficiencyCriteria`**: Threshold criteria (minimum duration, minimum camera uptime, max interruptions).
- **`evaluate_session_sufficiency()`**: Evaluates session data and returns categorized `InsufficientDataReason` codes.

#### `exam_monitor/uncertainty.py`
Uncertainty metrics & misconduct guards:
- **`UncertaintyAssessment`**: Distinguishes confirmed observations from uncertain time (`DETECTION_UNAVAILABLE`, `CAMERA_UNAVAILABLE`).
- **`MisconductEvaluation`**: Enforces the invariant that missing webcams or dark frames are **never** classified as misconduct.

---

### Evaluation, Simulation & Replay

#### `exam_monitor/replay.py`
Deterministic regression replay:
- **`VirtualClock`** & **`replay_video()`**: Feeds recorded test videos through the real pipeline deterministically using video PTS (Presentation Time Stamps).

#### `exam_monitor/condition_comparison.py`
Detection quality comparisons:
- **`compare_image_results()`**: Benchmarks detection performance across lighting, angles, and occlusions.

#### `exam_monitor/error_simulation.py`
Fault injection:
- **`SimulatedErrorDetector`**: Injects controlled faults (`FALSE_NEGATIVE`, `FALSE_POSITIVE`, `DETECTOR_EXCEPTION`, `BLIND_FRAME`, `CONFIDENCE_NOISE`, `CAMERA_DROPOUT`) to test downstream scoring resilience.

---

## 4. Event Contracts & State Machine Specification

### State Event Matrix

| Event Type | Condition (Per Analysed Frame) | Hold Before Confirmation | Payload `details` | Meaning for Human Reviewer |
|---|---|---|---|---|
| `FACE_PRESENT` | Exactly 1 face detected matching enrolled reference | 0.5 s | `n_faces, max_confidence, detector, identity_verified` | Normal. Candidate is present and verified. |
| `IDENTITY_MISMATCH` | Exactly 1 face detected, but fails identity match | 2.0 s | `n_faces, similarity, threshold, identity_backend` | Integrity warning: possible proxy test-taker. |
| `FACE_ABSENT` | 0 faces detected | 3.0 s | `n_faces, max_confidence, detector` | Candidate absent, looking away, or detector miss. |
| `MULTIPLE_FACES` | 2+ faces detected | 1.5 s | `n_faces, max_confidence, detector` | Second person in frame, photo, or background reflection. |
| `DETECTION_UNAVAILABLE` | Unusable frame (dark/blown out) or detector error | 1.0 s | `reason, error` | Monitoring is blind. Not evidence of misconduct. |
| `CAMERA_UNAVAILABLE` | Frame capture read fails continuously | 2.0 s | `previous_state, why` | Camera unplugged or claimed by another application. |
| `CAMERA_PERMISSION_DENIED` | Camera fails and OS reports access blocked | 0.5 s | `problem, permission, hint` | Operating system privacy settings block camera feed. |
| `PROLONGED_ABSENCE` | Confirmed absence $\ge \text{prolonged\_absence\_s}$ | Immediate point event | `duration_s, threshold_s, end_reason` | Recorded long absence episode. |
| `REFERENCE_ENROLLED` | Candidate reference identity enrolled | Immediate point event | `reference_count, backend` | Initial student identity template registered. |
| `SESSION_INTERRUPTED` | Gap between analyzed frames $> 2.0$s | Immediate point event | `gap_s` | Pipeline or OS stalled. Gap excluded from absence. |
| `SESSION_STARTED` | Session initialized | Immediate lifecycle | `{}` | Session monitoring started. |
| `SESSION_ENDED` | Session stopped | Immediate lifecycle | `final_state` | Session monitoring concluded. |

---

## 5. Database Architecture & Data Flow

When MySQL sync is activated (`--mysql`), data flows into five relational tables:

```mermaid
erDiagram
    sessions ||--o{ events : "1 to N"
    sessions ||--o{ detections : "1 to N"
    sessions ||--o{ evidence_frames : "1 to N"
    sessions ||--|| session_summaries : "1 to 1"

    sessions {
        varchar session_id PK
        datetime start_time
        datetime end_time
        varchar final_state
    }
    events {
        bigint id PK
        varchar session_id FK
        varchar type
        datetime ts_utc
        double ts_mono
        int frame_id
        json details
    }
    detections {
        bigint id PK
        varchar session_id FK
        int frame_id
        int box_x
        int box_y
        int box_w
        int box_h
        double confidence
    }
    session_summaries {
        varchar session_id PK, FK
        double total_monitored_s
        double presence_ratio
        double camera_availability_ratio
        double detection_coverage_ratio
        boolean is_sufficient
        varchar sufficiency_reasons
        json summary_json
    }
    evidence_frames {
        bigint id PK
        varchar session_id FK
        int frame_id
        varchar event_type
        varchar file_path
        varchar crop_path
        datetime ts_utc
        json details
    }
```

---

## 6. CLI & Operational Entrypoints

### 1. Live Proctoring Preview (`preview.py`)
```bash
# Basic run with camera validation
python preview.py --session-id EXAM-2026-S0001 --require-camera

# With candidate identity verification
python preview.py --session-id EXAM-2026-S0001 --verify-identity --reference-image candidate.jpg

# With evidence frame capture on incidents
python preview.py --session-id EXAM-2026-S0001 --store-frames on_incident --evidence-dir evidence/

# With live MySQL sync
python preview.py --session-id EXAM-2026-S0001 --mysql --mysql-user root --mysql-port 3306
```

### 2. Video Meeting Proctoring (`meet_monitor.py`)
```bash
python meet_monitor.py --session-id EXAM-MEET-001 --meet-url "https://meet.google.com/abc-defg-hij"
```

### 3. Camera Preflight Check (`check_camera.py`)
```bash
python check_camera.py --source 0
```

### 4. Post-Session Audit & Accuracy Reports (`accuracy_report.py`)
```bash
# Generate report and check data sufficiency
python accuracy_report.py logs/events_EXAM-2026-S0001.jsonl --check-sufficiency

# Export all session summaries to JSON and CSV
python accuracy_report.py --json output/summaries.json --csv output/summaries.csv
```

### 5. Benchmark & Regression Testing
```bash
# Measure latency and achievable FPS
python benchmark.py --source 0 --frames 300 --json output/bench.json

# Model downloads (YuNet detection and SFace recognition)
python download_model.py --all

# Run complete test suite
python -m pytest -q
```

---

## 7. Integration Guide for Main Platform (Backend & Reviewer UI)

When embedding this CV engine into your team's main service architecture:

### 1. Backend Service Integration (FastAPI / Flask / Django)
Do not shell out to `preview.py`. Import `MonitoringService` directly:

```python
from exam_monitor.config import Config
from exam_monitor.monitoring_service import MonitoringService
from exam_monitor.session_binding import MonitoringRegistry
from exam_monitor.events import JsonlSink
from pathlib import Path

# Initialize registry and service once at app startup
cfg = Config(
    enable_identity_verification=True,
    frame_storage_policy="on_incident",
    frame_storage_dir="evidence"
)
registry = MonitoringRegistry(cfg, lambda sid: JsonlSink(Path(f"logs/events_{sid}.jsonl")))
service = MonitoringService(cfg, registry)

# Start monitoring when a candidate begins an exam
service.start_monitoring(
    session_id="EXAM-2026-S0001",
    source=0,                       # or RTSP / browser stream URL
    detector="yunet",               # or "haar"
    require_camera=True
)

# Polling status in an API route
status = service.get_status("EXAM-2026-S0001")
print(f"Current state: {status.state}, Absence duration: {status.absence_ongoing_s}s")

# End monitoring on exam submission
stop_result = service.stop_monitoring("EXAM-2026-S0001")
```

### 2. Reviewer UI Integration
Human reviewers evaluate flags using two sources:
1. **`session_summaries`**: Display high-level metrics (`camera_availability_ratio`, `presence_ratio`, and `is_sufficient`).
2. **`evidence_frames` & `events`**: Display incident snapshots linked to specific timestamps (`IDENTITY_MISMATCH`, `MULTIPLE_FACES`, `PROLONGED_ABSENCE`) so reviewers can verify flags with one click.
