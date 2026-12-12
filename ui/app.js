(() => {
  "use strict";

  const state = {
    activeSessionId: null,
    isRunning: false,
    ws: null,
    browserWs: null,
    browserStream: null,
    browserTimer: null,
    liveEvents: [],
    currentEventsSession: null,
    currentReportSession: null,
    allEventsCache: [],
    evidenceItems: [],
    selectedEvidence: new Set(),
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function fmtPct(ratio) {
    if (ratio === null || ratio === undefined) return "—";
    return `${(ratio * 100).toFixed(1)}%`;
  }

  function fmtNum(val, digits = 2, suffix = "") {
    if (val === null || val === undefined) return "—";
    return `${Number(val).toFixed(digits)}${suffix}`;
  }

  function stateTone(st) {
    if (!st) return "neutral";
    if (st === "FACE_PRESENT" || st === "REFERENCE_ENROLLED") return "ok";
    if (st === "FACE_ABSENT" || st === "DETECTION_UNAVAILABLE" || st === "SESSION_INTERRUPTED") return "warn";
    if (st === "MULTIPLE_FACES" || st === "IDENTITY_MISMATCH" || st === "CAMERA_UNAVAILABLE" || st === "CAMERA_PERMISSION_DENIED" || st === "PROLONGED_ABSENCE") return "bad";
    return "neutral";
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showAlert(title, msg, kind = "info") {
    const banner = $("live-alert-banner");
    banner.className = `alert-banner ${kind}`;
    $("live-alert-title").textContent = title;
    $("live-alert-msg").textContent = msg;
    banner.classList.remove("hidden");
  }

  function hideAlert() {
    $("live-alert-banner").classList.add("hidden");
  }

  // ---------------------------------------------------------------------------
  // Navigation
  // ---------------------------------------------------------------------------
  function switchView(viewName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    const cornerBackendBtn = $("btn-corner-backend");
    if (cornerBackendBtn) {
      cornerBackendBtn.classList.toggle("active", viewName === "backend");
    }
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });

    if (viewName === "events") {
      refreshSessionSelectors().then(() => {
        const sid = $("sel-events-session").value;
        if (sid) loadEventsAndEvidence(sid);
      });
    } else if (viewName === "reports") {
      refreshSessionSelectors().then(() => {
        const sid = $("sel-report-session").value;
        if (sid) loadReport(sid);
      });
    } else if (viewName === "backend") {
      refreshBackendStatus();
    }
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  if ($("btn-corner-backend")) {
    $("btn-corner-backend").addEventListener("click", () => switchView("backend"));
  }

  $("btn-goto-events").addEventListener("click", () => switchView("events"));
  $("btn-mini-events-all").addEventListener("click", () => switchView("events"));
  $("btn-goto-reports").addEventListener("click", () => switchView("reports"));
  $("btn-dismiss-alert").addEventListener("click", hideAlert);

  // ---------------------------------------------------------------------------
  // Initial Data Loading
  // ---------------------------------------------------------------------------
  function genSessionId() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
    $("inp-session-id").value = `DEMO-${stamp}`;
  }

  $("btn-gen-sid").addEventListener("click", genSessionId);

  async function loadSources() {
    const res = await fetch("/api/sources");
    const data = await res.json();

    const selSource = $("sel-source");
    selSource.innerHTML = "";
    const addGroup = (label, items) => {
      if (!items || !items.length) return;
      const og = document.createElement("optgroup");
      og.label = label;
      items.forEach((it) => {
        const opt = document.createElement("option");
        opt.value = it.value;
        opt.textContent = it.label;
        og.appendChild(opt);
      });
      selSource.appendChild(og);
    };
    addGroup("Webcams", data.cameras);
    addGroup("Sample Videos (No Webcam Needed)", data.videos);
    addGroup("Sample Images", data.images);

    const selDet = $("sel-detector");
    selDet.innerHTML = "";
    data.detectors.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.id;
      opt.textContent = d.label;
      opt.disabled = !d.available;
      selDet.appendChild(opt);
    });

    const selPolicy = $("sel-storage-policy");
    selPolicy.innerHTML = "";
    data.storage_policies.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      if (p === "on_incident") opt.selected = true;
      selPolicy.appendChild(opt);
    });
  }

  async function refreshSessionSelectors() {
    const res = await fetch("/api/sessions");
    const data = await res.json();
    const sessions = data.sessions || [];

    const populate = (sel, preferred, includeAll = false) => {
      const prev = preferred || sel.value;
      sel.innerHTML = "";
      if (includeAll) {
        const allOpt = document.createElement("option");
        allOpt.value = "ALL";
        allOpt.textContent = "All Sessions (Combined)";
        sel.appendChild(allOpt);
      }
      if (!sessions.length) {
        if (!includeAll) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "No sessions found";
          sel.appendChild(opt);
        }
        return;
      }
      sessions.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.session_id;
        const tag = s.active ? " [LIVE]" : "";
        opt.textContent = `${s.session_id}${tag} (${s.event_count} events)`;
        sel.appendChild(opt);
      });
      if (prev && (prev === "ALL" && includeAll || sessions.some((s) => s.session_id === prev))) {
        sel.value = prev;
      } else if (state.activeSessionId && sessions.some((s) => s.session_id === state.activeSessionId)) {
        sel.value = state.activeSessionId;
      } else if (sessions.length) {
        sel.value = sessions[0].session_id;
      }
    };

    populate($("sel-events-session"), state.currentEventsSession, true);
    populate($("sel-report-session"), state.currentReportSession, false);
  }

  // ---------------------------------------------------------------------------
  // Camera Probe & Reference Upload
  // ---------------------------------------------------------------------------
  $("btn-probe-camera").addEventListener("click", async () => {
    const source = $("sel-source").value;
    const btn = $("btn-probe-camera");
    btn.disabled = true;
    btn.textContent = "Probing...";
    try {
      const res = await fetch("/api/camera/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
      });
      const data = await res.json();
      if (data.ok) {
        showAlert("Camera Ready", `Source "${source}" is accessible (${data.detail || "OK"}).`, "success");
      } else {
        showAlert(
          `Camera Issue (${data.problem || "unavailable"})`,
          `${data.detail || ""} — ${data.hint || ""}`,
          "error"
        );
      }
    } catch (err) {
      showAlert("Probe Failed", String(err), "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Probe Camera";
    }
  });

  $("file-ref-upload").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      const res = await fetch("/api/upload-reference", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, data_base64: reader.result }),
      });
      const data = await res.json();
      $("inp-ref-path").value = data.path;
      $("chk-identity").checked = true;
      showAlert("Reference Uploaded", `Enrolled photo: ${data.filename}`, "success");
    };
    reader.readAsDataURL(file);
  });

  // ---------------------------------------------------------------------------
  // Start / Stop Monitoring & Live WebSocket Sync
  // ---------------------------------------------------------------------------
  $("btn-start-stop").addEventListener("click", async () => {
    if (state.isRunning) {
      await stopMonitoring();
    } else {
      await startMonitoring();
    }
  });

  async function startMonitoring() {
    hideAlert();
    const sid = $("inp-session-id").value.trim();
    const payload = {
      session_id: sid || null,
      source: $("sel-source").value,
      detector: $("sel-detector").value,
      sample_fps: Number($("inp-sample-fps").value) || 5,
      absence_threshold: Number($("inp-absence-th").value) || 10,
      frame_storage_policy: $("sel-storage-policy").value,
      enable_identity_verification: $("chk-identity").checked,
      reference_image_path: $("inp-ref-path").value.trim(),
      identity_threshold: Number($("inp-id-threshold").value) || 0.60,
      backend_sync: $("chk-backend-sync").checked,
    };

    const btn = $("btn-start-stop");
    btn.disabled = true;
    btn.textContent = "Starting...";

    try {
      const res = await fetch("/api/sessions/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = typeof data.detail === "object"
          ? `${data.detail.detail || ""} ${data.detail.hint || ""}`
          : (data.detail || "Failed to start session");
        showAlert("Cannot Start Monitoring", msg, "error");
        btn.disabled = false;
        btn.textContent = "Start Monitoring";
        return;
      }

      const activeSid = data.status.session_id;
      state.activeSessionId = activeSid;
      state.isRunning = true;
      state.liveEvents = [];
      state.currentEventsSession = activeSid;
      state.currentReportSession = activeSid;
      $("inp-session-id").value = activeSid;
      $("mini-events-list").innerHTML = "";
      $("nav-event-count").textContent = "0";

      // Update UI running state
      btn.disabled = false;
      btn.textContent = "Stop Monitoring";
      btn.className = "btn btn-danger";
      $("nav-live-dot").classList.add("running");
      $("btn-enroll-live").disabled = !payload.enable_identity_verification;
      $("identity-live-pill").textContent = payload.enable_identity_verification
        ? (data.meta.identity_enrolled ? "Identity: Enrolled" : "Identity: Waiting for enrollment")
        : "Identity verification: Off";

      // Start MJPEG stream
      const img = $("live-video-img");
      img.src = `/api/sessions/${encodeURIComponent(activeSid)}/stream?t=${Date.now()}`;
      img.classList.remove("hidden");
      $("video-placeholder").classList.add("hidden");

      connectWebSocket(activeSid);
      if (payload.source === "browser") {
        startBrowserWebcamStream(activeSid, payload.sample_fps || 5);
      }
      refreshSessionSelectors();
    } catch (err) {
      showAlert("Start Error", String(err), "error");
      btn.disabled = false;
      btn.textContent = "Start Monitoring";
    }
  }

  async function stopMonitoring() {
    const sid = state.activeSessionId;
    if (!sid) return;
    const btn = $("btn-start-stop");
    btn.disabled = true;
    btn.textContent = "Stopping...";
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/stop`, { method: "POST" });
      const data = await res.json();
      setStoppedUI();
      if (data.report) {
        renderReport(data.report);
      }
      refreshSessionSelectors();
    } catch (err) {
      showAlert("Stop Error", String(err), "error");
      setStoppedUI();
    }
  }

  function setStoppedUI() {
    state.isRunning = false;
    const btn = $("btn-start-stop");
    btn.disabled = false;
    btn.textContent = "Start Monitoring";
    btn.className = "btn btn-primary";
    $("nav-live-dot").classList.remove("running");
    $("btn-enroll-live").disabled = true;
    $("live-video-img").src = "";
    $("live-video-img").classList.add("hidden");
    $("video-placeholder").classList.remove("hidden");
    $("ws-dot").className = "ws-dot";
    $("ws-text").textContent = "Stopped";
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    stopBrowserWebcamStream();
  }

  async function startBrowserWebcamStream(sid, targetFps) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      state.browserStream = stream;
      const video = document.createElement("video");
      video.srcObject = stream;
      video.muted = true;
      await video.play();

      const canvas = document.createElement("canvas");
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext("2d");

      const proto = location.protocol === "https:" ? "wss" : "ws";
      const bws = new WebSocket(`${proto}://${location.host}/ws/browser-ingest/${encodeURIComponent(sid)}`);
      state.browserWs = bws;

      const intervalMs = Math.max(80, Math.round(1000 / Math.min(15, Math.max(1, targetFps))));
      bws.onopen = () => {
        state.browserTimer = setInterval(() => {
          if (!state.isRunning || bws.readyState !== WebSocket.OPEN) return;
          ctx.drawImage(video, 0, 0, 640, 480);
          canvas.toBlob((blob) => {
            if (blob && bws.readyState === WebSocket.OPEN) {
              bws.send(blob);
            }
          }, "image/jpeg", 0.78);
        }, intervalMs);
      };
    } catch (err) {
      showAlert("Browser Webcam Blocked", `Could not access your browser camera: ${err.message || err}`, "error");
    }
  }

  function stopBrowserWebcamStream() {
    if (state.browserTimer) {
      clearInterval(state.browserTimer);
      state.browserTimer = null;
    }
    if (state.browserWs) {
      state.browserWs.close();
      state.browserWs = null;
    }
    if (state.browserStream) {
      state.browserStream.getTracks().forEach((t) => t.stop());
      state.browserStream = null;
    }
  }

  $("btn-enroll-live").addEventListener("click", async () => {
    if (!state.activeSessionId) return;
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(state.activeSessionId)}/enroll-live`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) {
        showAlert("Enrollment Failed", data.detail || "Could not enroll face", "error");
        return;
      }
      $("identity-live-pill").textContent = `Identity: Enrolled (${data.backend}, ${data.reference_count} ref)`;
      showAlert("Face Enrolled", `Candidate face enrolled using ${data.backend} backend.`, "success");
    } catch (err) {
      showAlert("Enrollment Error", String(err), "error");
    }
  });

  function connectWebSocket(sid) {
    if (state.ws) {
      state.ws.close();
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live/${encodeURIComponent(sid)}`);
    state.ws = ws;

    ws.onopen = () => {
      $("ws-dot").className = "ws-dot connected";
      $("ws-text").textContent = "Live Sync";
    };

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.kind === "tick") {
        if (msg.health) renderHealth(msg.health);
        if (msg.snapshot) renderSnapshot(msg.snapshot);
        if (msg.status) renderStatus(msg.status);
        if (msg.backend_sync) {
          const b = msg.backend_sync;
          $("live-backend-sync-stats").textContent =
            `Synced: ${b.published} | Dup: ${b.duplicates} | Err: ${b.failed}` +
            (b.last_error ? ` (${b.last_error})` : "");
        }
        if (msg.live_report && $("sel-report-session").value === sid) {
          renderReport(msg.live_report);
        }
        if (!msg.running && state.isRunning) {
          setStoppedUI();
        }
      } else if (msg.kind === "event") {
        appendLiveEvent(msg.event);
        if ($("view-events").classList.contains("active") && $("sel-events-session").value === sid) {
          loadEventsAndEvidence(sid);
        }
      }
    };

    ws.onerror = () => {
      $("ws-dot").className = "ws-dot error";
      $("ws-text").textContent = "Sync Error";
    };

    ws.onclose = () => {
      if (state.isRunning) {
        $("ws-dot").className = "ws-dot";
        $("ws-text").textContent = "Disconnected";
      }
    };
  }

  // ---------------------------------------------------------------------------
  // Live Renderers
  // ---------------------------------------------------------------------------
  function renderSnapshot(snap) {
    $("tel-fps").textContent = `${fmtNum(snap.fps, 1)} FPS`;
    $("tel-latency").textContent = `p50 ${fmtNum(snap.analyze_p50_ms, 1)} / p95 ${fmtNum(snap.analyze_p95_ms, 1)} ms`;
    $("tel-frames").textContent = `${snap.frames_analysed} / ${snap.frames_read} analysed`;

    const obs = snap.last_obs || "—";
    $("live-obs-badge").textContent = `raw: ${obs}`;

    $("live-face-count").textContent = `${snap.face_count} face${snap.face_count === 1 ? "" : "s"}`;
    $("det-max-conf").textContent = snap.face_count ? fmtNum(snap.max_confidence, 3) : "—";
    $("det-name").textContent = snap.last_details?.detector || snap.meta?.detector || "—";
    $("det-frame-id").textContent = `#${snap.frame_id}`;

    if (snap.last_details && snap.last_details.identity_similarity !== undefined) {
      const ok = snap.last_details.identity_verified ? "VERIFIED" : "MISMATCH";
      $("det-identity").textContent = `${ok} (${fmtNum(snap.last_details.identity_similarity, 3)})`;
    } else {
      $("det-identity").textContent = snap.meta?.identity_enabled ? "Waiting" : "Off";
    }

    const tbody = $("live-boxes-tbody");
    if (!snap.detections || !snap.detections.length) {
      const reason = snap.last_details?.reason ? `Reason: ${snap.last_details.reason}` : "No faces in current frame.";
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">${escapeHtml(reason)}</td></tr>`;
      return;
    }

    tbody.innerHTML = snap.detections
      .map((d, idx) => {
        const [x, y, w, h] = d.box;
        const conf = d.confidence;
        const pct = Math.min(100, Math.max(0, conf <= 1.0 ? conf * 100 : Math.min(100, (conf / 10) * 100)));
        const extra = idx === 0 && snap.last_details?.identity_similarity !== undefined
          ? `id_sim=${snap.last_details.identity_similarity} (${snap.last_details.identity_backend})`
          : `area=${w * h}px²`;
        return `
          <tr>
            <td class="mono">#${idx + 1}</td>
            <td class="mono">[${x}, ${y}, ${w}, ${h}]</td>
            <td>
              <div class="conf-bar-wrap">
                <div class="conf-bar"><div class="conf-bar-fill" style="width:${pct.toFixed(0)}%"></div></div>
                <span class="mono">${fmtNum(conf, 3)}</span>
              </div>
            </td>
            <td class="mono">${escapeHtml(extra)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderStatus(st) {
    const label = st.state || "INITIALIZING";
    const badge = $("live-state-badge");
    badge.textContent = label;
    badge.className = `pill-state ${stateTone(st.state)}`;

    $("st-confirmed").textContent = label;
    $("st-last-event").textContent = st.last_event_type || "—";
    $("st-event-count").textContent = String(st.event_count ?? 0);
    $("nav-event-count").textContent = String(st.event_count ?? 0);
    $("st-absence-now").textContent = `${fmtNum(st.absence_ongoing_s, 1)} s`;
    $("st-prolonged").textContent = `${st.prolonged_absence_count ?? 0} (${fmtNum(st.prolonged_absence_total_s, 1)} s)`;
  }

  function renderHealth(health) {
    const ov = health.overall_status || "healthy";
    $("global-health-dot").className = `status-dot ${ov}`;
    $("global-health-text").textContent = `Health: ${ov}`;
    $("card-health-badge").className = `health-badge ${ov}`;
    $("card-health-badge").textContent = ov;

    const list = $("health-checks-list");
    const checks = health.checks || [];
    if (!checks.length) {
      list.innerHTML = `<div class="empty-cell">No component checks yet.</div>`;
      return;
    }
    list.innerHTML = checks
      .map((c) => `
        <div class="health-item">
          <div>
            <div class="health-item-name">${escapeHtml(c.component)}</div>
            <div class="health-item-detail">${escapeHtml(c.detail)}</div>
          </div>
          <span class="health-badge ${escapeHtml(c.status)}">${escapeHtml(c.status)}</span>
        </div>
      `)
      .join("");
  }

  function appendLiveEvent(ev) {
    state.liveEvents.unshift(ev);
    if (state.liveEvents.length > 30) state.liveEvents.pop();
    const list = $("mini-events-list");
    list.innerHTML = state.liveEvents
      .slice(0, 7)
      .map((e) => `
        <div class="mini-event-row">
          <span class="pill-state ${stateTone(e.type)}">${escapeHtml(e.type)}</span>
          <span class="mono">${escapeHtml(formatLocalTime(e.ts_utc))}</span>
        </div>
      `)
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Events & Storage View
  // ---------------------------------------------------------------------------
  $("sel-events-session").addEventListener("change", (e) => {
    state.currentEventsSession = e.target.value;
    if (e.target.value) loadEventsAndEvidence(e.target.value);
  });

  $("sel-events-filter").addEventListener("change", () => renderEventsTable());
  $("inp-events-search").addEventListener("input", () => renderEventsTable());
  $("btn-refresh-events").addEventListener("click", () => {
    const sid = $("sel-events-session").value;
    if (sid) loadEventsAndEvidence(sid);
  });

  if ($("btn-delete-session-storage")) {
    $("btn-delete-session-storage").addEventListener("click", async () => {
      const sid = $("sel-events-session").value;
      if (!sid) return;
      if (!confirm(`Delete all stored evidence frames, logs, and face references for ${sid}?`)) return;
      if (!confirm(`Are you sure? This permanently deletes all data for ${sid} and cannot be undone.`)) return;
      try {
        const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/storage`, {
          method: "DELETE",
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        await refreshSessionSelectors();
        const nextSid = $("sel-events-session").value;
        if (nextSid) {
          await loadEventsAndEvidence(nextSid);
        } else {
          $("events-tbody").innerHTML = '<tr><td colspan="5" class="empty-cell">No events recorded.</td></tr>';
          $("evidence-gallery").innerHTML = '<div class="empty-cell">No evidence frames saved.</div>';
        }
        showAlert("Session Deleted", `Removed stored data for ${sid}.`, "success");
      } catch (err) {
        showAlert("Delete Failed", String(err), "danger");
      }
    });
  }

  // Open evidence folder in OS file explorer
  if ($("btn-open-evidence-folder")) {
    $("btn-open-evidence-folder").addEventListener("click", async () => {
      const sid = $("sel-events-session").value;
      if (!sid) {
        showAlert("No Session", "Select a session first.", "warning");
        return;
      }
      try {
        const res = await fetch(
          `/api/sessions/${encodeURIComponent(sid)}/storage/open-folder`,
          { method: "POST" }
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        showAlert("Folder Opened", `Opened: ${data.path}`, "success");
      } catch (err) {
        showAlert("Open Folder Failed", String(err), "danger");
      }
    });
  }

  // Select All evidence
  if ($("btn-select-all-evidence")) {
    $("btn-select-all-evidence").addEventListener("click", () => {
      (state.evidenceItems || []).forEach((it) => state.selectedEvidence.add(it.filename));
      _updateSelectionUI();
    });
  }

  // Deselect All evidence
  if ($("btn-select-none-evidence")) {
    $("btn-select-none-evidence").addEventListener("click", () => {
      state.selectedEvidence.clear();
      _updateSelectionUI();
    });
  }

  // Delete Selected evidence frames
  if ($("btn-delete-selected-evidence")) {
    $("btn-delete-selected-evidence").addEventListener("click", async () => {
      const sid = $("sel-events-session").value;
      if (!sid || state.selectedEvidence.size === 0) return;
      const count = state.selectedEvidence.size;
      if (!confirm(`Delete ${count} selected evidence frame${count !== 1 ? "s" : ""} for session ${sid}? This cannot be undone.`)) return;
      try {
        const res = await fetch(
          `/api/sessions/${encodeURIComponent(sid)}/evidence`,
          {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filenames: [...state.selectedEvidence] }),
          }
        );
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const removedCount = (data.removed || []).length;
        showAlert("Evidence Deleted", `Removed ${removedCount} file${removedCount !== 1 ? "s" : ""}.`, "success");
        // Reload the gallery for this session
        await loadEventsAndEvidence(sid);
      } catch (err) {
        showAlert("Delete Failed", String(err), "danger");
      }
    });
  }

  async function loadEventsAndEvidence(sid) {
    try {
      const [evRes, imgRes] = await Promise.all([
        fetch(`/api/sessions/${encodeURIComponent(sid)}/events`),
        fetch(`/api/sessions/${encodeURIComponent(sid)}/evidence`),
      ]);
      if (!evRes.ok) {
        throw new Error(`Events request failed (${evRes.status})`);
      }
      const evData = await evRes.json();
      const imgData = imgRes.ok ? await imgRes.json() : { items: [] };

      const st = evData.storage || {};
      const sum = evData.summary || {};
      $("ev-log-path").textContent = st.log_path || "—";
      $("ev-log-meta").textContent =
        `${evData.count || 0} events · ${(st.log_size_bytes || 0).toLocaleString()} B · ` +
        `${sum.starts ?? 0} starts / ${sum.ends ?? 0} ends`;
      $("ev-evidence-dir").textContent = st.evidence_dir || "—";
      $("ev-evidence-count").textContent =
        `${st.evidence_files_count || 0} files · ${sum.incidents ?? 0} incidents`;

      state.allEventsCache = evData.events || [];
      renderEventsTable();
      renderEvidenceGallery(imgData.items || []);
    } catch (err) {
      $("events-tbody").innerHTML = `<tr><td colspan="5" class="empty-cell">Error loading events: ${escapeHtml(String(err))}</td></tr>`;
    }
  }

  function formatLocalTime(ts) {
    if (!ts) return "";
    const d = new Date(ts);
    if (Number.isNaN(d.getTime())) return String(ts).slice(11, 23);
    return d.toLocaleTimeString(undefined, {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
  }

  function formatTimestamp(ts) {
    if (!ts) return "Not recorded";
    const d = new Date(ts);
    if (Number.isNaN(d.getTime())) return ts;
    return d.toLocaleString(undefined, {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
  }

  function formatEventDetails(ev) {
    const d = ev.details || {};
    const chips = [];
    const addChip = (label, val) => {
      if (val === null || val === undefined || val === "") return;
      chips.push(`<span class="detail-chip"><span>${escapeHtml(label)}:</span><strong>${escapeHtml(String(val))}</strong></span>`);
    };

    if (d.detector) addChip("detector", d.detector);
    if (d.n_faces !== undefined) addChip("faces", d.n_faces);
    if (d.max_confidence !== undefined && d.max_confidence > 0) addChip("conf", Number(d.max_confidence).toFixed(3));
    if (d.final_state) addChip("final_state", d.final_state);
    if (d.previous_state) addChip("prev", d.previous_state);
    if (d.previous_duration_s !== undefined && d.previous_duration_s !== null) {
      addChip("prev_dur", `${Number(d.previous_duration_s).toFixed(2)}s`);
    }
    if (d.duration_s !== undefined) addChip("duration", `${Number(d.duration_s).toFixed(2)}s`);
    if (d.threshold_s !== undefined) addChip("threshold", `${Number(d.threshold_s).toFixed(1)}s`);
    if (d.end_reason) addChip("end_reason", d.end_reason);
    if (d.gap_s !== undefined) addChip("gap", `${Number(d.gap_s).toFixed(2)}s`);
    if (d.identity_verified !== undefined) addChip("identity", d.identity_verified ? "VERIFIED" : "MISMATCH");
    if (d.identity_similarity !== undefined) addChip("sim", Number(d.identity_similarity).toFixed(3));
    if (d.reason) addChip("reason", d.reason);
    if (d.problem) addChip("problem", d.problem);
    if (d.detail) addChip("detail", d.detail);
    if (d.hint) addChip("hint", d.hint);
    if (d.source) addChip("source", d.source);

    // Include any remaining keys not handled above
    const handled = new Set([
      "detector", "n_faces", "max_confidence", "final_state", "previous_state",
      "previous_duration_s", "duration_s", "threshold_s", "end_reason", "gap_s",
      "identity_verified", "identity_similarity", "identity_backend", "identity_threshold",
      "reason", "problem", "detail", "hint", "source", "start_utc", "end_utc",
    ]);
    for (const [k, v] of Object.entries(d)) {
      if (!handled.has(k) && v !== null && v !== undefined && v !== "") {
        addChip(k, typeof v === "object" ? JSON.stringify(v) : v);
      }
    }

    if (!chips.length) {
      if (ev.type === "SESSION_STARTED") addChip("lifecycle", "Session initialized");
      else if (ev.type === "SESSION_ENDED") addChip("lifecycle", "Session closed");
      else addChip("info", "No extra metadata");
    }
    return `<div class="detail-chips">${chips.join("")}</div>`;
  }

  function renderEventsTable() {
    const filter = $("sel-events-filter").value;
    const query = ($("inp-events-search").value || "").trim().toLowerCase();
    const rows = state.allEventsCache.filter((e) => {
      if (filter !== "ALL") {
        const normType = e.type === "DETECTION_FAILURE" ? "DETECTION_UNAVAILABLE" : e.type;
        if (normType !== filter) return false;
      }
      if (!query) return true;
      const hay = `${e.session_id || ""} ${e.type || ""} ${e.ts_utc || ""} ${JSON.stringify(e.details || {})}`.toLowerCase();
      return hay.includes(query);
    });
    $("ev-shown-count").textContent = `${rows.length} shown`;

    const tbody = $("events-tbody");
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No matching events stored.</td></tr>`;
      return;
    }

    // Show newest first
    const ordered = [...rows].reverse();
    tbody.innerHTML = ordered
      .map((e) => {
        const phase = (e.frame_id !== null && e.frame_id !== undefined)
          ? `<span class="mono">#${e.frame_id}</span>`
          : `<span class="phase-badge">LIFECYCLE</span>`;
        return `
          <tr>
            <td class="mono">${escapeHtml(e.session_id || "—")}</td>
            <td class="mono">${escapeHtml(formatTimestamp(e.ts_utc))}</td>
            <td><span class="pill-state ${stateTone(e.type)}">${escapeHtml(e.type)}</span></td>
            <td>${phase}</td>
            <td>${formatEventDetails(e)}</td>
          </tr>
        `;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Evidence selection state
  // ---------------------------------------------------------------------------

  function _updateSelectionUI() {
    const count = state.selectedEvidence.size;
    $("evidence-select-count").textContent = `${count} selected`;
    const delBtn = $("btn-delete-selected-evidence");
    if (delBtn) delBtn.disabled = count === 0;

    // Sync checkbox + card outline states
    document.querySelectorAll(".evidence-card[data-filename]").forEach((card) => {
      const fname = card.dataset.filename;
      const cb = card.querySelector(".ev-select-checkbox");
      const selected = state.selectedEvidence.has(fname);
      card.classList.toggle("selected", selected);
      if (cb) cb.checked = selected;
    });
  }

  function renderEvidenceGallery(items) {
    state.evidenceItems = items;
    state.selectedEvidence.clear();
    const gal = $("evidence-gallery");

    if (!items.length) {
      gal.innerHTML = `<div class="empty-cell">No evidence frames stored for this session.</div>`;
      _updateSelectionUI();
      return;
    }

    gal.innerHTML = items
      .map((it) => `
        <div class="evidence-card" data-filename="${escapeHtml(it.filename)}">
          <input type="checkbox" class="ev-select-checkbox" title="Select this frame" />
          <a href="${it.url}" target="_blank" rel="noopener">
            <img src="${it.url}" alt="${escapeHtml(it.filename)}" loading="lazy" />
          </a>
          <div class="evidence-meta">
            <span class="mono">${escapeHtml(it.filename)}</span>
            ${it.crop_url ? `<a class="evidence-crop-link" href="${it.crop_url}" target="_blank" rel="noopener">View Face Crop →</a>` : ""}
          </div>
        </div>
      `)
      .join("");

    // Wire up per-card checkbox clicks
    gal.querySelectorAll(".evidence-card[data-filename]").forEach((card) => {
      const cb = card.querySelector(".ev-select-checkbox");
      const fname = card.dataset.filename;

      cb.addEventListener("click", (e) => {
        e.stopPropagation(); // prevent the anchor link from firing
        if (cb.checked) {
          state.selectedEvidence.add(fname);
        } else {
          state.selectedEvidence.delete(fname);
        }
        card.classList.toggle("selected", cb.checked);
        _updateSelectionUI();
      });

      // Clicking anywhere on the card (but not the link/crop link) also toggles selection
      card.addEventListener("click", (e) => {
        if (e.target.tagName === "A" || e.target.tagName === "INPUT") return;
        const nowSelected = !state.selectedEvidence.has(fname);
        if (nowSelected) {
          state.selectedEvidence.add(fname);
        } else {
          state.selectedEvidence.delete(fname);
        }
        _updateSelectionUI();
      });
    });

    _updateSelectionUI();
  }

  // ---------------------------------------------------------------------------
  // Reports & Analytics View
  // ---------------------------------------------------------------------------
  $("sel-report-session").addEventListener("change", (e) => {
    state.currentReportSession = e.target.value;
    if (e.target.value) loadReport(e.target.value);
  });

  $("btn-export-json").addEventListener("click", () => {
    const sid = $("sel-report-session").value;
    if (sid) window.open(`/api/sessions/${encodeURIComponent(sid)}/report/export?format=json`, "_blank");
  });

  $("btn-export-csv").addEventListener("click", () => {
    const sid = $("sel-report-session").value;
    if (sid) window.open(`/api/sessions/${encodeURIComponent(sid)}/report/export?format=csv`, "_blank");
  });

  async function loadReport(sid) {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/report`);
    if (!res.ok) return;
    const rep = await res.json();
    renderReport(rep);
  }

  function renderReport(rep) {
    const sum = rep.summary || {};
    const timing = rep.timing || {};
    const counts = rep.counts || {};
    const conf = rep.confidence || {};
    const suff = rep.sufficiency || {};
    const unc = rep.uncertainty || {};
    const life = rep.lifecycle || {};
    const absence = rep.absence || {};
    const agg = rep.detection_intervals || {};

    $("rep-total-s").textContent = `${fmtNum(sum.total_monitored_s, 1)} s`;
    $("rep-lifecycle").textContent = `final: ${life.final_state || "active"} · start=${life.has_session_start} end=${life.has_session_end}`;
    $("rep-presence").textContent = fmtPct(sum.presence_ratio);
    $("rep-presence-s").textContent = `${fmtNum(timing.face_present_s, 1)} s face present`;
    $("rep-cam-avail").textContent = fmtPct(sum.camera_availability_ratio);
    $("rep-cam-outage").textContent = `outage: ${fmtNum(timing.camera_outage_s, 1)} s`;
    $("rep-det-cov").textContent = fmtPct(sum.detection_coverage_ratio);
    $("rep-eff-mon").textContent = `effective: ${fmtPct(sum.effective_monitoring_ratio)}`;

    // Sufficiency
    const suffBadge = $("rep-suff-badge");
    suffBadge.textContent = suff.is_sufficient ? "SUFFICIENT" : "INSUFFICIENT";
    suffBadge.className = `pill-state ${suff.is_sufficient ? "ok" : "warn"}`;
    const reasons = suff.reasons || [];
    $("rep-suff-body").innerHTML = reasons.length
      ? `<div>${reasons.map((r) => `<span class="reason-chip">${escapeHtml(r)}</span>`).join("")}</div>` +
        Object.entries(suff.details || {})
          .map(([k, v]) => `<div class="kv-row"><span>${escapeHtml(k)}</span><strong class="mono">${escapeHtml(v)}</strong></div>`)
          .join("")
      : `<div class="kv-row"><span>Status</span><strong class="mono">All sufficiency thresholds met</strong></div>`;

    // Uncertainty
    const uncLevel = unc.uncertainty_level || "low";
    const uncBadge = $("rep-unc-badge");
    uncBadge.textContent = uncLevel.toUpperCase();
    uncBadge.className = `pill-state ${uncLevel === "low" ? "ok" : uncLevel === "medium" ? "warn" : "bad"}`;
    const me = unc.misconduct_evaluation || {};
    $("rep-unc-body").innerHTML = `
      <div class="kv-row"><span>Uncertainty Ratio</span><strong class="mono">${fmtPct(unc.uncertainty_ratio)}</strong></div>
      <div class="kv-row"><span>Reliable for Misconduct Decision</span><strong class="mono">${me.reliable_for_misconduct_decision ? "YES" : "NO"}</strong></div>
      <div class="kv-row"><span>Missing Webcam = Misconduct?</span><strong class="mono">${me.missing_webcam_treated_as_misconduct ? "YES" : "NO (Guarded)"}</strong></div>
      ${(unc.indicators || []).map((ind) => `<span class="reason-chip">${escapeHtml(ind)}</span>`).join("")}
    `;

    // Confidence
    $("rep-conf-count").textContent = `${conf.samples_count || 0} samples`;
    $("rep-conf-avg").textContent = fmtNum(conf.avg, 3);
    $("rep-conf-p50").textContent = fmtNum(conf.p50, 3);
    $("rep-conf-p95").textContent = fmtNum(conf.p95, 3);
    $("rep-conf-max").textContent = fmtNum(conf.max, 3);

    // Timing
    $("rep-timing-list").innerHTML = [
      ["Face Present", `${fmtNum(timing.face_present_s, 2)} s`],
      ["Face Absent", `${fmtNum(timing.face_absent_s, 2)} s`],
      ["Multiple Faces", `${fmtNum(timing.multiple_faces_s, 2)} s`],
      ["Detection Unavailable", `${fmtNum(timing.detection_unavailable_s, 2)} s`],
      ["Camera Unavailable", `${fmtNum(timing.camera_unavailable_s, 2)} s`],
      ["Camera Permission Denied", `${fmtNum(timing.camera_permission_denied_s, 2)} s`],
      ["Longest Absence", `${fmtNum(absence.longest_s, 2)} s`],
      ["Avg Absence", `${fmtNum(absence.avg_s, 2)} s`],
    ].map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong class="mono">${v}</strong></div>`).join("");

    // Counts
    $("rep-counts-list").innerHTML = [
      ["Total Events", counts.n_events],
      ["Face Present Events", counts.n_face_present_events],
      ["Face Absent Events", counts.n_face_absent_events],
      ["Multiple Faces Events", counts.n_multiple_faces_events],
      ["Prolonged Absences", counts.n_prolonged_absences],
      ["Detection Failures", counts.n_detection_failure],
      ["Camera Unavailable", counts.n_camera_unavailable],
      ["Interruptions", counts.n_interruptions],
    ].map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong class="mono">${v ?? 0}</strong></div>`).join("");

    // Detection Intervals
    const intervals = agg.intervals || [];
    $("rep-intervals-count").textContent = `${intervals.length} intervals (${agg.merged_interval_count || 0} merged)`;
    const itbody = $("rep-intervals-tbody");
    if (!intervals.length) {
      itbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No intervals recorded yet.</td></tr>`;
    } else {
      itbody.innerHTML = intervals
        .map((iv) => {
          const flags = [
            iv.is_uncertain ? "UNCERTAIN" : null,
            iv.is_misconduct_signal ? "MISCONDUCT_SIGNAL" : null,
          ].filter(Boolean).join(", ") || "NORMAL";
          const det = iv.details && Object.keys(iv.details).length ? JSON.stringify(iv.details) : "—";
          return `
            <tr>
              <td><span class="pill-state ${stateTone(iv.state)}">${escapeHtml(iv.state)}</span></td>
              <td class="mono">${escapeHtml(iv.start_utc ? formatTimestamp(iv.start_utc) : "—")}</td>
              <td class="mono">${fmtNum(iv.duration_s, 2)} s</td>
              <td class="mono">${escapeHtml(flags)}</td>
              <td class="mono">${escapeHtml(det)}</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  // ---------------------------------------------------------------------------
  // Sample Image Detector Benchmark
  // ---------------------------------------------------------------------------
  $("btn-run-sample-eval").addEventListener("click", async () => {
    const btn = $("btn-run-sample-eval");
    btn.disabled = true;
    btn.textContent = "Running...";
    try {
      const res = await fetch("/api/evaluate/sample-images", { method: "POST" });
      const data = await res.json();
      const tbody = $("sample-eval-tbody");
      tbody.innerHTML = (data.results || [])
        .map((row) => {
          const detHtml = Object.entries(row.detectors || {})
            .map(([name, info]) => {
              const boxes = (info.detections || [])
                .map((d) => `[${d.box.join(",")}] (conf=${d.confidence})`)
                .join(", ") || "none";
              return `<div><strong>${escapeHtml(name)}</strong>: ${info.faces_detected} face(s), ${info.latency_ms} ms — <span class="mono">${escapeHtml(boxes)}</span></div>`;
            })
            .join("");
          return `
            <tr>
              <td class="mono">${escapeHtml(row.image)}</td>
              <td class="mono">${escapeHtml(row.resolution)}</td>
              <td>${detHtml}</td>
            </tr>
          `;
        })
        .join("");
      $("sample-eval-card").classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Detector Benchmark";
    }
  });

  $("btn-close-sample-eval").addEventListener("click", () => {
    $("sample-eval-card").classList.add("hidden");
  });

  // ---------------------------------------------------------------------------
  // Team 1 Backend Integration
  // ---------------------------------------------------------------------------
  async function refreshBackendStatus() {
    try {
      const res = await fetch("/api/backend/status");
      const d = await res.json();
      const badge = $("be-conn-badge");
      const navBadge = $("nav-backend-badge");
      if (d.configured && !d.error) {
        badge.textContent = "CONNECTED";
        badge.className = "pill-state ok";
        navBadge.textContent = "On";
      } else {
        badge.textContent = d.error ? "ERROR" : "DISCONNECTED";
        badge.className = `pill-state ${d.error ? "bad" : "neutral"}`;
        navBadge.textContent = "Off";
      }
      if (d.base_url) $("inp-be-url").value = d.base_url;
      $("be-health").textContent = d.health ? JSON.stringify(d.health) : (d.error || "Unreachable");
      $("be-user").textContent = d.user
        ? `${d.user.email} (${(d.user.roles || []).join(", ")})`
        : (d.has_service_key ? "Service Key Active" : "Not authenticated");
      if (d.configured && d.has_token && !d.error) {
        loadBackendSessions();
      } else if (d.configured && d.has_service_key && !d.has_token) {
        $("be-sessions-tbody").innerHTML =
          `<tr><td colspan="4" class="empty-cell">Service key active (event/analytics sync only). Login or paste a user JWT (admin/reviewer/candidate) to list sessions.</td></tr>`;
      }
    } catch (err) {
      $("be-health").textContent = String(err);
    }
  }

  async function loadBackendSessions() {
    const tbody = $("be-sessions-tbody");
    try {
      const res = await fetch("/api/backend/sessions");
      const d = await res.json();
      if (!res.ok) {
        tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">${escapeHtml(d.detail || "Failed to load")}</td></tr>`;
        return;
      }
      const list = d.sessions || [];
      if (!list.length) {
        tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">No sessions in Team 1 backend.</td></tr>`;
        return;
      }
      tbody.innerHTML = list.map((s) => `
        <tr>
          <td class="mono">${escapeHtml(s.id)}</td>
          <td class="mono">${escapeHtml(s.exam_id)}</td>
          <td><span class="pill-state ${s.status === "IN_PROGRESS" ? "ok" : "neutral"}">${escapeHtml(s.status)}</span></td>
          <td>
            <button class="btn btn-secondary btn-sm" onclick="window.__useBackendSession('${escapeHtml(s.id)}')">Use in Monitor</button>
          </td>
        </tr>
      `).join("");
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">${escapeHtml(String(err))}</td></tr>`;
    }
  }

  window.__useBackendSession = (sid) => {
    $("inp-session-id").value = sid;
    $("chk-backend-sync").checked = true;
    switchView("live");
    showAlert("Team 1 Session Selected", `Session ${sid} bound with Team 1 backend sync enabled.`, "success");
  };

  $("btn-be-login").addEventListener("click", async () => {
    const base_url = $("inp-be-url").value.trim();
    const email = $("inp-be-email").value.trim();
    const password = $("inp-be-password").value;
    const res = await fetch("/api/backend/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ base_url, email, password }),
    });
    const d = await res.json();
    if (!res.ok) {
      showAlert("Team 1 Login Failed", d.detail || "Invalid credentials", "error");
    } else {
      $("inp-be-password").value = "";
      const u = d.user || {};
      showAlert(
        "Team 1 Connected",
        u.email ? `Logged in as ${u.email} (${(u.roles || []).join(", ")})` : "Logged in to Team 1 backend.",
        "success"
      );
    }
    refreshBackendStatus();
  });

  async function configureBackendAuth(payload) {
    const res = await fetch("/api/backend/configure", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (!res.ok) {
      showAlert("Team 1 Config Failed", d.detail || "Invalid config", "error");
    } else if (d.error) {
      showAlert("Team 1 Auth Failed", d.error, "error");
    } else if (d.user) {
      showAlert(
        "Team 1 Connected",
        `Authenticated as ${d.user.email} (${(d.user.roles || []).join(", ")})`,
        "success"
      );
    } else if (d.has_service_key) {
      showAlert("Service Key Saved", "X-Service-Key configured for event/analytics sync.", "success");
    }
    refreshBackendStatus();
  }

  $("btn-be-save-token").addEventListener("click", async () => {
    const base_url = $("inp-be-url").value.trim();
    const access_token = $("inp-be-access-token").value.trim();
    await configureBackendAuth({ base_url, access_token });
  });

  $("btn-be-save-key").addEventListener("click", async () => {
    const base_url = $("inp-be-url").value.trim();
    const service_key = $("inp-be-service-key").value.trim();
    await configureBackendAuth({ base_url, service_key });
  });

  $("btn-be-check").addEventListener("click", refreshBackendStatus);
  $("btn-be-refresh-sessions").addEventListener("click", loadBackendSessions);

  // Boot
  genSessionId();
  loadSources();
  refreshSessionSelectors();
  refreshBackendStatus();
})();
