from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # --- Acquisition ---
    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30

    # --- Real-time processing ---
    process_width: int = 320      # detector input width; boxes are mapped back to full res
    process_every_n: int = 2      # frame sampling mode A: analyse 1 of every N frames
    sample_target_fps: float = 0.0   # mode B: analyse at most this many frames/second of wall time (0 = use process_every_n)

    # --- Haar cascade ---
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_face_frac: float = 0.07   # min face width as a fraction of process_width (~22 px at 320)
    haar_min_weight: float = 2.0       # cascade level weight; NOT a probability, calibrate per camera

    # --- DNN (YuNet) ---
    dnn_score_threshold: float = 0.7   # 0..1, closer to a real confidence
    dnn_model_path: str = "models/face_detection_yunet_2023mar.onnx"

    # --- Frame usability (detection-failure guard) ---
    dark_mean_luma: float = 20.0       # mean grey level below this = covered lens / no light
    bright_mean_luma: float = 240.0    # above this = blown out

    # --- Event debounce: a condition must persist this long before an event fires ---
    hold_face_present_s: float = 0.5
    hold_face_absent_s: float = 3.0
    hold_multiple_faces_s: float = 1.5
    hold_detection_failure_s: float = 1.0
    hold_camera_unavailable_s: float = 2.0
    hold_camera_permission_denied_s: float = 0.5   # an OS-level block is not flaky, so confirm quickly
    stall_s: float = 2.0               # gap between observations that counts as an interruption

    # --- Prolonged absence (absence.py) ---
    prolonged_absence_s: float = 10.0      # an absence is RECORDED only if it lasts at least this long

    # --- Identity verification & Face recognition ---
    enable_identity_verification: bool = False
    identity_backend: str = "auto"         # auto | sface | spatial_hist | lbph
    identity_threshold: float = 0.60
    reference_image_path: str = ""
    hold_identity_mismatch_s: float = 2.0

    # --- Frame & Evidence Storage ---
    frame_storage_policy: str = "never"    # never | on_incident | periodic | reference_only | all
    frame_storage_dir: str = "evidence"
    frame_periodic_interval_s: float = 60.0
    frame_save_crops: bool = True
    frame_jpeg_quality: int = 85

    # --- Camera diagnosis ---
    black_frame_luma: float = 3.0          # preflight: all frames below this mean grey level = black feed
    camera_diag_interval_s: float = 2.0    # how often the worker re-reads OS permission state while the camera is down

    # --- Camera recovery ---
    reopen_after_failures: int = 5
    reopen_interval_s: float = 1.0
