"""Face recognition and identity verification for exam monitoring.

Provides face feature extraction, reference enrollment, and identity verification
to verify that the candidate sitting in front of the camera matches the registered
student identity, preventing proxy test-taking and impersonation.

Backends:
  * ``sface``: Deep learning face recognition via OpenCV FaceRecognizerSF (SFace ONNX).
  * ``lbph``: Local Binary Pattern Histograms via cv2.face.LBPHFaceRecognizer.
  * ``spatial_hist``: Lightweight multi-region spatial texture/color histogram embedding
    (zero model download required, deterministic, pure OpenCV/NumPy).
  * ``auto``: Tries SFace first if the ONNX model exists; falls back to spatial_hist.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Protocol, Sequence, Tuple, Union

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IdentityMatchResult:
    """Result of an identity verification comparison."""
    verified: bool
    similarity: float
    threshold: float
    backend: str
    details: dict[str, Any] = field(default_factory=dict)


class FaceRecognizer(Protocol):
    """Protocol for extracting face feature embeddings and comparing them."""
    name: str

    def extract_feature(self, face_bgr: np.ndarray) -> np.ndarray:
        """Extract a 1D feature vector from an aligned or cropped face BGR image."""
        ...

    def match(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Compute similarity score between two feature vectors in [0.0, 1.0]."""
        ...


class SpatialHistogramRecognizer:
    """Lightweight multi-scale spatial histogram embedding.

    Zero external models or weights required. Divides a normalized face into a spatial
    grid and computes normalized grayscale intensity, gradient orientation (Sobel),
    and local contrast histograms. Fast, deterministic, and highly portable.
    """
    name = "spatial_hist"

    def __init__(self, target_size: Tuple[int, int] = (96, 96), grid: Tuple[int, int] = (4, 4)):
        self.target_size = target_size
        self.grid = grid

    def extract_feature(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr is None or face_bgr.size == 0:
            return np.zeros((1,), dtype=np.float32)

        # Standardize size & color
        resized = cv2.resize(face_bgr, self.target_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        norm_gray = clahe.apply(gray)

        # Gradient orientation
        gx = cv2.Sobel(norm_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

        h, w = norm_gray.shape
        gh, gw = self.grid
        step_y, step_x = h // gh, w // gw

        histograms: list[np.ndarray] = []
        for r in range(gh):
            for c in range(gw):
                y0, y1 = r * step_y, (r + 1) * step_y
                x0, x1 = c * step_x, (c + 1) * step_x

                cell_gray = norm_gray[y0:y1, x0:x1]
                cell_ang = angle[y0:y1, x0:x1]
                cell_mag = mag[y0:y1, x0:x1]

                # Intensity histogram (16 bins)
                h_int, _ = np.histogram(cell_gray, bins=16, range=(0, 256), density=True)

                # Gradient angle histogram weighted by magnitude (8 bins)
                h_grad, _ = np.histogram(cell_ang, bins=8, range=(0, 360), weights=cell_mag, density=True)
                if np.isnan(h_grad).any() or np.sum(cell_mag) == 0:
                    h_grad = np.zeros(8, dtype=np.float32)

                histograms.append(h_int.astype(np.float32))
                histograms.append(h_grad.astype(np.float32))

        feature = np.concatenate(histograms)
        norm = np.linalg.norm(feature)
        if norm > 1e-6:
            feature /= norm
        return feature

    def match(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        if feat1 is None or feat2 is None or feat1.shape != feat2.shape or len(feat1) <= 1:
            return 0.0
        # Cosine similarity
        denom = (np.linalg.norm(feat1) * np.linalg.norm(feat2))
        if denom < 1e-6:
            return 0.0
        dot = float(np.dot(feat1, feat2) / denom)
        # Rescale [-1, 1] to [0, 1]
        return float(max(0.0, min(1.0, (dot + 1.0) / 2.0)))


class SFaceRecognizer:
    """DNN face recognition using OpenCV's FaceRecognizerSF (SFace model)."""
    name = "sface"

    def __init__(self, model_path: Union[str, Path] = "models/face_recognition_sface_2021dec.onnx"):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"SFace model file not found: {self.model_path}. "
                "Download it with python download_model.py --recognition"
            )
        self._recognizer = cv2.FaceRecognizerSF.create(str(self.model_path), "")

    def extract_feature(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr is None or face_bgr.size == 0:
            return np.zeros((1,), dtype=np.float32)

        # SFace expects an aligned 112x112 input
        aligned = cv2.resize(face_bgr, (112, 112), interpolation=cv2.INTER_AREA)
        feat = self._recognizer.feature(aligned)
        return feat.flatten().astype(np.float32)

    def match(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        if feat1 is None or feat2 is None or len(feat1) <= 1 or len(feat2) <= 1:
            return 0.0
        f1 = feat1.reshape(1, -1)
        f2 = feat2.reshape(1, -1)
        cosine_score = float(self._recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))
        # Cosine score from FaceRecognizerSF is roughly between 0.0 and 1.0
        return max(0.0, min(1.0, cosine_score))


class LBPHFaceRecognizerWrapper:
    """Wrapper around cv2.face.LBPHFaceRecognizer for template matching."""
    name = "lbph"

    def __init__(self, radius: int = 1, neighbors: int = 8, grid_x: int = 8, grid_y: int = 8):
        if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
            raise RuntimeError("cv2.face.LBPHFaceRecognizer is not available in this OpenCV build.")
        self.radius = radius
        self.neighbors = neighbors
        self.grid_x = grid_x
        self.grid_y = grid_y
        self._model = cv2.face.LBPHFaceRecognizer_create(radius, neighbors, grid_x, grid_y)
        self._trained = False

    def train_reference(self, face_crops: Sequence[np.ndarray]) -> None:
        valid_crops: list[np.ndarray] = []
        for c in face_crops:
            if c is not None and c.size > 0:
                gray = cv2.cvtColor(cv2.resize(c, (100, 100)), cv2.COLOR_BGR2GRAY)
                valid_crops.append(gray)
        if not valid_crops:
            raise ValueError("No valid face crops provided to train LBPH recognizer.")
        labels = np.zeros(len(valid_crops), dtype=np.int32)
        self._model.train(valid_crops, labels)
        self._trained = True

    def extract_feature(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr is None or face_bgr.size == 0:
            return np.zeros((1,), dtype=np.float32)
        gray = cv2.cvtColor(cv2.resize(face_bgr, (100, 100)), cv2.COLOR_BGR2GRAY)
        return gray.flatten().astype(np.float32)

    def match(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        if feat1 is None or feat2 is None or feat1.shape != feat2.shape or len(feat1) <= 1:
            return 0.0
        # Normalized correlation on raw pixel representation
        norm1 = np.linalg.norm(feat1)
        norm2 = np.linalg.norm(feat2)
        if norm1 < 1e-6 or norm2 < 1e-6:
            return 0.0
        dot = float(np.dot(feat1, feat2) / (norm1 * norm2))
        return max(0.0, min(1.0, (dot + 1.0) / 2.0))

    def predict_distance(self, face_bgr: np.ndarray) -> Tuple[int, float]:
        if not self._trained:
            return -1, float("inf")
        gray = cv2.cvtColor(cv2.resize(face_bgr, (100, 100)), cv2.COLOR_BGR2GRAY)
        label, confidence = self._model.predict(gray)
        return label, float(confidence)


def build_face_recognizer(
    backend: str = "auto",
    sface_model_path: Union[str, Path] = "models/face_recognition_sface_2021dec.onnx",
) -> FaceRecognizer:
    """Build a FaceRecognizer instance according to backend specification."""
    b = backend.lower().strip()
    if b == "auto":
        model_p = Path(sface_model_path)
        if model_p.is_file():
            try:
                return SFaceRecognizer(model_p)
            except Exception as exc:
                log.warning("Could not initialize SFace (%s); falling back to spatial_hist.", exc)
        return SpatialHistogramRecognizer()
    elif b in ("sface", "yunet_sface", "dnn"):
        return SFaceRecognizer(sface_model_path)
    elif b == "spatial_hist":
        return SpatialHistogramRecognizer()
    elif b == "lbph":
        return LBPHFaceRecognizerWrapper()
    else:
        raise ValueError(f"Unknown face recognition backend: '{backend}'. Choose from 'auto', 'sface', 'spatial_hist', 'lbph'.")


class IdentityVerifier:
    """Candidate identity verifier for exam monitoring sessions.

    Maintains one or more enrolled reference embeddings for the registered candidate
    and verifies subsequent observed face detections against them.
    """

    def __init__(
        self,
        recognizer: Optional[FaceRecognizer] = None,
        default_threshold: float = 0.60,
    ):
        self.recognizer = recognizer or build_face_recognizer("auto")
        self.default_threshold = default_threshold
        self._reference_features: list[np.ndarray] = []
        self._reference_images: list[np.ndarray] = []

    @property
    def is_enrolled(self) -> bool:
        """True if at least one reference identity has been enrolled."""
        return len(self._reference_features) > 0

    @property
    def reference_count(self) -> int:
        return len(self._reference_features)

    def enroll_reference_image(
        self,
        image_or_path: Union[str, Path, np.ndarray],
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> bool:
        """Enroll a reference face photo of the student.

        Parameters
        ----------
        image_or_path:
            File path or BGR image array.
        crop_box:
            Optional (x, y, w, h) bounding box of the face. If None, uses the whole image.

        Returns
        -------
        bool: True if enrolled successfully.
        """
        if isinstance(image_or_path, (str, Path)):
            p = Path(image_or_path)
            if not p.is_file():
                raise FileNotFoundError(f"Reference image not found: {p}")
            img = cv2.imread(str(p))
            if img is None:
                raise ValueError(f"Could not decode image at {p}")
        elif isinstance(image_or_path, np.ndarray):
            img = image_or_path
        else:
            raise TypeError(f"Expected path or numpy array, got {type(image_or_path)}")

        if crop_box is not None:
            x, y, w, h = crop_box
            H, W = img.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            face_crop = img[y1:y2, x1:x2]
        else:
            face_crop = img

        if face_crop is None or face_crop.size == 0:
            return False

        feat = self.recognizer.extract_feature(face_crop)
        if feat is not None and len(feat) > 1:
            self._reference_features.append(feat)
            self._reference_images.append(face_crop.copy())
            if isinstance(self.recognizer, LBPHFaceRecognizerWrapper):
                self.recognizer.train_reference(self._reference_images)
            return True
        return False

    def verify_face_crop(
        self,
        face_crop: np.ndarray,
        threshold: Optional[float] = None,
    ) -> IdentityMatchResult:
        """Verify an observed face crop against all enrolled references."""
        th = threshold if threshold is not None else self.default_threshold
        if not self.is_enrolled:
            return IdentityMatchResult(
                verified=True,
                similarity=1.0,
                threshold=th,
                backend=self.recognizer.name,
                details={"note": "no_reference_enrolled_verification_skipped"},
            )

        if face_crop is None or face_crop.size == 0:
            return IdentityMatchResult(
                verified=False,
                similarity=0.0,
                threshold=th,
                backend=self.recognizer.name,
                details={"error": "empty_face_crop"},
            )

        feat = self.recognizer.extract_feature(face_crop)
        if feat is None or len(feat) <= 1:
            return IdentityMatchResult(
                verified=False,
                similarity=0.0,
                threshold=th,
                backend=self.recognizer.name,
                details={"error": "feature_extraction_failed"},
            )

        scores = [self.recognizer.match(feat, ref_feat) for ref_feat in self._reference_features]
        best_score = max(scores) if scores else 0.0
        verified = bool(best_score >= th)

        return IdentityMatchResult(
            verified=verified,
            similarity=round(best_score, 4),
            threshold=th,
            backend=self.recognizer.name,
            details={
                "n_references": len(self._reference_features),
                "all_scores": [round(s, 4) for s in scores],
            },
        )

    def verify_frame_detection(
        self,
        frame_bgr: np.ndarray,
        box: Tuple[int, int, int, int],
        threshold: Optional[float] = None,
    ) -> IdentityMatchResult:
        """Crop face bounding box from frame and verify against enrolled references."""
        if frame_bgr is None or frame_bgr.size == 0:
            return IdentityMatchResult(
                verified=False,
                similarity=0.0,
                threshold=threshold or self.default_threshold,
                backend=self.recognizer.name,
                details={"error": "empty_frame"},
            )
        x, y, w, h = box
        H, W = frame_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        crop = frame_bgr[y1:y2, x1:x2]
        return self.verify_face_crop(crop, threshold=threshold)
