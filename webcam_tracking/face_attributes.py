"""Lokale Schätzungen für einen bereits erkannten Gesichtsausschnitt."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Estimate:
    label: str
    score: float


def aligned_crop(frame, points, template, size):
    """Drehung, Maßstab und Position anhand der YuNet-Gesichtspunkte korrigieren."""
    transform, _ = cv2.estimateAffinePartial2D(points, template, method=cv2.LMEDS)
    if transform is None or not np.isfinite(transform).all():
        return None
    return cv2.warpAffine(frame, transform, (size, size))


class ExpressionModel:
    LABELS = ("Wut", "Ekel", "Angst", "Freude", "Neutral", "Trauer", "Staunen")
    TEMPLATE = np.float32([
        [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041],
    ])

    def __init__(self, model_dir: Path):
        self.net = cv2.dnn.readNetFromONNX(str(model_dir / "expression.onnx"))

    def estimate(self, frame, points) -> Estimate | None:
        face = aligned_crop(frame, points, self.TEMPLATE, 112)
        if face is None:
            return None
        blob = cv2.dnn.blobFromImage(face, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        self.net.setInput(blob)
        logits = self.net.forward().ravel()
        weights = np.exp(logits - logits.max())
        index = int(weights.argmax())
        return Estimate(self.LABELS[index], float(weights[index] / weights.sum()))


class AttributeModels:
    # Augenmittelpunkte und Nase auf dem 64-Pixel-dlib-Ausschnitt mit 20 % Rand.
    AGE_TEMPLATE = np.float32([[19.54, 19.26], [43.56, 19.26], [31.55, 37.84]])
    AGE_YEARS = np.arange(81, dtype=np.float32)
    AGE_YEARS[0] = 0.25
    GENDER_LABELS = ("maennlich", "weiblich")
    MEAN_BGR = (78.4263, 87.7689, 114.8958)

    def __init__(self, model_dir: Path):
        self.age = cv2.dnn.readNetFromONNX(str(model_dir / "age-v1.onnx"))
        self.gender = cv2.dnn.readNetFromCaffe(
            str(model_dir / "gender.prototxt"), str(model_dir / "gender.caffemodel")
        )

    def estimate_age(self, frame, points) -> Estimate | None:
        face = aligned_crop(frame, points[:3], self.AGE_TEMPLATE, 64)
        if face is None:
            return None
        blob = cv2.dnn.blobFromImage(face, 1 / 256, (64, 64), (122.782, 117.001, 104.298), swapRB=True)
        self.age.setInput(blob)
        probabilities = self.age.forward().ravel()
        years = round(float(probabilities @ self.AGE_YEARS))
        low, high = max(0, years - 5), min(80, years + 5)
        score = float(np.clip(probabilities[low:high + 1].sum(), 0, 1))
        return Estimate(f"{low}-{high}", score)

    def estimate_gender(self, crop: np.ndarray) -> Estimate:
        blob = cv2.dnn.blobFromImage(crop, 1.0, (227, 227), self.MEAN_BGR, swapRB=False)
        self.gender.setInput(blob)
        scores = self.gender.forward().ravel()
        index = int(scores.argmax())
        return Estimate(self.GENDER_LABELS[index], float(scores[index]))


def load_smile_detector():
    # Das opencv-python-Paket liefert die Kaskaden unter cv2.data mit.
    directory = Path(cv2.data.haarcascades) if hasattr(cv2, "data") else Path("/usr/share/opencv4/haarcascades")
    detector = cv2.CascadeClassifier(str(directory / "haarcascade_smile.xml"))
    if detector.empty():
        raise RuntimeError("OpenCV-Lächelmodell fehlt. Bitte opencv-python oder opencv-data installieren.")
    return detector


def detect_smile(detector, face: np.ndarray) -> bool:
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    mouth = gray[gray.shape[0] // 2:, :]
    matches = detector.detectMultiScale(mouth, scaleFactor=1.1, minNeighbors=18, minSize=(25, 12))
    return len(matches) > 0
