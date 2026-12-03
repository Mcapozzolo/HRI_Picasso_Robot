"""Bildanalyse für HRI. Eine Vision-Instanz verarbeitet einen Kamerastream."""

from dataclasses import dataclass, replace
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

from .face_attributes import AttributeModels, Estimate, ExpressionModel, detect_smile, load_smile_detector
from .identity import IdentitySession, Player, link_bodies
from .gestures import GestureSignup, gesture_body_links, raised_arms
from .palms import Palm, PalmDetector, add_palm_evidence


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Box:
    """Pixel im Originalbild. x2 und y2 sind die exklusiven Ausschnittsgrenzen."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def overlap(self, other):
        width = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        intersection = width * height
        return intersection / (self.area + other.area - intersection)


@dataclass(frozen=True)
class PersonBox(Box):
    detection_score: float
    person_id: int | None = None


@dataclass(frozen=True)
class Face:
    box: Box
    detection_score: float
    smile_detected: bool | None
    age_group: Estimate | None
    gender_estimate: Estimate | None
    expression: Estimate | None = None
    age_score: float | None = None
    gender_score: float | None = None
    person_id: int | None = None
    signup_progress: float | None = None


@dataclass(frozen=True)
class Target:
    face_index: int
    dx: float
    dy: float
    person_id: int | None = None
    player_slot: int | None = None


@dataclass(frozen=True)
class Observation:
    timestamp: float
    width: int
    height: int
    people: tuple[PersonBox, ...]
    faces: tuple[Face, ...]
    target: Target | None
    players: tuple[Player, ...] = ()
    active_slot: int = 1
    gesture_signup: bool = False
    palms: tuple[Palm, ...] = ()

    @property
    def person_present(self) -> bool:
        return bool(self.people or self.faces)


class Vision:
    def __init__(self, *, attributes: bool = True, players_only: bool = True,
                 player_count: int = 2, gesture_signup: bool = True):
        model_dir = ROOT / "models"
        self.gestures = GestureSignup() if gesture_signup else None
        self.palm_detector = PalmDetector(model_dir) if gesture_signup else None
        if gesture_signup:
            self.people = YOLO(str(model_dir / "yolo26n-pose.pt"), task="pose")
        else:
            self.people = YOLO(str(ROOT / "yolo26n.pt"), task="detect")
        self.face_net = cv2.FaceDetectorYN.create(str(model_dir / "yunet.onnx"), "", (320, 320), 0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_dir / "sface-int8.onnx"), "")
        self.session = IdentitySession(player_count)
        self.players_only = players_only
        self.smile = load_smile_detector()
        self.expressions = ExpressionModel(model_dir)
        self.attributes = AttributeModels(model_dir) if attributes else None
        self.previous_box: Box | None = None

    def _faces(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(width, height))
        small = frame
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        self.face_net.setInputSize((sw, sh))
        _, detections = self.face_net.detect(small)
        if detections is None:
            return
        for row in detections:
            x, y, w, h = row[:4]
            x1, y1 = max(0, int(x * width / sw)), max(0, int(y * height / sh))
            x2 = min(width, int(np.ceil((x + w) * width / sw)))
            y2 = min(height, int(np.ceil((y + h) * height / sh)))
            if x2 <= x1 or y2 <= y1:
                continue
            box = Box(x1, y1, x2, y2)
            feature = None
            # alignCrop benötigt Box und alle fünf Landmarken im Originalbild.
            original = row.copy()
            original[:14:2] *= width / sw
            original[1:14:2] *= height / sh
            points = original[4:14].reshape(5, 2)
            if min(x2 - x1, y2 - y1) >= 40 and np.linalg.norm(points[0] - points[1]) >= 12:
                chip = self.recognizer.alignCrop(frame, original)
                descriptor = self.recognizer.feature(chip).flatten()
                norm = np.linalg.norm(descriptor)
                if norm > 0 and np.isfinite(norm):
                    feature = descriptor / norm
            age = gender = smile = expression = None
            if min(x2 - x1, y2 - y1) >= 64:
                expression = self.expressions.estimate(frame, points)
                smile = detect_smile(self.smile, frame[y1:y2, x1:x2])
                if self.attributes is not None:
                    pad = round(0.15 * max(x2 - x1, y2 - y1))
                    crop = frame[
                        max(0, y1 - pad):min(height, y2 + pad),
                        max(0, x1 - pad):min(width, x2 + pad),
                    ]
                    age = self.attributes.estimate_age(frame, points)
                    gender = self.attributes.estimate_gender(crop)
            face = Face(
                box=box, detection_score=float(row[-1]), smile_detected=smile,
                age_group=age if age and age.score >= 0.5 else None,
                gender_estimate=gender if gender and gender.score >= 0.8 else None,
                expression=expression,
                age_score=age.score if age else None,
                gender_score=gender.score if gender else None,
            )
            yield face, feature

    def _free_index(self, faces):
        if not faces:
            self.previous_box = None
            return None
        if self.previous_box is None:
            index = max(range(len(faces)), key=lambda i: faces[i].box.area)
        else:
            overlaps = [self.previous_box.overlap(face.box) for face in faces]
            index = int(np.argmax(overlaps))
            if overlaps[index] < 0.15:
                self.previous_box = None
                return None
        self.previous_box = faces[index].box
        return index

    def apply_players(self, observation: Observation) -> Observation:
        """Aktualisiert die Spielerwahl auf dem zuletzt analysierten Bild."""
        players = self.session.players(observation.faces)
        slot = self.session.active_slot
        index = next(p.face_index for p in players if p.slot == slot)
        target_slot = slot
        if not self.players_only and all(p.person_id is None for p in players):
            index = self._free_index(observation.faces)
            target_slot = None
        target = None
        if index is not None:
            face = observation.faces[index]
            box = face.box
            target = Target(index, (box.x1 + box.x2) / observation.width - 1,
                            (box.y1 + box.y2) / observation.height - 1, face.person_id, target_slot)
        return replace(observation, target=target, players=players, active_slot=slot)

    def analyze(self, frame: np.ndarray) -> Observation:
        """Akzeptiert ein ungespiegeltes uint8-BGR-Bild und liefert dessen Beobachtung."""
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or frame.dtype != np.uint8 or not frame.size):
            raise ValueError("Erwartet wird ein nicht leeres BGR-Bild mit drei uint8-Kanälen.")
        timestamp = time.monotonic()
        height, width = frame.shape[:2]
        prediction = self.people.track(frame, classes=[0], imgsz=416, conf=0.4, verbose=False,
                                       persist=True, tracker="botsort.yaml")[0]
        boxes = prediction.boxes
        coordinates = boxes.xyxy.round().int().cpu().tolist()
        people = tuple(PersonBox(*coords, score) for coords, score in zip(coordinates, boxes.conf.cpu().tolist()))
        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(people)
        detections = list(self._faces(frame))
        faces = [face for face, _ in detections]
        features = [feature for _, feature in detections]
        poses = prediction.keypoints.data.cpu().numpy() if prediction.keypoints is not None else None
        links, possible_heads = link_bodies(faces, people, poses)
        face_ids, body_ids = self.session.update(features, track_ids, links, possible_heads, timestamp)
        progress = {}
        palms = ()
        if self.gestures is not None:
            states = {}
            arm_links = gesture_body_links(faces, people, poses, links)
            if poses is not None:
                for i, j in arm_links.items():
                    pid = face_ids[i]
                    if pid is not None:
                        for side, up in raised_arms(poses[j], faces[i].box):
                            states[pid, side] = up
            palms = add_palm_evidence(self.palm_detector.detect(frame), faces, face_ids,
                                      poses, arm_links, people, states)
            progress = self.gestures.update(self.session, states, timestamp)
        faces = tuple(replace(face, person_id=pid, signup_progress=progress.get(pid))
                      for face, pid in zip(faces, face_ids))
        people = tuple(replace(body, person_id=pid) for body, pid in zip(people, body_ids))
        return self.apply_players(Observation(timestamp, width, height, people, faces, None,
                                              gesture_signup=self.gestures is not None, palms=palms))
