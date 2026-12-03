"""Handflächen im Kamerabild erkennen und einer sichtbaren Gesicht-ID zuordnen."""

from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass(frozen=True)
class Palm:
    x: int  # Mittelpunkt der Handfläche in Originalpixeln
    y: int
    size: int
    wrist_x: int
    wrist_y: int
    detection_score: float
    person_id: int | None = None
    raised: bool = False


class PalmDetector:
    def __init__(self, model_dir):
        self.net = cv2.dnn.readNetFromONNX(str(model_dir / "palm.onnx"))
        # SSD-Gitter des 192x192-MediaPipe-Modells in Eingabepixeln.
        self.anchors = np.float32([
            ((x + 0.5) * 192 / cells, (y + 0.5) * 192 / cells)
            for cells, repeats in ((24, 2), (12, 6))
            for y in range(cells) for x in range(cells) for _ in range(repeats)
        ])

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = 192 / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (192 - w) // 2, (192 - h) // 2
        canvas = np.zeros((192, 192, 3), np.uint8)
        canvas[top:top + h, left:left + w] = cv2.resize(frame, (w, h))
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        self.net.setInput(rgb[None].astype(np.float32) / 255)
        offsets, logits = self.net.forward(("Identity", "Identity_1"))
        scores = 1 / (1 + np.exp(-np.clip(logits.ravel(), -80, 80)))
        keep = scores >= 0.65
        if not keep.any():
            return []
        delta = offsets[0, keep]
        origins = self.anchors[keep] - [left, top]
        centers = (delta[:, :2] + origins) / scale
        sizes = delta[:, 2:4] / scale
        wrists = (delta[:, 4:6] + origins) / scale
        boxes = np.column_stack((centers - sizes / 2, sizes))
        confidences = scores[keep]
        palms = []
        for i in cv2.dnn.NMSBoxes(boxes.tolist(), confidences.tolist(), 0.64, 0.3):
            cx, cy = centers[i]
            wx, wy = wrists[i]
            size = round(float(sizes[i].max()))
            palms.append(Palm(round(cx), round(cy), size, round(wx), round(wy), float(confidences[i])))
        return palms


def _owner(palm, faces, poses, links, bodies):
    """Auch Handgelenke von Zuschauern und Personen ohne Gesichts-ID konkurrieren."""
    candidates = []
    face_for_body = {body: face for face, body in links.items()}
    if poses is not None:
        for j, pose in enumerate(poses):
            for side, k in (("links", 9), ("rechts", 10)):
                wx, wy, score = pose[k]
                if score >= 0.30:
                    distance = np.hypot(palm.wrist_x - wx, palm.wrist_y - wy)
                    if distance <= 0.95 * palm.size:
                        candidates.append((distance, j, side))
    if candidates:
        candidates.sort()
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.30 * palm.size:
            return None
        _, j, side = candidates[0]
        if j in face_for_body:
            return face_for_body[j], side
        return None

    # Im Laptop-Ausschnitt können Hand und Gesicht sichtbar sein, der Arm aber
    # fehlen. Nur zuordnen, wenn die Hand im Bereich genau eines Gesichts liegt.
    nearby = []
    for i, face in enumerate(faces):
        box = face.box
        width, height = box.x2 - box.x1, box.y2 - box.y1
        dx = palm.x - (box.x1 + box.x2) / 2
        if (0.18 * width <= palm.size <= 1.5 * width and abs(dx) <= 2.4 * width
                and box.y1 - 2.4 * height <= palm.y <= box.y2 + 1.5 * height):
            nearby.append((i, "links" if dx >= 0 else "rechts"))
    if len(nearby) != 1:
        return None
    i, side = nearby[0]
    owner_body = links.get(i)
    for j, body in enumerate(bodies):
        if j == owner_body:
            continue
        w, h = body.x2 - body.x1, body.y2 - body.y1
        if (body.x1 - 0.35 * w <= palm.x <= body.x2 + 0.35 * w
                and body.y1 - 0.25 * h <= palm.y <= body.y2):
            return None
    wrist = 9 if side == "links" else 10
    if poses is not None and owner_body is not None and poses[owner_body, wrist, 2] >= 0.55:
        return None  # Das sichtbare Handgelenk liegt nachweislich woanders.
    return i, side


def add_palm_evidence(palms, faces, face_ids, poses, links, bodies, states):
    result = []
    for palm in palms:
        owner = _owner(palm, faces, poses, links, bodies)
        if owner is not None:
            i, side = owner
            pid = face_ids[i]
            if pid is not None:
                box = faces[i].box
                outside = palm.y < box.y1 or not box.x1 <= palm.x <= box.x2
                upright = palm.wrist_y > palm.y + 0.08 * palm.size
                raised = outside and palm.y <= box.y2 and (upright or palm.y < box.y1)
                raised = raised or states.get((pid, side)) is True
                palm = replace(palm, person_id=pid, raised=raised)
                if raised:
                    states[pid, side] = True
                elif palm.y > box.y2 and states.get((pid, side)) is not True:
                    states[pid, side] = False
        result.append(palm)
    return tuple(result)
