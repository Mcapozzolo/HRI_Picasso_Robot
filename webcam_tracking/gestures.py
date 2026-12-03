"""Anmeldung durch einen sichtbar gehobenen linken oder rechten Arm."""

from dataclasses import dataclass


HOLD_SECONDS = 1.2
MIN_KEYPOINT_SCORE = 0.55


def gesture_body_links(faces, bodies, poses, links):
    """In Gruppen muss ein sichtbarer Kopfpunkt den Arm mit dem Gesicht verbinden."""
    if len(faces) <= 1 and len(bodies) <= 1:
        return links
    if poses is None:
        return {}
    confirmed = {}
    for i, j in links.items():
        box = faces[i].box
        # Nase und beide Augen der Körperpose sollten im erkannten Gesicht liegen.
        if any(score >= 0.45 and box.x1 <= x < box.x2 and box.y1 <= y < box.y2
               for x, y, score in poses[j, :3]):
            confirmed[i] = j
    return confirmed


def raised_arms(pose, face_box):
    """Ein sicheres Handgelenk plus Schulter oder Ellbogen genügen als Armbeleg."""
    height = face_box.y2 - face_box.y1
    width = face_box.x2 - face_box.x1
    nx = (face_box.x1 + face_box.x2) / 2
    for side, indices in (("links", [5, 7, 9]), ("rechts", [6, 8, 10])):
        shoulder, elbow, wrist = pose[indices]
        shoulder_known = shoulder[2] >= 0.45
        elbow_known = elbow[2] >= 0.45
        if wrist[2] < MIN_KEYPOINT_SCORE or not (shoulder_known or elbow_known):
            yield side, None
            continue
        high = wrist[1] <= face_box.y2 - 0.10 * height
        outside_face = abs(wrist[0] - nx) >= 0.45 * width or wrist[1] < face_box.y1
        above_shoulder = not shoulder_known or wrist[1] <= shoulder[1] - 0.20 * height
        above_elbow = not elbow_known or wrist[1] <= elbow[1] - 0.10 * height
        yield side, bool(high and outside_face and above_shoulder and above_elbow)


@dataclass
class Hold:
    start: float
    last: float
    frames: int = 0


class GestureSignup:
    def __init__(self):
        self.holds = {}
        self.consumed = set()

    def update(self, session, states, now):
        """Zeit pro Personen-ID und Arm messen. Jede gehaltene Geste gilt einmal."""
        raised = {key for key, up in states.items() if up is True}
        self.consumed = {key for key in self.consumed
                         if key[0] in session.profiles and states.get(key) is not False}
        self.holds = {key: hold for key, hold in self.holds.items()
                      if key in raised and now - hold.last <= 1.25}
        free_slots = [slot for slot, pid in session.slots.items() if pid is None]
        progress = {}
        ready = []
        for key in raised:
            pid, _ = key
            if key in self.consumed or pid in session.slots.values() or not free_slots:
                continue
            hold = self.holds.setdefault(key, Hold(now, now))
            hold.last = now
            hold.frames += 1
            fraction = min((now - hold.start) / HOLD_SECONDS, hold.frames / 3, 1.0)
            progress[pid] = max(progress.get(pid, 0.0), fraction)
            if fraction >= 1:
                ready.append((hold.start, key))
        for _, key in sorted(ready):
            pid, _ = key
            if free_slots and pid not in session.slots.values():
                session.assign_player(free_slots.pop(0), pid)
        # Ein weiter erhobener Arm darf nach manueller Platzfreigabe nicht
        # sofort erneut anmelden, auch wenn zuvor beide Hände oben waren.
        for key in raised:
            pid, _ = key
            if not free_slots or pid in session.slots.values():
                self.consumed.add(key)
                self.holds.pop(key, None)
                progress.pop(pid, None)
        return progress
