"""Personen und Spielerplätze während einer Kamerasitzung zuordnen."""

from dataclasses import dataclass

import numpy as np


def clear_matches(scores, minimum, margin):
    """Nur eindeutige, wechselseitig beste Paare zulassen."""
    matches = {}
    if not scores.size:
        return matches
    for i, row in enumerate(scores):
        j = int(row.argmax())
        best = row[j]
        if best < minimum or scores[:, j].argmax() != i:
            continue
        if len(row) > 1 and best - np.partition(row, -2)[-2] < margin:
            continue
        column = scores[:, j]
        if len(column) > 1 and best - np.partition(column, -2)[-2] < margin:
            continue
        matches[i] = j
    return matches


def link_bodies(faces, bodies, poses=None):
    """Gesichter mit plausibler Kopfposition einer Körperbox zuordnen."""
    scores = np.zeros((len(faces), len(bodies)))
    for i, face in enumerate(faces):
        x = (face.box.x1 + face.box.x2) / 2
        y = (face.box.y1 + face.box.y2) / 2
        for j, body in enumerate(bodies):
            if poses is not None and poses[j, 0, 2] >= 0.55:
                # Kopfpunkt derselben Pose wie die Arme. Funktioniert auch, wenn
                # eine erhobene Hand die Körperbox weit nach oben verlängert.
                nose_x, nose_y = poses[j, 0, :2]
                dx = abs(nose_x - x) / (face.box.x2 - face.box.x1)
                dy = abs(nose_y - y) / (face.box.y2 - face.box.y1)
                if dx <= 0.45 and dy <= 0.45:
                    scores[i, j] = 1.65 - np.hypot(dx, dy)
                continue
            w, h = body.x2 - body.x1, body.y2 - body.y1
            if w <= 0 or h <= 0:
                continue
            rx, ry = (x - body.x1) / w, (y - body.y1) / h
            if 0 <= rx <= 1 and 0 <= ry <= 0.65:
                scores[i, j] = 1 - np.hypot(rx - 0.5, ry - 0.2)
    links = clear_matches(scores, 0.45, 0.08)
    possible_heads = set(np.flatnonzero((scores >= 0.45).any(axis=0)))
    return links, possible_heads


@dataclass
class Profile:
    last_seen: float
    anchor: np.ndarray | None = None
    recent: np.ndarray | None = None


@dataclass(frozen=True)
class Player:
    slot: int
    person_id: int | None
    face_index: int | None


class IdentitySession:
    def __init__(self, player_count=2):
        if player_count < 1:
            raise ValueError("Mindestens ein Spielerplatz ist erforderlich.")
        self.profiles: dict[int, Profile] = {}
        self.track_links = {}  # Körper-Track -> (Personen-ID, zuletzt gesehen)
        self.next_id = 1
        self.slots = dict.fromkeys(range(1, player_count + 1))
        self.active_slot = 1
        self.visible_faces = {}

    def _new_id(self, now):
        person_id = self.next_id
        self.next_id += 1
        self.profiles[person_id] = Profile(now)
        return person_id

    def assign_player(self, slot: int, person_id: int | None):
        """None gibt den Platz frei. Ein Gesicht muss beim Belegen sichtbar sein."""
        if slot not in self.slots:
            raise ValueError("Unbekannter Spielerplatz.")
        if person_id is not None:
            if person_id not in self.visible_faces:
                raise ValueError("Bitte ein aktuell erkanntes Gesicht mit ID wählen.")
            if any(other != slot and pid == person_id for other, pid in self.slots.items()):
                raise ValueError("Diese Person hat bereits einen Spielerplatz.")
            if all(value is None for value in self.slots.values()):
                self.active_slot = slot
        self.slots[slot] = person_id

    def focus_player(self, slot: int):
        if slot not in self.slots:
            raise ValueError("Unbekannter Spielerplatz.")
        self.active_slot = slot

    def players(self, faces):
        visible = {f.person_id: i for i, f in enumerate(faces) if f.person_id is not None}
        return tuple(Player(slot, pid, visible.get(pid)) for slot, pid in self.slots.items())

    def update(self, features, track_ids, links, possible_heads, now):
        """Ordnet jeder Gesichts- und Körperdetektion höchstens eine Sitzungs-ID zu."""
        self.profiles = {pid: p for pid, p in self.profiles.items()
                         if now - p.last_seen <= 60 or pid in self.slots.values()}
        self.track_links = {tid: (pid, seen) for tid, (pid, seen) in self.track_links.items()
                            if now - seen <= 3 and pid in self.profiles}
        gallery = [pid for pid, p in self.profiles.items() if p.anchor is not None]
        scores = np.full((len(features), len(gallery)), -1.0)
        for i, feature in enumerate(features):
            if feature is None:
                continue
            for j, pid in enumerate(gallery):
                p = self.profiles[pid]
                scores[i, j] = max(feature @ p.anchor, feature @ p.recent)
        matches = clear_matches(scores, 0.48, 0.08)
        face_ids = [None] * len(features)
        body_ids = [None] * len(track_ids)
        for i, feature in enumerate(features):
            if feature is None:
                continue
            if i in matches:
                pid = gallery[matches[i]]
            elif len(gallery) and scores[i].max() >= 0.32:
                continue  # Ein möglicher, aber unklarer Treffer bleibt offen.
            else:
                track = track_ids[links[i]] if i in links else None
                pid, _ = self.track_links.get(track, (None, None))
                if pid is None or self.profiles[pid].anchor is not None:
                    pid = self._new_id(now)
                self.profiles[pid].anchor = self.profiles[pid].recent = feature
            profile = self.profiles[pid]
            profile.last_seen = now
            if feature @ profile.anchor >= 0.62:
                profile.recent = feature
            face_ids[i] = pid
            if i in links:
                body_ids[links[i]] = pid

        self.visible_faces = {pid: i for i, pid in enumerate(face_ids) if pid is not None}
        # Wenn ein bestätigtes Gesicht den Körper-Track wechselt, alte Bindung lösen.
        self.track_links = {tid: pair for tid, pair in self.track_links.items()
                            if pair[0] not in self.visible_faces}
        used = set(self.visible_faces)
        for j, track in enumerate(track_ids):
            if track is None:
                continue
            pid = body_ids[j]
            if pid is None:
                pid, _ = self.track_links.get(track, (None, None))
                if j in possible_heads and (pid is None or self.profiles[pid].anchor is not None):
                    self.track_links.pop(track, None)
                    continue  # Gesicht im Körperrahmen, Identität oder Zuordnung unklar.
                if pid is None or pid in used:
                    pid = self._new_id(now)
                body_ids[j] = pid
            used.add(pid)
            self.track_links[track] = (pid, now)
            self.profiles[pid].last_seen = now
        return face_ids, body_ids
