"""Personen und Gesichter in der Webcam, Pi Camera oder auf einem Foto erkennen."""

import argparse
from dataclasses import asdict
import json
import sys

import cv2

from .cameras import camera_frames
from .track_people import label
from .vision import Observation, Vision


WINDOW = "Personen und Gesichter"
FACE_ROW = 114


def panel_top(observation):
    return 115 + 23 * (len(observation.players) + int(observation.gesture_signup))


def estimate_text(name, estimate, score):
    if score is None:
        return f"{name}  --"
    value = estimate.label if estimate else "unklar"
    return f"{name}  {value}  ({score:.0%})"


def draw(frame, observation: Observation, message=""):
    width = observation.width
    top = panel_top(observation)
    height = max(observation.height, top + FACE_ROW * len(observation.faces))
    preview = cv2.copyMakeBorder(frame, 0, height - observation.height, 0, 355,
                                 cv2.BORDER_CONSTANT, value=(32, 32, 32))
    text_color = (235, 235, 235)
    status = "Person erkannt" if observation.person_present else "Keine Person erkannt"
    label(preview, status, (width + 12, 25), text_color)
    for player in observation.players:
        state = "frei" if player.person_id is None else f"ID {player.person_id}"
        if player.person_id is not None and player.face_index is None:
            state += " | nicht erkannt"
        active = " (Ziel)" if player.slot == observation.active_slot else ""
        label(preview, f"Spieler {player.slot}{active}: {state}", (width + 12, 28 + 23 * player.slot), text_color)
    if observation.gesture_signup:
        hint = "Anmelden: Hand 1,2 s auf Kopfhoehe"
        if all(p.person_id is not None for p in observation.players):
            hint = "Alle Spielerplaetze belegt"
        elif observation.palms and all(p.person_id is None for p in observation.palms):
            hint = "Hand sichtbar | Zuordnung unklar"
        label(preview, hint, (width + 8, top - 85), (110, 205, 255))
    label(preview, f"Taste 1-{len(observation.players)}: Spielerplatz waehlen", (width + 8, top - 62), text_color)
    label(preview, "Klick: ID zuweisen | X: Platz leeren", (width + 8, top - 39), text_color)
    if message:
        label(preview, message, (width + 8, top - 15), (110, 205, 255))
    for box in observation.people:
        color = (255, 180, 50)
        cv2.rectangle(preview, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), color, 2)
        body_name = f"ID {box.person_id}" if box.person_id is not None else "Person"
        label(preview[:, :width], f"{body_name} {box.detection_score:.0%}",
              (box.x1 + 2, max(18, box.y2 - 5)), color)
    for palm in observation.palms:
        color = (80, 255, 100) if palm.raised else (80, 210, 255)
        name = f"Hand ID {palm.person_id}" if palm.person_id is not None else "Hand"
        cv2.circle(preview[:, :width], (palm.x, palm.y), max(5, palm.size // 3), color, 2)
        label(preview[:, :width], f"{name} {palm.detection_score:.0%}",
              (palm.x, max(18, palm.y - palm.size // 3 - 4)), color)
    for index, face in enumerate(observation.faces):
        box = face.box
        selected = observation.target is not None and index == observation.target.face_index
        color = (80, 255, 100) if selected else (80, 210, 255)
        cv2.rectangle(preview, (box.x1, box.y1), (box.x2 - 1, box.y2 - 1), color, 2)
        if selected:
            center = ((box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2)
            cv2.drawMarker(preview, center, color, cv2.MARKER_CROSS, 18, 2)
        title = f"ID {face.person_id}" if face.person_id is not None else "ID unklar"
        player = next((p for p in observation.players if p.face_index == index), None)
        if player:
            title += f" / Spieler {player.slot}"
        elif face.person_id is not None:
            title += " / Gast"
        label(preview[:, :width], title, (box.x1, max(18, box.y1 - 5)), color)
        y = top + 20 + FACE_ROW * index
        if selected:
            title += " (Ziel)"
        label(preview, f"{title}  {face.detection_score:.0%}", (width + 12, y), color)
        expression = face.expression
        expression_score = expression.score if expression else None
        lines = (
            estimate_text("Alter", face.age_group, face.age_score),
            estimate_text("Geschlecht", face.gender_estimate, face.gender_score),
            estimate_text("Mimik", expression if expression and expression.score >= 0.5 else None, expression_score),
        )
        for row, text in enumerate(lines, start=1):
            label(preview, text, (width + 12, y + 23 * row), text_color)
        if face.signup_progress is not None and player is None:
            label(preview, f"Hand halten: {face.signup_progress:.0%}", (width + 12, y + 92), color)
    return preview


class PlayerControls:
    def __init__(self, vision):
        self.vision = vision
        self.observation = None
        self.message = ""

    def click(self, event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN or self.observation is None:
            return
        obs = self.observation
        if x >= obs.width:
            index = (y - panel_top(obs)) // FACE_ROW
            hits = obs.faces[index:index + 1] if index >= 0 else ()
        else:
            hits = [f for f in obs.faces if f.box.x1 <= x < f.box.x2 and f.box.y1 <= y < f.box.y2]
        if len(hits) != 1 or hits[0].person_id is None:
            self.message = "Gesicht oder eindeutige ID anklicken."
            return
        slot = obs.active_slot
        pid = hits[0].person_id
        try:
            self.vision.session.assign_player(slot, pid)
        except ValueError as exc:
            self.message = str(exc)
            return
        self.observation = self.vision.apply_players(obs)
        self.message = f"ID {pid} spielt auf Platz {slot}."

    def key(self, key):
        session = self.vision.session
        if ord("1") <= key <= ord("9") and int(chr(key)) in session.slots:
            session.focus_player(int(chr(key)))
        elif key == ord("x"):
            session.assign_player(session.active_slot, None)
        else:
            return False
        self.message = ""
        self.observation = self.vision.apply_players(self.observation)
        return True


def process(frames, vision, *, headless, still=False):
    if not headless:
        controls = PlayerControls(vision)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, controls.click)
    for frame in frames:
        observation = vision.analyze(frame)
        if headless or still:
            data = asdict(observation)
            data["person_present"] = observation.person_present
            print(json.dumps(data, ensure_ascii=False), flush=True)
        if not headless:
            controls.observation = observation
            while True:
                cv2.imshow(WINDOW, draw(frame, controls.observation, controls.message))
                key = cv2.waitKey(30 if still else 1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                    return
                handled = controls.key(key)
                if not still or (key != 255 and not handled):
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--picamera", action="store_true", help="Raspberry Pi Camera mit Picamera2 verwenden")
    source.add_argument("--image", metavar="DATEI", help="ein einzelnes Bild auswerten")
    parser.add_argument("--camera", type=int, default=0, help="Kameraindex (Standard 0)")
    parser.add_argument("--headless", action="store_true", help="JSON pro Bild auf stdout ausgeben")
    parser.add_argument("--no-attributes", action="store_true", help="Alters- und Geschlechtsschätzung abschalten")
    parser.add_argument("--no-gesture", action="store_true", help="Anmeldung per Armheben abschalten")
    parser.add_argument("--free-target", action="store_true", help="ohne belegte Spielerplätze einem beliebigen Gesicht folgen")
    parser.add_argument("--players", type=int, choices=range(1, 10), default=2, help="Anzahl der Spielerplätze (Standard 2)")
    args = parser.parse_args()
    vision_options = dict(attributes=not args.no_attributes, players_only=not args.free_target,
                          player_count=args.players, gesture_signup=not (args.no_gesture or args.image))

    try:
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                parser.exit(1, f"Bild konnte nicht gelesen werden: {args.image}\n")
            process([frame], Vision(**vision_options), headless=args.headless, still=True)
        else:
            with camera_frames(pi=args.picamera, index=args.camera) as frames:
                process(frames, Vision(**vision_options), headless=args.headless)
    except (RuntimeError, OSError, cv2.error) as exc:
        sys.exit(f"Erkennung konnte nicht ausgeführt werden: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
