"""Zeigt Personen-IDs und die vorgeschlagene Drehrichtung live an."""

import argparse
from dataclasses import dataclass

import cv2


WINDOW = "Personen-Tracking"
LEFT_EDGE = 0.4
RIGHT_EDGE = 0.6


@dataclass(frozen=True)
class Person:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center_x(self):
        return (self.x1 + self.x2) / 2


def turn_direction(center_x, frame_width):
    if center_x < frame_width * LEFT_EDGE:
        return "LINKS DREHEN"
    if center_x > frame_width * RIGHT_EDGE:
        return "RECHTS DREHEN"
    return "HALTEN"


def get_people(model, frame):
    result = model.track(frame, classes=[0], persist=True, tracker="botsort.yaml", verbose=False)[0]
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    ids = boxes.id.int().cpu().tolist()
    coordinates = boxes.xyxy.int().cpu().tolist()
    return [Person(track_id, *box) for track_id, box in zip(ids, coordinates)]


def label(frame, text, origin, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, _), _ = cv2.getTextSize(text, font, 0.55, 1)
    x, y = origin
    origin = (max(4, min(x, frame.shape[1] - text_width - 4)), y)
    cv2.putText(frame, text, origin, font, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, font, 0.55, color, 1, cv2.LINE_AA)


def draw_frame(frame, people, target_id):
    height, width = frame.shape[:2]
    for edge in (LEFT_EDGE, RIGHT_EDGE):
        x = round(width * edge)
        cv2.line(frame, (x, 0), (x, height - 1), (170, 170, 170), 1)

    status = "Roboter: STOPP | Warte auf eine Person"
    if target_id is not None:
        status = f"Roboter: STOPP | ID {target_id} verloren (R: neues Ziel)"

    for person in people:
        direction = turn_direction(person.center_x, width)
        is_target = person.track_id == target_id
        color = (95, 235, 95) if is_target else (255, 195, 70)
        cv2.rectangle(frame, (person.x1, person.y1), (person.x2, person.y2), color, 2)
        label(frame, f"ID {person.track_id} | {direction}", (person.x1, max(48, person.y1 - 8)), color)
        if is_target:
            status = f"Roboter: {direction} | Ziel ID {target_id}"

    label(frame, status, (12, 24), (255, 255, 255))
    label(frame, "Q / Esc: Ende   R: Ziel neu waehlen", (12, height - 12), (255, 255, 255))


def run(capture, model, live):
    target_id = None
    first_frame = True
    while True:
        ok, frame = capture.read()
        if not ok:
            if live or first_frame:
                raise SystemExit("Keine Bilder empfangen. Kamera oder Videodatei pruefen.")
            break
        first_frame = False

        people = get_people(model, frame)
        if target_id is None and people:
            image_center = frame.shape[1] / 2
            nearest = min(people, key=lambda person: abs(person.center_x - image_center))
            target_id = nearest.track_id

        draw_frame(frame, people, target_id)
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            target_id = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Webcam-Index (Standard: 0)")
    source.add_argument("--video", help="Videodatei als Alternative zur Webcam")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO-Modell (Standard: yolo26n.pt)")
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.camera if args.video is None else args.video)
    try:
        if not capture.isOpened():
            if args.video is not None:
                raise SystemExit(f"Videodatei konnte nicht geoeffnet werden: {args.video}")
            raise SystemExit(f"Webcam {args.camera} konnte nicht geoeffnet werden. Probiere --camera 1 oder --video.")

        from ultralytics import YOLO

        model = YOLO(args.model, task="detect")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            run(capture, model, live=args.video is None)
        finally:
            cv2.destroyAllWindows()
    finally:
        capture.release()


if __name__ == "__main__":
    main()
