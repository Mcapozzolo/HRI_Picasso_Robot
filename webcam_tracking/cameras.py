"""Bildquellen für Laptop und Raspberry Pi. Beide liefern BGR-Arrays."""

from contextlib import contextmanager

import cv2


def _webcam_frames(camera, index):
    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError(f"Webcam {index} liefert keine Bilder mehr.")
        yield frame


def _pi_frames(camera):
    while True:
        yield camera.capture_array("main")


@contextmanager
def camera_frames(*, pi: bool = False, index: int = 0):
    """Liefert einen Iterator. Das Verlassen des with-Blocks gibt die Kamera frei."""
    if pi:
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError("Picamera2 fehlt. Installation für Raspberry Pi OS siehe README.md.") from exc
        with Picamera2(camera_num=index) as camera:
            # Picamera2 liefert für RGB888 die Bytefolge B, G, R.
            config = camera.create_video_configuration(main={"size": (640, 480), "format": "RGB888"})
            camera.configure(config)
            camera.start()
            yield _pi_frames(camera)
        return

    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Webcam {index} lässt sich nicht öffnen. Kameraindex und Zugriff prüfen.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        yield _webcam_frames(camera, index)
    finally:
        camera.release()
