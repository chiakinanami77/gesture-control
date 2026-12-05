"""Read the latest camera frame without blocking the control loop."""

import threading
import time

import cv2


class CameraStream:
    def __init__(self, camera_id, width, height):
        self._camera_id = camera_id
        self._width = width
        self._height = height
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._error = None
        self._thread = threading.Thread(target=self._capture, daemon=True)

    def start(self):
        self._thread.start()

    def _capture(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self._camera_id, cv2.CAP_DSHOW)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {self._camera_id}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera stopped returning frames")
                with self._lock:
                    self._latest = (time.perf_counter(), frame)
        except Exception as error:
            with self._lock:
                self._error = str(error)
        finally:
            if cap is not None:
                cap.release()

    def snapshot(self):
        with self._lock:
            return self._latest, self._error

    def close(self):
        self._stop.set()
        self._thread.join(timeout=0.25)
