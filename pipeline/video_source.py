"""Reads frames from a video file, webcam or RTSP stream.

Files are read frame by frame, so nothing is skipped and runs are repeatable.
Live cameras are read on a background thread that keeps only the newest frame.
Otherwise a slow model would fall further and further behind the real scene.
"""

import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.config import resolve_path

log = logging.getLogger(__name__)


@dataclass
class Frame:
    index: int
    timestamp: float  # seconds since the epoch
    image: np.ndarray  # BGR


def is_live(source: int | str) -> bool:
    return isinstance(source, int) or "://" in source


class VideoSource:
    """Iterate over it to get frames; use as a context manager to release the camera."""

    def __init__(self, source: int | str, reconnect_delay: float = 3.0):
        self.live = is_live(source)
        self._source = source if self.live else str(resolve_path(source))
        self._reconnect_delay = reconnect_delay
        self._capture = cv2.VideoCapture(self._source)
        if not self._capture.isOpened():
            # RTSP URLs can contain a password, so never print them.
            name = "live camera" if self.live else self._source
            raise OSError(f"could not open video source: {name}")
        self.fps = self._capture.get(cv2.CAP_PROP_FPS) or 25.0

        self._stop = threading.Event()
        self._new_frame = threading.Condition()
        self._latest: Frame | None = None
        self._thread: threading.Thread | None = None
        if self.live:
            self._thread = threading.Thread(target=self._read_live, daemon=True)
            self._thread.start()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __iter__(self) -> Iterator[Frame]:
        return self._iter_live() if self.live else self._iter_file()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            # The reader owns the capture. Releasing it mid-read can crash OpenCV.
            self._thread.join(timeout=5)
        else:
            self._capture.release()

    def _iter_file(self) -> Iterator[Frame]:
        # Timestamps follow the video's clock, not processing speed, so that
        # dwell times stay correct however fast the model runs.
        start = time.time()
        index = 0
        while not self._stop.is_set():
            ok, image = self._capture.read()
            if not ok:
                return
            yield Frame(index, start + index / self.fps, image)
            index += 1

    def _iter_live(self) -> Iterator[Frame]:
        last_index = -1
        while not self._stop.is_set():
            with self._new_frame:
                # The timeout lets the loop notice close() while a camera is offline.
                self._new_frame.wait_for(
                    lambda: self._latest is not None and self._latest.index > last_index, timeout=0.5
                )
                frame = self._latest
            if frame is not None and frame.index > last_index:
                last_index = frame.index
                yield frame

    def _read_live(self) -> None:
        index = 0
        while not self._stop.is_set():
            ok, image = self._capture.read()
            if ok:
                with self._new_frame:
                    self._latest = Frame(index, time.time(), image)
                    self._new_frame.notify()
                index += 1
                continue
            log.warning("camera disconnected, retrying in %.0f s", self._reconnect_delay)
            self._capture.release()
            if not self._stop.wait(self._reconnect_delay):
                self._capture.open(self._source)
        self._capture.release()
