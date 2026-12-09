import time

import cv2
import numpy as np
import pytest

from pipeline import video_source
from pipeline.video_source import VideoSource, is_live


def test_is_live():
    assert is_live(0)
    assert is_live("rtsp://camera/stream")
    assert not is_live("data/videos/a.mp4")
    assert not is_live(r"C:\videos\a.mp4")


def test_file_yields_every_frame_on_the_video_clock(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(12):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    with VideoSource(str(path)) as video:
        frames = list(video)
    assert [f.index for f in frames] == list(range(12))
    assert frames[10].timestamp - frames[0].timestamp == pytest.approx(1.0)


def test_missing_file_is_an_error():
    with pytest.raises(OSError, match="nope.mp4"):
        VideoSource("nope.mp4")


class FakeCamera:
    """100 FPS camera that drops its connection once, at the 20th read."""

    def __init__(self, _source):
        self.reads = 0
        self.opens = 1

    def isOpened(self):
        return True

    def get(self, _property):
        return 100.0

    def open(self, _source):
        self.opens += 1

    def read(self):
        time.sleep(0.01)
        self.reads += 1
        return self.reads != 20, np.zeros((2, 2, 3), np.uint8)

    def release(self):
        pass


def test_live_source_skips_stale_frames_and_reconnects(monkeypatch):
    monkeypatch.setattr(video_source.cv2, "VideoCapture", FakeCamera)
    indexes = []
    with VideoSource("rtsp://fake", reconnect_delay=0.01) as video:
        for frame in video:
            indexes.append(frame.index)
            time.sleep(0.05)  # a model much slower than the camera
            if frame.index > 40:
                break
    assert indexes == sorted(set(indexes))
    assert len(indexes) < 25
    assert video._capture.opens == 2
