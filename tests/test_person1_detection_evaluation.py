import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import person1_detection_evaluation as evaluation


class FakeCapture:
    def __init__(self, _path, frame_count=20):
        self.frame_count = frame_count
        self.position = 0
        self.seek_calls = []
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == evaluation.cv2.CAP_PROP_FPS:
            return 25.0
        if prop == evaluation.cv2.CAP_PROP_FRAME_COUNT:
            return self.frame_count
        raise AssertionError(f"Unexpected video property {prop}")

    def set(self, prop, value):
        self.seek_calls.append((prop, value))
        self.position = value

    def read(self):
        if self.position >= self.frame_count:
            return False, None
        frame_number = self.position + 1
        self.position += 1
        return True, frame_number

    def release(self):
        self.released = True


class FakeScores:
    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [0.9]


class FakeBoxes:
    def __init__(self):
        self.conf = FakeScores()

    def __len__(self):
        return 1


class FakeModel:
    def __init__(self):
        self.frame_sources = []

    def predict(self, **kwargs):
        self.frame_sources.append(kwargs["source"])
        return [SimpleNamespace(boxes=FakeBoxes())]


def _prepare_evaluation(tmp_path, monkeypatch):
    weights = tmp_path / "yolo11n.pt"
    weights.touch()
    monkeypatch.setattr(evaluation, "MODEL", weights)
    monkeypatch.setattr(evaluation, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(evaluation, "choose_device", lambda _device: "cpu")
    model = FakeModel()
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _path: model))
    video = tmp_path / "clip.mp4"
    video.touch()
    capture = FakeCapture(video)
    monkeypatch.setattr(evaluation.cv2, "VideoCapture", lambda _path: capture)
    return video, capture, model


def test_start_frame_parser_defaults_to_first_frame():
    args = evaluation.build_parser().parse_args([])
    assert args.start_frame == 1


def test_start_frame_seeking_stride_max_and_reported_frame_numbers(tmp_path, monkeypatch):
    video, capture, model = _prepare_evaluation(tmp_path, monkeypatch)

    summary_path = evaluation.evaluate(
        [video], max_frames=2, stride=3, device="cpu", start_frame=5
    )

    assert capture.seek_calls == [(evaluation.cv2.CAP_PROP_POS_FRAMES, 4)]
    assert model.frame_sources == [5, 8]
    assert capture.released
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["start_frame"] == 5
    assert summary["first_processed_frame"] == 5
    assert summary["last_processed_frame"] == 8
    assert summary["per_video"][0]["start_frame"] == 5
    assert summary["per_video"][0]["first_processed_frame"] == 5
    assert summary["per_video"][0]["last_processed_frame"] == 8
    assert summary["per_video"][0]["processed_frames"] == 2
    with Path(summary["frames_csv"]).open(newline="", encoding="utf-8") as file:
        assert [int(row["frame"]) for row in csv.DictReader(file)] == [5, 8]


def test_start_frame_beyond_video_length_fails_and_releases_capture(tmp_path, monkeypatch):
    video, capture, model = _prepare_evaluation(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="start_frame 21 exceeds video frame count 20"):
        evaluation.evaluate([video], max_frames=5, stride=1, device="cpu", start_frame=21)
    assert capture.released
    assert model.frame_sources == []
