import csv
from pathlib import Path

import pytest

from tools import inspect_raw_detections as diagnostic


class FakeCapture:
    def __init__(self, _path, frame_count=10):
        self.frame_count = frame_count
        self.released = False
        self.position = None

    def isOpened(self):
        return True

    def get(self, _property):
        return self.frame_count

    def set(self, _property, value):
        self.position = value

    def read(self):
        return True, f"frame-{self.position}"

    def release(self):
        self.released = True


class FakeValues:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        boxes = type("Boxes", (), {
            "xyxy": FakeValues([[1.25, 2.5, 30.75, 40.0]]),
            "conf": FakeValues([0.87543]),
        })()
        return [type("Result", (), {"boxes": boxes, "plot": lambda self: "annotated"})()]


def test_parser_defaults_and_options():
    args = diagnostic.build_parser().parse_args(["--video", "sample.mp4"])
    assert args.frames == [1, 100, 300, 500]
    assert args.conf == 0.25
    assert args.device == "cpu"
    assert args.imgsz == 640

    args = diagnostic.build_parser().parse_args([
        "--video", "sample.mp4", "--frames", "2", "5", "--conf", "0.4",
        "--device", "0", "--imgsz", "320",
    ])
    assert (args.frames, args.conf, args.device, args.imgsz) == ([2, 5], 0.4, "0", 320)


def test_invalid_video_and_out_of_range_frames_fail_before_model_load(tmp_path, monkeypatch):
    weights = tmp_path / "yolo11n.pt"
    weights.touch()
    monkeypatch.setattr(diagnostic, "MODEL", weights)
    model_loads = []

    with pytest.raises(FileNotFoundError, match="Input video not found"):
        diagnostic.inspect_video(tmp_path / "missing.mp4", [1], model_factory=lambda _: model_loads.append(1))

    video = tmp_path / "short.mp4"
    video.touch()
    capture = FakeCapture(str(video), frame_count=4)
    with pytest.raises(ValueError, match="exceed video frame count 4"):
        diagnostic.inspect_video(
            video, [5], model_factory=lambda _: model_loads.append(1),
            capture_factory=lambda _: capture,
        )
    assert capture.released
    assert model_loads == []


def test_output_contains_annotations_and_detection_csv_per_video(tmp_path, monkeypatch):
    weights = tmp_path / "yolo11n.pt"
    weights.touch()
    output_root = tmp_path / "outputs"
    monkeypatch.setattr(diagnostic, "MODEL", weights)
    monkeypatch.setattr(diagnostic, "OUTPUT_ROOT", output_root)
    model = FakeModel()
    captures = []

    def capture_factory(path):
        capture = FakeCapture(path)
        captures.append(capture)
        return capture

    def image_writer(path, image):
        Path(path).write_text(str(image), encoding="utf-8")
        return True

    first = tmp_path / "PF" / "sample.mp4"
    second = tmp_path / "Showroom" / "sample.mp4"
    first.parent.mkdir()
    second.parent.mkdir()
    first.touch()
    second.touch()

    out1, counts1, total1 = diagnostic.inspect_video(
        first, [1], model_factory=lambda _: model, capture_factory=capture_factory,
        image_writer=image_writer,
    )
    out2, counts2, total2 = diagnostic.inspect_video(
        second, [1], model_factory=lambda _: model, capture_factory=capture_factory,
        image_writer=image_writer,
    )

    assert out1 != out2
    assert counts1 == counts2 == {1: 1}
    assert total1 == total2 == 1
    assert (out1 / "raw_frame_0001.jpg").read_text(encoding="utf-8") == "annotated"
    assert (out2 / "raw_frame_0001.jpg").is_file()
    with (out1 / "raw_detections.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows == [{
        "frame": "1", "detection_number": "1", "x1": "1.25", "y1": "2.5",
        "x2": "30.75", "y2": "40.0", "confidence": "0.8754",
    }]
    assert all(capture.released for capture in captures)
    assert model.calls[0]["classes"] == [0]
    assert model.calls[0]["device"] == "cpu"
