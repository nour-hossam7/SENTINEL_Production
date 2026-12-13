from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from tools import generate_person1_videos as batch


ROOT = Path(__file__).resolve().parents[1]


def test_generator_import_setup_works_when_started_from_tools_directory():
    code = (
        "import sys; "
        "import generate_person1_videos as generator; "
        "generator._startup_smoke_check(); "
        "import citic_core; "
        "assert Path(citic_core.__file__).resolve() == generator.ROOT / 'citic_core.py'; "
        "print(citic_core.__file__)"
    )
    code = "from pathlib import Path; " + code
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT / "tools",
        capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert str(ROOT / "citic_core.py") in result.stdout


def test_startup_smoke_check_reports_missing_required_import(monkeypatch):
    real_import_module = batch.importlib.import_module

    def failing_import(name):
        if name == "citic_core":
            raise ModuleNotFoundError("No module named 'citic_core'")
        return real_import_module(name)

    monkeypatch.setattr(batch.importlib, "import_module", failing_import)
    try:
        batch._startup_smoke_check()
    except RuntimeError as exc:
        assert "Required import 'citic_core' is unavailable" in str(exc)
    else:
        raise AssertionError("missing project import was not reported")


def write_source_video(path: Path, frames: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (64, 48)
    )
    assert writer.isOpened()
    try:
        for index in range(frames):
            writer.write(np.full((48, 64, 3), index * 20, dtype=np.uint8))
    finally:
        writer.release()


class FakeTracker:
    def __init__(self, local_id):
        self.local_id = local_id
        self.calls = 0

    def __call__(self, _frame):
        self.calls += 1
        return [{"id": self.local_id, "box": [4, 5, 28, 38], "conf": 0.875}]


def test_batch_processes_videos_sequentially_and_verifies_outputs(tmp_path):
    dataset = tmp_path / "data" / "CITIC"
    first = dataset / "capture1" / "HallSeg.mp4"
    second = dataset / "capture2" / "PC.mp4"
    write_source_video(first, frames=4)
    write_source_video(second, frames=3)
    model = tmp_path / "yolo11n.pt"
    model.touch()
    trackers = []

    def tracker_factory(_detector, _model_path):
        tracker = FakeTracker(local_id=len(trackers) + 7)
        trackers.append(tracker)
        return tracker

    output = tmp_path / "outputs" / "videos"
    summary = batch.generate_all(
        dataset, output, model,
        detector_factory=lambda _path: object(),
        tracker_factory=tracker_factory,
    )

    assert summary["expected_videos"] == 15
    assert summary["successful_videos"] == 2
    assert summary["failed_videos"] == 13
    assert [tracker.calls for tracker in trackers] == [4, 3]
    assert trackers[0] is not trackers[1]
    assert (output / "capture1" / "HallSeg.mp4").is_file()
    assert (output / "capture2" / "PC.mp4").is_file()
    assert not (output / "capture1" / "HallSeg.mp4").resolve() == first.resolve()

    for entry in summary["videos"]:
        if entry["status"] == "success":
            assert entry["output_fps"] == 12.0
            assert entry["output_resolution"] == {"width": 64, "height": 48}
            assert entry["decoded_frames"] == entry["frames_processed"]
            assert entry["total_person_detections"] == entry["frames_processed"]
            assert entry["unique_local_track_ids"]
        else:
            assert entry["errors"]
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert saved == summary


def test_unreadable_video_does_not_stop_later_video_and_partial_outputs_are_removed(tmp_path):
    dataset = tmp_path / "dataset"
    unreadable = dataset / "capture1" / "HallSeg.mp4"
    unreadable.parent.mkdir(parents=True)
    unreadable.write_bytes(b"not a video")
    valid = dataset / "capture1" / "HallWide.mp4"
    write_source_video(valid, frames=2)
    model = tmp_path / "weights.pt"
    model.touch()
    trackers = []

    def tracker_factory(_detector, _model_path):
        tracker = FakeTracker(3)
        trackers.append(tracker)
        return tracker

    output = tmp_path / "outputs"
    summary = batch.generate_all(
        dataset, output, model,
        detector_factory=lambda _path: object(),
        tracker_factory=tracker_factory,
    )

    rows = {Path(row["input_path"]).relative_to(dataset).as_posix(): row for row in summary["videos"]}
    assert rows["capture1/HallSeg.mp4"]["status"] == "error"
    assert rows["capture1/HallSeg.mp4"]["frames_processed"] == 0
    assert rows["capture1/HallWide.mp4"]["status"] == "success"
    assert rows["capture1/HallWide.mp4"]["frames_processed"] == 2
    assert len(trackers) == 2
    assert trackers[0] is not trackers[1]
    assert not (output / "capture1" / "HallSeg.mp4").exists()
    assert not list(output.rglob("*.partial.mp4"))


def test_existing_generated_video_is_not_overwritten(tmp_path):
    source = tmp_path / "capture1" / "HallSeg.mp4"
    write_source_video(source)
    destination = tmp_path / "outputs" / "capture1" / "HallSeg.mp4"
    destination.parent.mkdir(parents=True)
    original = b"preserve existing output"
    destination.write_bytes(original)
    tracker = FakeTracker(1)

    record = batch._process_video("capture1/HallSeg", source, destination, tracker)

    assert record["status"] == "error"
    assert "refusing to overwrite" in record["errors"][0]
    assert destination.read_bytes() == original
    assert tracker.calls == 0


def test_progress_is_flushed_and_summary_updates_between_videos(tmp_path, capsys):
    dataset = tmp_path / "dataset"
    write_source_video(dataset / "capture1" / "HallSeg.mp4", frames=4)
    write_source_video(dataset / "capture1" / "HallWide.mp4", frames=4)
    model = tmp_path / "weights.pt"
    model.touch()
    output = tmp_path / "outputs"
    snapshots = []

    def tracker_factory(_detector, _model_path):
        saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        snapshots.append(saved)
        return FakeTracker(len(snapshots))

    batch.generate_all(
        dataset, output, model,
        detector_factory=lambda _path: object(),
        tracker_factory=tracker_factory,
        progress_interval=2,
    )

    stdout = capsys.readouterr().out
    assert "Starting [1/15] capture1/HallSeg.mp4" in stdout
    assert "Source: 4 frames | 12 FPS | 64x48" in stdout
    assert "Progress capture1/HallSeg.mp4: 2/4 (50.0%)" in stdout
    assert "elapsed" in stdout and "effective" in stdout and "FPS" in stdout
    assert snapshots[0]["videos"][0]["status"] == "processing"
    assert snapshots[1]["videos"][0]["status"] == "success"
    assert snapshots[1]["videos"][1]["status"] == "processing"
    assert snapshots[1]["videos"][2]["status"] == "pending"


def test_failed_output_validation_never_publishes_final_file(tmp_path, monkeypatch):
    source = tmp_path / "capture1" / "HallSeg.mp4"
    write_source_video(source, frames=3)
    destination = tmp_path / "outputs" / "capture1" / "HallSeg.mp4"
    destination.parent.mkdir(parents=True)
    writers = []
    real_writer = cv2.VideoWriter

    class ReleaseTrackingWriter:
        def __init__(self, *args):
            self.inner = real_writer(*args)
            self.released = False

        def isOpened(self):
            return self.inner.isOpened()

        def write(self, frame):
            self.inner.write(frame)

        def release(self):
            self.released = True
            self.inner.release()

    def writer_factory(*args):
        writer = ReleaseTrackingWriter(*args)
        writers.append(writer)
        return writer

    def reject_validation(*_args, **_kwargs):
        assert writers[-1].released
        raise RuntimeError("simulated output decode failure")

    monkeypatch.setattr(batch, "_verify_video", reject_validation)
    record = batch._process_video(
        "capture1/HallSeg", source, destination, FakeTracker(1),
        writer_factory=writer_factory,
    )

    assert record["status"] == "error"
    assert "simulated output decode failure" in record["errors"][0]
    assert not destination.exists()
    assert not list(destination.parent.glob("*.partial.mp4"))


def test_keyboard_interrupt_cleans_current_temp_and_preserves_completed_outputs(tmp_path):
    dataset = tmp_path / "dataset"
    write_source_video(dataset / "capture1" / "HallSeg.mp4", frames=3)
    write_source_video(dataset / "capture1" / "HallWide.mp4", frames=3)
    model = tmp_path / "weights.pt"
    model.touch()
    output = tmp_path / "outputs"
    trackers = []
    captures = []
    writers = []
    real_capture = cv2.VideoCapture
    real_writer = cv2.VideoWriter

    class ReleaseTrackingCapture:
        def __init__(self, *args):
            self.inner = real_capture(*args)
            self.released = False

        def isOpened(self):
            return self.inner.isOpened()

        def get(self, prop):
            return self.inner.get(prop)

        def read(self):
            return self.inner.read()

        def release(self):
            self.released = True
            self.inner.release()

    class ReleaseTrackingWriter:
        def __init__(self, *args):
            self.inner = real_writer(*args)
            self.released = False

        def isOpened(self):
            return self.inner.isOpened()

        def write(self, frame):
            self.inner.write(frame)

        def release(self):
            self.released = True
            self.inner.release()

    def capture_factory(*args):
        cap = ReleaseTrackingCapture(*args)
        captures.append(cap)
        return cap

    def writer_factory(*args):
        writer = ReleaseTrackingWriter(*args)
        writers.append(writer)
        return writer

    class InterruptingTracker:
        def __call__(self, _frame):
            raise KeyboardInterrupt

    def tracker_factory(_detector, _model_path):
        tracker = FakeTracker(5) if not trackers else InterruptingTracker()
        trackers.append(tracker)
        return tracker

    summary = batch.generate_all(
        dataset, output, model,
        detector_factory=lambda _path: object(),
        tracker_factory=tracker_factory,
        capture_factory=capture_factory,
        writer_factory=writer_factory,
    )

    statuses = {row["source_id"]: row["status"] for row in summary["videos"]}
    assert summary["batch_status"] == "interrupted"
    assert statuses["capture1/HallSeg.mp4"] == "success"
    assert statuses["capture1/HallWide.mp4"] == "interrupted"
    assert statuses["capture1/PC.mp4"] == "pending"
    assert summary["interrupted_video"] == "capture1/HallWide.mp4"
    assert (output / "capture1" / "HallSeg.mp4").is_file()
    assert not (output / "capture1" / "HallWide.mp4").exists()
    assert not list(output.rglob("*.partial.mp4"))
    assert all(cap.released for cap in captures)
    assert all(writer.released for writer in writers)
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert saved["batch_status"] == "interrupted"
