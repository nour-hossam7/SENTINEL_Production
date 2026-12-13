"""Synthetic detector fixtures with the installed real Ultralytics BYTETracker."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
import ultralytics
from ultralytics.engine.results import Results
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers import byte_tracker as byte_tracker_module

import citic_core
from citic_core import Settings, YoloTracker


class SyntheticPredictor:
    def __init__(self, frames):
        self.frames = list(frames)
        self.kwargs = []

    def predict(self, **kwargs):
        self.kwargs.append(kwargs)
        rows = self.frames.pop(0) if self.frames else []
        image = kwargs['source']
        boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        return [Results(orig_img=image, path='synthetic.jpg', names={0: 'person'}, boxes=boxes)]


class RecordingByteTracker:
    def __init__(self, tracker):
        self.tracker = tracker
        self.inputs = []

    def update(self, boxes, frame):
        self.inputs.append(boxes.data.clone())
        return self.tracker.update(boxes, frame)


def make_tracker(rows_per_frame):
    config_path = Path(__file__).resolve().parents[1] / 'configs' / 'custom_bytetrack.yaml'
    args = SimpleNamespace(**yaml.safe_load(config_path.read_text(encoding='utf-8')))
    tracker = YoloTracker.__new__(YoloTracker)
    tracker.cfg = Settings(conf=0.25, iou=0.7, classes=None, imgsz=640)
    tracker.conf = 0.25
    tracker.iou = 0.7
    tracker.device = 'cpu'
    tracker.model = SyntheticPredictor(rows_per_frame)
    tracker.tracker = RecordingByteTracker(BYTETracker(args=args))
    tracker.containment_threshold = 0.90
    tracker.center_x_threshold = 0.25
    tracker.bottom_alignment_threshold = 0.08
    tracker.total_raw_detections = 0
    tracker.total_kept_detections = 0
    tracker.total_removed_detections = 0
    tracker.inference_seconds_total = 0.0
    tracker.inference_calls = 0
    tracker.inference_successes = 0
    tracker.inference_failures = 0
    tracker.tracking_calls = 0
    tracker.tracking_updates = 0
    tracker.tracking_failures = 0
    tracker.tracking_seconds_total = 0.0
    tracker.last_failure_stage = None
    tracker._byte_tracker_class = BYTETracker
    tracker._tracker_args = args
    return tracker


def patch_constructor_dependencies(monkeypatch, *, cuda=False, device_count=1, yaml_text=None):
    loaded_models = []
    tracker_args = []

    class FakeYolo:
        def __init__(self, path):
            loaded_models.append(path)

    class FakeByteTracker:
        def __init__(self, args):
            tracker_args.append(args)

    monkeypatch.setattr(ultralytics, 'YOLO', FakeYolo)
    monkeypatch.setattr(byte_tracker_module, 'BYTETracker', FakeByteTracker)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: device_count)
    if yaml_text is not None:
        original_open = Path.open

        def patched_open(path, *args, **kwargs):
            if path.name == 'custom_bytetrack.yaml':
                import io
                return io.StringIO(yaml_text)
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'open', patched_open)
    return loaded_models, tracker_args


def test_constructor_local_path_yaml_and_independent_trackers(tmp_path, monkeypatch):
    loaded, args_seen = patch_constructor_dependencies(monkeypatch)
    weights = tmp_path / 'detector.pt'
    weights.write_bytes(b'placeholder; YOLO is mocked')
    first = YoloTracker(Settings(model=str(weights), device='cpu'))
    second = YoloTracker(Settings(model=str(weights), device='cpu'))
    assert loaded == [str(weights), str(weights)]
    assert first.tracker is not second.tracker
    assert args_seen[0].tracker_type == 'bytetrack'
    assert args_seen[0].track_buffer == 90


def test_constructor_can_share_detector_without_sharing_bytetrack(tmp_path, monkeypatch):
    loaded, _ = patch_constructor_dependencies(monkeypatch)
    weights = tmp_path / 'detector.pt'
    weights.touch()

    first = YoloTracker(Settings(model=str(weights), device='cpu'))
    second = YoloTracker(
        Settings(model=str(weights), device='cpu'), shared_model=first.model,
    )

    assert len(loaded) == 1
    assert first.model is second.model
    assert first.tracker is not second.tracker


def test_constructor_legacy_models_fallback_and_missing_weights(tmp_path, monkeypatch):
    loaded, _ = patch_constructor_dependencies(monkeypatch)
    project_root = tmp_path / 'project'
    model_path = project_root / 'models' / 'yolo11n.pt'
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b'placeholder; YOLO is mocked')
    monkeypatch.setattr(citic_core, '__file__', str(project_root / 'citic_core.py'))
    tracker_config = Path(__file__).resolve().parents[1] / 'configs' / 'custom_bytetrack.yaml'
    (project_root / 'configs').mkdir()
    (project_root / 'configs' / 'custom_bytetrack.yaml').write_text(
        tracker_config.read_text(encoding='utf-8'), encoding='utf-8'
    )
    tracker = YoloTracker(Settings(model='yolo11n.pt', device='cpu'))
    assert Path(loaded[0]).name == 'yolo11n.pt'
    assert Path(loaded[0]) == model_path
    with pytest.raises(FileNotFoundError, match='YOLO model weights not found'):
        YoloTracker(Settings(model=str(tmp_path / 'missing.pt'), device='cpu'))


def test_constructor_rejects_wrong_tracker_yaml(tmp_path, monkeypatch):
    patch_constructor_dependencies(monkeypatch, yaml_text='tracker_type: botsort\n')
    weights = tmp_path / 'detector.pt'
    weights.touch()
    with pytest.raises(ValueError, match='tracker_type: bytetrack'):
        YoloTracker(Settings(model=str(weights), device='cpu'))


@pytest.mark.parametrize(('device', 'cuda', 'count', 'expected'), [
    ('auto', False, 0, 'cpu'), ('auto', True, 1, 0), ('cpu', True, 1, 'cpu'),
    ('0', True, 1, 0),
])
def test_constructor_device_selection(monkeypatch, tmp_path, device, cuda, count, expected):
    patch_constructor_dependencies(monkeypatch, cuda=cuda, device_count=count)
    weights = tmp_path / 'detector.pt'
    weights.touch()
    assert YoloTracker(Settings(model=str(weights), device=device)).device == expected


@pytest.mark.parametrize(('field', 'value'), [
    ('conf', 0), ('conf', 1.1), ('conf', 'bad'), ('iou', 0), ('iou', float('nan')),
])
def test_constructor_rejects_invalid_detection_thresholds(monkeypatch, tmp_path, field, value):
    patch_constructor_dependencies(monkeypatch)
    weights = tmp_path / 'detector.pt'
    weights.touch()
    with pytest.raises(ValueError, match='threshold'):
        YoloTracker(Settings(model=str(weights), device='cpu', **{field: value}))


@pytest.mark.parametrize(('device', 'cuda', 'count', 'message'), [
    ('0', False, 0, 'CUDA is unavailable'), ('2', True, 1, 'is unavailable'),
    ('cuda:abc', True, 1, 'Invalid device'),
])
def test_constructor_rejects_invalid_or_unavailable_device(monkeypatch, tmp_path, device, cuda, count, message):
    loaded, _ = patch_constructor_dependencies(monkeypatch, cuda=cuda, device_count=count)
    weights = tmp_path / 'detector.pt'
    weights.touch()
    with pytest.raises(ValueError, match=message):
        YoloTracker(Settings(model=str(weights), device=device))
    assert loaded == []


def test_filtered_detections_are_passed_to_real_bytetrack_and_contract_is_stable():
    tracker = make_tracker([
        [
            [10, 10, 110, 210, 0.95, 0],  # higher confidence enclosing box
            [12, 12, 108, 208, 0.80, 0],  # duplicate
            [180, 15, 250, 205, 0.75, 0],  # separate person
        ],
        [[11, 10, 111, 210, 0.93, 0], [181, 15, 251, 205, 0.77, 0]],
        [],
        [[12, 10, 112, 210, 0.92, 0], [182, 15, 252, 205, 0.76, 0]],
    ])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    first = tracker(frame)
    second = tracker(frame)
    empty = tracker(frame)
    reappeared = tracker(frame)

    assert len(tracker.tracker.inputs[0]) == 2
    assert tracker.tracker.inputs[0][:, 4].tolist() == pytest.approx([0.95, 0.75])
    assert tracker.get_filter_statistics() == {
        'raw_detections': 7, 'kept_detections': 6, 'removed_detections': 1,
    }
    assert len(first) == 2 and len(second) == 2 and empty == [] and len(reappeared) == 2
    assert all(set(row) == {'id', 'box', 'conf'} for row in first + second + reappeared)
    assert all(len(row['box']) == 4 and row['conf'] > 0 for row in first + second + reappeared)
    assert [row['id'] for row in first] == [row['id'] for row in second]
    assert [row['id'] for row in first] == [row['id'] for row in reappeared]
    assert tracker.model.kwargs[0]['classes'] == [0]
    assert tracker.model.kwargs[0]['iou'] == 0.7


def test_empty_and_separate_boxes_survive_filtering():
    tracker = make_tracker([[]])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    assert tracker(frame) == []
    separate = [
        {'box': [0, 0, 40, 60], 'confidence': .9, 'class_id': 0},
        {'box': [41, 0, 63, 60], 'confidence': .8, 'class_id': 0},
    ]
    kept, removed = tracker._filter_duplicates(separate)
    assert len(kept) == 2 and removed == []


def test_nested_duplicate_is_removed_when_higher_confidence_box_is_smaller():
    tracker = make_tracker([[]])
    detections = [
        {'box': [20, 20, 110, 210], 'confidence': .95, 'class_id': 0},
        {'box': [0, 0, 130, 220], 'confidence': .70, 'class_id': 0},
    ]
    kept, removed = tracker._filter_duplicates(detections)
    assert len(kept) == 1 and kept[0]['confidence'] == .95
    assert len(removed) == 1 and removed[0]['confidence'] == .70


def test_filter_class_consistency_partial_overlap_and_degenerate_safety():
    tracker = make_tracker([[]])
    same_geometry_different_class = [
        {'box': [10, 10, 100, 200], 'confidence': .9, 'class_id': 0},
        {'box': [10, 10, 100, 200], 'confidence': .8, 'class_id': 1},
    ]
    kept, removed = tracker._filter_duplicates(same_geometry_different_class)
    assert len(kept) == 2 and not removed

    partial_and_nearby = [
        {'box': [0, 0, 50, 100], 'confidence': .9, 'class_id': 0},
        {'box': [35, 0, 85, 100], 'confidence': .8, 'class_id': 0},
    ]
    kept, removed = tracker._filter_duplicates(partial_and_nearby)
    assert len(kept) == 2 and not removed

    with_degenerate = [
        {'box': [10, 10, 100, 200], 'confidence': .9, 'class_id': 0},
        {'box': [20, 20, 20, 200], 'confidence': .99, 'class_id': 0},
    ]
    kept, removed = tracker._filter_duplicates(with_degenerate)
    assert any(item['box'] == [10, 10, 100, 200] for item in kept)
    assert not removed


def test_multiple_duplicate_order_independence_and_confidence_winner():
    tracker = make_tracker([[]])
    detections = [
        {'box': [10, 10, 110, 210], 'confidence': .70, 'class_id': 0},
        {'box': [11, 10, 111, 210], 'confidence': .95, 'class_id': 0},
        {'box': [9, 10, 109, 210], 'confidence': .82, 'class_id': 0},
    ]
    kept_a, removed_a = tracker._filter_duplicates(detections)
    kept_b, removed_b = tracker._filter_duplicates(list(reversed(detections)))
    assert len(kept_a) == 1 and kept_a[0]['confidence'] == .95
    assert sorted(item['confidence'] for item in removed_a) == [.70, .82]
    assert [item['confidence'] for item in kept_a] == [item['confidence'] for item in kept_b]
    assert sorted(item['confidence'] for item in removed_b) == [.70, .82]


def test_invalid_frame_is_rejected():
    tracker = make_tracker([])
    with pytest.raises(ValueError, match='valid NumPy array'):
        tracker(None)


def test_tracker_instances_have_independent_bytetrack_state():
    one = make_tracker([[[10, 10, 80, 150, 0.9, 0]]])
    two = make_tracker([[[10, 10, 80, 150, 0.9, 0]]])
    assert one.tracker is not two.tracker
    assert one.tracker.tracker is not two.tracker.tracker


def test_tracker_clips_boxes_to_frame_boundaries():
    tracker = make_tracker([[[-10, -5, 500, 300, 0.9, 0]]])
    detections = tracker(np.zeros((100, 120, 3), dtype=np.uint8))
    assert len(detections) == 1
    x1, y1, x2, y2 = detections[0]['box']
    assert 0 <= x1 < x2 <= 120
    assert 0 <= y1 < y2 <= 100


def test_inference_and_tracking_failures_have_separate_metrics():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    inference_failure = make_tracker([])

    class FailingPredictor:
        def predict(self, **_kwargs):
            raise RuntimeError('synthetic inference failure')

    inference_failure.model = FailingPredictor()
    with pytest.raises(RuntimeError, match='synthetic inference'):
        inference_failure(frame)
    stats = inference_failure.get_performance_statistics()
    assert stats['inference_calls'] == 1 and stats['inference_failures'] == 1
    assert stats['inference_successes'] == 0 and stats['inference_fps'] == 0
    assert stats['tracking_calls'] == 0 and stats['tracking_failures'] == 0
    assert stats['inference_seconds_total'] >= 0

    tracking_failure = make_tracker([[[10, 10, 80, 90, 0.9, 0]]])

    def fail_update(_boxes, _frame):
        raise RuntimeError('synthetic tracking failure')

    tracking_failure.tracker.update = fail_update
    with pytest.raises(RuntimeError, match='synthetic tracking'):
        tracking_failure(frame)
    stats = tracking_failure.get_performance_statistics()
    assert stats['inference_calls'] == 1 and stats['inference_successes'] == 1
    assert stats['inference_failures'] == 0
    assert stats['tracking_calls'] == 1 and stats['tracking_failures'] == 1
    assert stats['tracking_updates'] == 0 and stats['tracking_update_failures'] == 1
    assert stats['raw_detections'] == 1 and stats['kept_detections'] == 1
    assert stats['removed_detections'] == 0
    assert stats['inference_fps'] > 0


def test_inference_failure_can_advance_real_bytetrack_with_empty_boxes():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    tracker = make_tracker([])

    class FailingPredictor:
        def predict(self, **_kwargs):
            raise RuntimeError('synthetic inference failure')

    tracker.model = FailingPredictor()
    with pytest.raises(RuntimeError, match='synthetic inference'):
        tracker(frame)
    assert tracker.last_failure_stage == 'inference'

    tracker.recover_after_inference_failure(frame)
    assert tracker.tracker.tracker.frame_id == 1
    stats = tracker.get_performance_statistics()
    assert stats['inference_failures'] == 1
    assert stats['tracking_calls'] == 1
    assert stats['tracking_updates'] == 1
    assert stats['tracking_failures'] == 0

    tracker.model = SyntheticPredictor([
        [[10, 10, 80, 90, 0.9, 0]],
        [[11, 10, 81, 90, 0.9, 0]],
    ])
    assert tracker(frame) == []  # ByteTrack needs its normal activation frame.
    assert tracker(frame)
    assert tracker.get_performance_statistics()['tracking_updates'] == 3


def test_real_bytetrack_expires_lost_id_after_configured_buffer():
    detection = [[10, 10, 80, 90, 0.9, 0]]
    tracker = make_tracker([detection] + [[] for _ in range(91)] + [detection, detection])
    frame = np.zeros((100, 120, 3), dtype=np.uint8)

    first = tracker(frame)
    assert len(first) == 1
    for _ in range(91):
        assert tracker(frame) == []
    assert tracker(frame) == []  # New tracks are unconfirmed until a second match.
    returned = tracker(frame)

    assert len(returned) == 1
    assert returned[0]['id'] != first[0]['id']


@pytest.mark.parametrize('missing_updates', [30, 90])
def test_real_bytetrack_preserves_id_after_temporary_occlusion(missing_updates):
    detection = [[10, 10, 80, 150, 0.9, 0]]
    tracker = make_tracker(
        [detection, detection]
        + [[] for _ in range(missing_updates)]
        + [detection, detection]
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    first = tracker(frame)
    assert len(first) == 1
    assert tracker(frame)[0]['id'] == first[0]['id']
    for _ in range(missing_updates):
        assert tracker(frame) == []

    recovered = tracker(frame)
    assert len(recovered) == 1
    assert recovered[0]['id'] == first[0]['id']
    assert tracker(frame)[0]['id'] == first[0]['id']


def test_real_bytetrack_keeps_two_separate_tracks_distinct():
    people = [
        [10, 10, 70, 150, 0.9, 0],
        [180, 10, 240, 150, 0.9, 0],
    ]
    tracker = make_tracker([people, people, people])
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    first = tracker(frame)
    second = tracker(frame)
    third = tracker(frame)

    assert len(first) == len(second) == len(third) == 2
    first_by_position = sorted(first, key=lambda item: item['box'][0])
    second_by_position = sorted(second, key=lambda item: item['box'][0])
    third_by_position = sorted(third, key=lambda item: item['box'][0])
    first_ids = [item['id'] for item in first_by_position]
    assert first_ids[0] != first_ids[1]
    assert [item['id'] for item in second_by_position] == first_ids
    assert [item['id'] for item in third_by_position] == first_ids
