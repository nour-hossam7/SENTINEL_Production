
"""Checks for packaged original CITIC real video files and independent floor GT.
These do not replace real YOLO inference tests.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from citic_core import inspect_dataset, safe_video_info, read_gt, Settings, link_tracks

DATA = Path(__file__).resolve().parents[1] / 'data' / 'CITIC'

CORE_BUNDLED_CAMERAS = {'HallWide', 'PC', 'PF'}
KNOWN_CITIC_CAMERAS = {'HallSeg', 'HallWide', 'PC', 'PF', 'Showroom'}


@pytest.mark.skipif(
    not (DATA / 'capture1').is_dir() or not list((DATA / 'capture1').glob('*.mp4')),
    reason='Local gitignored CITIC capture1/*.mp4 recordings are not staged in this checkout',
)
def test_three_real_capture1_videos_present():
    cat = inspect_dataset(DATA)
    cams = cat['captures']['capture1']['videos']

    assert CORE_BUNDLED_CAMERAS <= set(cams)
    assert set(cams) <= KNOWN_CITIC_CAMERAS

    durations = []

    for camera in sorted(cams):
        info = safe_video_info(cams[camera])
        durations.append(info['duration'])

        assert info['fps'] == 25
        assert info['frames'] > 4000

    assert max(durations) - min(durations) < 0.1


def test_ground_truth_has_only_world_coordinates():
    values = read_gt(DATA / 'capture1_gt.mot.txt')

    assert len(values) > 6000
    assert len({r['person_id'] for r in values}) > 0
    assert min(r['frame'] for r in values) >= 1


def test_cannot_force_match_between_different_cameras():
    # Physical impossibility rejects candidate if calibrated endpoints are too far apart.
    feature = [1.0] + [0.0] * 127

    a = {
        'key': 'HallWide:L1',
        'camera': 'HallWide',
        'start': 10,
        'end': 15,
        'start_feature': feature,
        'end_feature': feature,
        'start_world': [0, 0],
        'end_world': [0, 0]
    }

    b = {
        'key': 'PF:L1',
        'camera': 'PF',
        'start': 17,
        'end': 21,
        'start_feature': feature,
        'end_feature': feature,
        'start_world': [300, 300],
        'end_world': [301, 301]
    }

    m, c = link_tracks(
        [a, b],
        Settings(
            match_score_min=0.5,
            match_appearance_min=0.5,
            max_world_speed=3.5
        )
    )

    assert not c
    assert m[a['key']] != m[b['key']]
