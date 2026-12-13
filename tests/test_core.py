import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import citic_core

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from citic_core import (Settings, discover_dataset, inspect_dataset, read_gt, feature_similarity,
                        summarize_tracklets, link_tracks, run_analysis, load_run, zip_run)


def test_gt_world_coordinates(tmp_path):
    path=tmp_path/'capture1_gt.mot.txt'
    path.write_text('1,7,-1,-1,-1,-1,-1,27.5,12.0,0\n26,7,-1,-1,-1,-1,-1,28.5,12.3,0\n')
    rows=read_gt(path)
    assert len(rows)==2
    assert rows[0]['person_id']==7
    assert rows[0]['x']==27.5
    assert rows[1]['time']==1.0
    with pytest.raises(ValueError):
        path.write_text('1,2,3\n');read_gt(path)


def test_only_real_video_dataset(tmp_path):
    source=tmp_path/'github-only';source.mkdir()
    (source/'capture1_gt.mot.txt').write_text('')
    with pytest.raises(ValueError,match='GitHub'):discover_dataset(source)


def test_temporal_links_and_conflicts():
    f=[1.]+[0.]*127
    g=[0.]*127+[1.]
    def t(key,cam,start,end,feature=f):
        return {'key':key,'camera':cam,'start':start,'end':end,'start_feature':feature,
                'end_feature':feature,'samples':8,'local_id':1,'mean_conf':.9,'start_world':None,'end_world':None}
    cfg=Settings(max_gap_sec=15,match_appearance_min=.6,match_score_min=.6, allowed_edges=[['A','B'],['B','C']])
    mapping,candidates=link_tracks([t('A:L1','A',0,3),t('B:L1','B',5,8),t('C:L1','C',10,13)],cfg)
    assert len(set(mapping.values()))==1
    assert any(r['status']=='linked' for r in candidates)
    mapping,candidates=link_tracks([t('A:L1','A',0,3),t('B:L1','B',5,8,g)],cfg)
    assert len(set(mapping.values()))==2
    # explicit topology gate
    cfg.allowed_edges=[['A','C']]
    mapping,candidates=link_tracks([t('A:L1','A',0,3),t('B:L1','B',5,8)],cfg)
    assert not candidates


def _video(path, color=(20,130,180), frames=36):
    out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),12.,(128,96))
    if not out.isOpened():pytest.skip('OpenCV MP4 codec missing')
    for frame in range(frames):
        img=np.zeros((96,128,3),np.uint8)
        cv2.rectangle(img,(25+frame%9,20),(60+frame%9,85),color,-1)
        out.write(img)
    out.release()


def test_full_pipeline_with_mock_tracker(tmp_path):
    root=tmp_path/'outer'/'repo';root.mkdir(parents=True)
    cap=root/'capture1';cap.mkdir()
    for camera in ('HallWide','PF','PC'):_video(cap/f'{camera}.mp4')
    (root/'capture1_gt.mot.txt').write_text('1,1,-1,-1,-1,-1,-1,5.5,2.5,0\n')
    assert discover_dataset(tmp_path)==root.resolve()
    catalog=inspect_dataset(tmp_path)
    assert set(catalog['captures']['capture1']['videos'])=={'HallWide','PF','PC'}
    def fake(cam,cfg):
        def detect(frame):
            return [{'id':1,'box':[25,18,65,90],'conf':.85}]
        return detect
    settings=Settings(start_sec=0,duration_sec=3,stride=3,crowd_threshold=1,
                      crowd_cooldown_sec=1.0,match_appearance_min=.5,match_score_min=.55,
                      zones=[{'name':'Rect','camera':'HallWide','xyxy':[.0,.0,1.,1.],'dwell_sec':.4}])
    run=run_analysis(tmp_path,'capture1',['HallWide','PF','PC'],settings,tmp_path/'runs',tracker_factory=fake)
    info=load_run(run)
    assert len(info['tracklets'])==3
    assert len(info['observations'])==36
    assert len(info['summary']['camera_stats'])==3
    assert len(info['events'])>=2
    assert any(e['type']=='zone_dwell' for e in info['events'])
    assert info['summary']['statistics']['global_tracks']>=1
    assert (run/'videos'/'HallWide.mp4').exists()
    assert (run/'candidates.csv').exists()
    assert (run/'observations.json').exists()
    assert zip_run(run).startswith(b'PK')
    assert b'PK'==zip_run(run,include_videos=True)[:2]
    assert 'feature' not in json.loads((run/'observations.json').read_text())[0]


def test_run_analysis_shares_detector_model_but_keeps_trackers_independent(tmp_path, monkeypatch):
    root=tmp_path/'dataset';capture=root/'capture1';capture.mkdir(parents=True)
    _video(capture/'HallWide.mp4',frames=12)
    _video(capture/'PF.mp4',color=(40,90,200),frames=12)
    created=[]

    class FakeYoloTracker:
        detector_loads=0

        def __init__(self,_cfg,shared_model=None):
            if shared_model is None:
                type(self).detector_loads+=1
                shared_model=object()
            self.model=shared_model
            self.tracker=object()
            created.append(self)

        def __call__(self,_frame):
            return []

    monkeypatch.setattr(citic_core,'YoloTracker',FakeYoloTracker)
    run_analysis(
        root,'capture1',['HallWide','PF'],
        Settings(start_sec=0,duration_sec=1,stride=1,appearance_backend='hsv'),
        tmp_path/'runs',
    )

    assert FakeYoloTracker.detector_loads==1
    assert len(created)==2
    assert created[0].model is created[1].model
    assert created[0].tracker is not created[1].tracker


def test_ambiguity_rejected():
    f=[1.]+[0.]*127
    def t(k,c,s,e):
        return {'key':k,'camera':c,'start':s,'end':e,'start_feature':f,'end_feature':f,
                'start_world':None,'end_world':None}
    cfg=Settings(match_appearance_min=.5,match_score_min=.5,ambiguity_margin=.08)
    _,rows=link_tracks([t('a','A',0,3),t('b','B',4,7),t('c','B',4.1,7)],cfg)
    assert any(r['status']=='ambiguous' for r in rows)
