from pathlib import Path
import json
import sys
import cv2
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from citic_core import Settings, link_tracks, summarize_tracklets, run_analysis, load_run
from site_security import load_site, room_events
from live_bridge import run_bridge, read_config

FEAT=[1.]+[0.]*127

def t(key, cam, start, end, feature=FEAT):
    return {'key':key,'camera':cam,'local_id':1,'start':start,'end':end,
            'start_feature':feature,'end_feature':feature,'start_world':None,'end_world':None}


def site_json(tmp_path, transitions=None):
    conf={'version':1,'rooms':{'Entry':{'restricted':False},'Vault':{'restricted':True}},
          'cameras':{'A':{'room':'Entry'},'B':{'room':'Vault'},'C':{'room':'Entry'}},
          'transitions': transitions if transitions is not None else [
              {'from':'A','to':'B','min_seconds':2,'max_seconds':8},
              {'from':'B','to':'C','min_seconds':2,'max_seconds':8}]}
    path=tmp_path/'site.json';path.write_text(json.dumps(conf),encoding='utf8')
    return path


def test_simultaneous_in_different_rooms_is_not_matched(tmp_path):
    site=site_json(tmp_path)
    cfg=Settings(match_score_min=.5,match_appearance_min=.5,site_config_path=str(site))
    mapping,candidates=link_tracks([t('a','A',0,10),t('b','B',5,12)],cfg)
    assert mapping['a']!=mapping['b'] and not candidates


def test_transition_min_max_and_restricted_event(tmp_path):
    site=site_json(tmp_path)
    cfg=Settings(match_score_min=.5,match_appearance_min=.5,site_config_path=str(site))
    mapping,candidates=link_tracks([t('a','A',0,3),t('b','B',5,8)],cfg)
    assert mapping['a']==mapping['b']
    ts=[t('a','A',0,3),t('b','B',5,8)]
    for x in ts:x['global_id']=mapping[x['key']]
    events=room_events(ts,candidates,load_site(site,['A','B']))
    assert len(events)==1
    assert events[0]['type']=='restricted_room_transition'
    assert events[0]['identity_verified'] is False
    assert 'operator verification' in events[0]['description']
    mapping,candidates=link_tracks([t('a','A',0,3),t('b','B',3.5,8)],cfg)
    assert mapping['a']!=mapping['b']


def test_ambiguous_candidate_snapshot_no_favored_last_one():
    cfg=Settings(match_score_min=.5,match_appearance_min=.5,ambiguity_margin=.06)
    tracks=[t('a','A',0,2), t('b','B',4,5), t('c','B',4.1,5.1), t('d','B',4.2,5.2)]
    m,rows=link_tracks(tracks,cfg)
    assert all(x['status']=='ambiguous' for x in rows if x['source']=='a')
    assert len(set(m.values()))==4


def test_tracklet_split_after_gap():
    observations=[{'key':'A:L1','camera':'A','local_id':1,'time':sec,'frame':int(sec*10),
                   'conf':.9,'feature':FEAT,'world':None} for sec in [0,1,2,30,31,32]]
    tracks=summarize_tracklets(observations,min_samples=2,max_idle_seconds=3)
    assert len(tracks)==2
    assert tracks[0]['key']=='A:L1:S1' and tracks[1]['key']=='A:L1:S2'
    assert observations[0]['key']=='A:L1:S1' and observations[-1]['key']=='A:L1:S2'
    assert tracks[0]['end']==2 and tracks[1]['start']==30


def test_strict_site_validation(tmp_path):
    path=site_json(tmp_path,[{'from':'A','to':'B','min_seconds':12,'max_seconds':2}])
    with pytest.raises(ValueError,match='Invalid transition'):load_site(path,['A'])
    path=site_json(tmp_path)
    with pytest.raises(ValueError,match='not configured'):load_site(path,['Z'])


def test_live_bridge_local_files_mock(tmp_path):
    # A transport smoke test, NOT a person identity/YOLO accuracy assessment.
    root=tmp_path/'vids';root.mkdir()
    def video(path):
        out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(80,96))
        if not out.isOpened():pytest.skip('OpenCV mp4 writer missing')
        for _ in range(15):
            f=np.zeros((96,80,3),dtype=np.uint8)
            cv2.rectangle(f,(14,12),(45,90),(50,180,120),-1);out.write(f)
        out.release()
    for n in ('A','B'):video(root/f'{n}.mp4')
    site=site_json(tmp_path,[{'from':'A','to':'B','min_seconds':0,'max_seconds':10}])
    cfg_path=tmp_path/'sources.json'
    cfg_path.write_text(json.dumps({'version':1,'sources':[{'name':n,'path':str(root/f'{n}.mp4')} for n in ('A','B')],
       'site_config_path':site.name,'analysis':{'stride':1,'min_track_samples':2},'report_every_frames':2,
       'save_previews':False}),encoding='utf8')
    def mock(cam,cfg):
        return lambda f:[{'id':1,'box':[14,12,45,90],'conf':.8}]
    dst=run_bridge(cfg_path,max_frames=18,tracker_factory=mock,output_dir=tmp_path/'live')
    status=json.loads((dst/'bridge_status.json').read_text(encoding='utf8'))
    assert status['processed_frames']>=18
    assert len(status['cameras'])==2
    assert (dst/'events.sqlite3').exists()
    assert 'rtsp://' not in json.dumps(status)
    assert status['global_ids_provisional']


def test_config_never_leaks_creds(tmp_path, monkeypatch):
    cfg=tmp_path/'live.json';cfg.write_text(json.dumps({'version':1,'sources':[{'name':'A','env_var':'CAMERA_URL'}]}))
    monkeypatch.setenv('CAMERA_URL','rtsp://user:password@localhost:554/stream')
    assert read_config(cfg)['sources'][0]['env_var']=='CAMERA_URL'


def test_offline_end_to_end_room_event_with_mock(tmp_path):
    # Tests the full CSV/JSON/export path, not model accuracy.
    root=tmp_path/'dataset';folder=root/'capture_custom';folder.mkdir(parents=True)
    for cam in ('A','B'):
        out=cv2.VideoWriter(str(folder/f'{cam}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(128,96))
        if not out.isOpened():pytest.skip('OpenCV MP4 writer missing')
        for _ in range(30):
            frame=np.zeros((96,128,3),dtype=np.uint8)
            cv2.rectangle(frame,(25,12),(75,88),(45,130,160),-1)
            out.write(frame)
        out.release()
    site=site_json(tmp_path,[{'from':'A','to':'B','min_seconds':0.5,'max_seconds':4.0}, {'from':'B','to':'A','min_seconds':0.5,'max_seconds':4.0}])
    def fake(cam,cfg):
        calls=[0]
        def detector(frame):
            calls[0]+=1
            show = calls[0] <= 6 if cam=='A' else 14 <= calls[0] <= 21
            return [{'id':1,'box':[25,12,75,88],'conf':.92}] if show else []
        return detector
    cfg=Settings(stride=1,duration_sec=3.0,min_track_samples=3,
                 match_score_min=.5,match_appearance_min=.5,site_config_path=str(site))
    out=run_analysis(root,'capture_custom',['A','B'],cfg,tmp_path/'runs',tracker_factory=fake)
    result=load_run(out)
    assert any(c['status']=='linked' for c in result['candidates'])
    alerts=[ev for ev in result['events'] if ev['type']=='restricted_room_transition']
    assert len(alerts)==1 and alerts[0]['room_from']=='Entry' and alerts[0]['room_to']=='Vault'
    assert alerts[0]['identity_verified'] is False
    assert len(result['predictions'])>=1
    assert (out/'multi_camera_monitor.mp4').exists()
    assert (out/'events.csv').exists() and (out/'predictions.csv').exists()
