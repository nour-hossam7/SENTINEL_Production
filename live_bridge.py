"""SENTINEL v1 local live-camera bridge (prototype, not hardened surveillance VMS).

Reads RTSP/HTTP/file inputs, runs independent per-camera trackers, periodically
computes conservative cross-camera candidate links, and publishes local status.
Never stores embeddings or camera credentials in results. No public web server.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Callable

import cv2

from citic_core import Settings, YoloTracker, ReIDOnnx, ResNet18Features, hsv_feature, summarize_tracklets, link_tracks
from site_security import load_site, room_events, predict_next_cameras


def read_config(path):
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding='utf8'))
    if payload.get('version') != 1 or not isinstance(payload.get('sources'), list) or not payload['sources']:
        raise ValueError('Live config must have version 1 and nonempty sources list.')
    names = [s.get('name') for s in payload['sources']]
    if any(not isinstance(n,str) or not n.replace('_','').isalnum() for n in names) or len(set(names)) != len(names):
        raise ValueError('Camera names must be distinct letters/digits/underscores.')
    for item in payload['sources']:
        if ('env_var' in item) == ('path' in item):
            raise ValueError(f"{item['name']}: configure exactly one of env_var or path.")
        if 'env_var' in item and not str(item['env_var']).isidentifier():
            raise ValueError('env_var must be a valid environment variable name.')
    site = payload.get('site_config_path')
    if site:
        payload['site_config_path'] = str((path.parent / site).resolve())
        load_site(payload['site_config_path'], names)
    return payload


def _source_value(source):
    if 'env_var' in source:
        val = os.getenv(source['env_var'])
        if not val:
            raise ValueError(f"Missing camera URL environment variable: {source['env_var']}")
        if not val.startswith(('rtsp://','rtsps://','http://','https://')):
            raise ValueError('Camera URLs must use RTSP or HTTP(S).')
        return val
    value = str(source['path'])
    if not Path(value).exists():
        raise FileNotFoundError(f'Local camera video not found: {value}')
    return value


def _connect(value):
    capture = cv2.VideoCapture(value)
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def _atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def run_bridge(config_path, max_frames: int = 0, tracker_factory: Callable | None = None, output_dir=None):
    conf = read_config(config_path)
    opts = conf.get('analysis',{})
    cfg = Settings(**{k:v for k,v in opts.items() if k in Settings.__dataclass_fields__})
    cfg.site_config_path = conf.get('site_config_path')
    site=load_site(cfg.site_config_path,[x['name'] for x in conf['sources']]) if cfg.site_config_path else None
    if cfg.appearance_backend == 'onnx':
        if not cfg.reid_onnx:raise ValueError('Set analysis.reid_onnx for ONNX mode')
        extractor = ReIDOnnx(cfg.reid_onnx)
    elif cfg.appearance_backend == 'resnet18':
        extractor = ResNet18Features(cfg.device)
    elif cfg.appearance_backend == 'hsv':
        extractor = None
    else:
        raise ValueError('Unknown appearance backend')
    out = Path(output_dir or conf.get('output_dir','live_output')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    save_preview = bool(conf.get('save_previews', False))
    if save_preview:(out/'previews').mkdir(exist_ok=True)
    db = sqlite3.connect(str(out/'events.sqlite3'))
    db.execute('CREATE TABLE IF NOT EXISTS event_log (key TEXT PRIMARY KEY, event_type TEXT NOT NULL, timestamp REAL, camera TEXT, details_json TEXT NOT NULL)')
    db.commit()
    streams = {}
    trackers = {}
    for source in conf['sources']:
        name = source['name']
        streams[name] = {'cap':None,'uri':_source_value(source),'epoch':0,'frames':0,'errors':0,
                         'status':'connecting','last_seen':None,'next_retry':0.,'ended':False}
        # Separate YOLO() instances are required: persist=True shares tracker state otherwise.
        trackers[name] = tracker_factory(name,cfg) if tracker_factory else YoloTracker(cfg)
    observations = []
    last_report = 0
    count = 0
    emitted=set()
    run_id=f'run-{time.time_ns()}'
    report_every=max(1,int(conf.get('report_every_frames',20)))
    max_observations=max(100,int(conf.get('max_observations',10000)))
    retry_seconds=max(0.25,float(conf.get('retry_seconds',3.0)))
    try:
        while max_frames <= 0 or count < max_frames:
            processed_any=False
            active=0
            for cam,state in streams.items():
                if state['ended']:continue
                if state['cap'] is None:
                    if time.monotonic() < state['next_retry']:continue
                    cap=_connect(state['uri'])
                    if cap is None:
                        state['status']='offline';state['errors']+=1
                        state['next_retry']=time.monotonic()+retry_seconds
                        continue
                    state['cap']=cap;state['epoch']+=1;state['status']='online'
                    state['frame_idx']=0
                    fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.)
                    state['fps']=fps if fps>0 else 25.
                    state['is_file']=Path(state['uri']).is_file()
                    state['epoch_start']=time.time()
                    # YOLO ByteTrack tracker state must restart after reconnect; new instance.
                    if state['epoch']>1:
                        trackers[cam]=tracker_factory(cam,cfg) if tracker_factory else YoloTracker(cfg)
                cap=state['cap'];ok,frame=cap.read()
                if not ok:
                    cap.release();state['cap']=None
                    if state['is_file']:
                        state['status']='finished';state['ended']=True
                    else:
                        state['status']='offline';state['errors']+=1
                        state['next_retry']=time.monotonic()+retry_seconds
                    continue
                state['frame_idx']+=1
                if (state['frame_idx']-1)%max(1,cfg.stride):continue
                processed_any=True;active+=1;count+=1;state['frames']+=1
                now = (state['epoch_start']+(state['frame_idx']-1)/state['fps']) if state['is_file'] else time.time()
                state['last_seen']=now
                detections=trackers[cam](frame)
                h,w=frame.shape[:2]
                for d in detections:
                    x1,y1,x2,y2=(int(x) for x in d['box'])
                    x1,x2=max(0,x1),min(w,x2);y1,y2=max(0,y1),min(h,y2)
                    if x2-x1<12 or y2-y1<24:continue
                    feat=extractor(frame,[x1,y1,x2,y2]) if extractor else hsv_feature(frame,[x1,y1,x2,y2])
                    key=f"{cam}:E{state['epoch']}:L{int(d['id'])}"
                    observations.append({'key':key,'camera':cam,'local_id':int(d['id']),
                        'frame':state['frame_idx'],'time':now,'conf':float(d.get('conf',1)),
                        'feature':feat,'world':None,'box':[x1,y1,x2,y2]})
                    if save_preview:
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(42,215,85),2)
                        cv2.putText(frame,f"Local L{d['id']}",(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                if save_preview:
                    preview=out/'previews'/f'{cam}.jpg';temp=preview.with_suffix('.tmp.jpg')
                    cv2.imwrite(str(temp),frame,[cv2.IMWRITE_JPEG_QUALITY,75]);temp.replace(preview)
                if count>=max_frames>0:break
            if len(observations)>max_observations:
                # Only a rolling window. IDs may change in snapshots; labels are provisional.
                observations=observations[-max_observations:]
            if count-last_report>=report_every or (count>0 and not active):
                last_report=count
                copy=[dict(o) for o in observations]
                tracks=summarize_tracklets(copy,cfg.min_track_samples,cfg.max_track_idle_sec)
                mapping,candidates=link_tracks(tracks,cfg)
                for t in tracks:t['global_id']=mapping.get(t['key'],'unmatched')
                events=room_events(tracks,candidates,site)
                predictions=predict_next_cameras(tracks,site)
                for ev in events:
                    k=f"{run_id}:{ev['type']}:{ev['track']}:{ev['room_from']}:{ev['room_to']}"
                    if k not in emitted:
                        db.execute('INSERT OR IGNORE INTO event_log VALUES (?,?,?,?,?)',
                           (k,ev['type'],ev['time'],ev['camera'],json.dumps(ev,ensure_ascii=False)))
                        emitted.add(k)
                db.commit()
                # No embeddings, passwords or camera URLs are written to disk.
                _atomic_json(out/'bridge_status.json',{
                    'version':1,'run_id':run_id,'updated_unix':time.time(),'processed_frames':count,
                    'cameras':{cam:{k:v for k,v in s.items() if k in
                        ('status','frames','errors','last_seen','epoch')} for cam,s in streams.items()},
                    'global_ids_provisional':True,'tracklets':len(tracks),
                    'linked_pairs':sum(c['status']=='linked' for c in candidates),
                    'recent_events':events[-50:],'possible_next_cameras':predictions[-100:],
                    'limitations':['Rolling-window global IDs can change; do not use for access decisions.',
                                   'RTSP sources need synchronized clocks and validated camera topology.',
                                   'No identity verification or production cybersecurity hardening.']})
            if all(s['ended'] for s in streams.values()):break
            if not processed_any:
                time.sleep(.1)
    except KeyboardInterrupt:
        pass
    finally:
        if count>0 and last_report!=count:
            # Even a short --max-frames smoke test produces a final state file.
            _atomic_json(out/'bridge_status.json', {
                'version':1,'run_id':run_id,'updated_unix':time.time(),
                'processed_frames':count,
                'cameras':{cam:{k:v for k,v in state.items() if k in ('status','frames','errors','last_seen','epoch')}
                           for cam,state in streams.items()},
                'global_ids_provisional':True,
                'note':'Stopped before the next analytics update; inspect event DB for previous published events.'})
        for s in streams.values():
            if s['cap'] is not None:s['cap'].release()
        db.close()
    return out


def main():
    parser=argparse.ArgumentParser(description='SENTINEL v1 local camera bridge')
    parser.add_argument('--config',required=True,help='JSON sources and site config')
    parser.add_argument('--max-frames',type=int,default=0,help='Dev/test cap; 0=run continuously')
    parser.add_argument('--output-dir',default=None)
    args=parser.parse_args()
    destination=run_bridge(args.config,args.max_frames,output_dir=args.output_dir)
    print('Local camera run finished. See:',destination)


if __name__=='__main__':main()
