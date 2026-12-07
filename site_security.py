"""Site-specific, explainable security logic for SENTINEL v1.

Site topology is never inferred from visual appearance. All alerts are provisional
observations for operator review, not identity verification or access decisions.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import math


@dataclass(frozen=True)
class Transition:
    source: str
    target: str
    min_seconds: float = 0.0
    max_seconds: float = 25.0
    overlapping_views: bool = False


def load_site(path: str | Path | None, cameras: list[str] | None = None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    site = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(site, dict) or site.get('version') != 1:
        raise ValueError('Site configuration requires JSON object with version=1.')
    camera_map = site.get('cameras', {})
    rooms = site.get('rooms', {})
    transitions = site.get('transitions', [])
    if not isinstance(camera_map, dict) or not isinstance(rooms, dict) or not isinstance(transitions, list):
        raise ValueError('Site configuration: cameras/rooms must be objects and transitions an array.')
    for camera, meta in camera_map.items():
        if not isinstance(meta, dict) or not isinstance(meta.get('room'), str) or meta['room'] not in rooms:
            raise ValueError(f'{camera}: room must refer to a configured room.')
    for room, meta in rooms.items():
        if not isinstance(meta, dict) or not isinstance(meta.get('restricted', False), bool):
            raise ValueError(f'{room}: restricted must be true/false.')
    seen = set()
    for row in transitions:
        if not isinstance(row, dict) or row.get('from') not in camera_map or row.get('to') not in camera_map:
            raise ValueError('Transition endpoint must be a configured camera.')
        pair = (row['from'], row['to'])
        if pair in seen or pair[0] == pair[1]:
            raise ValueError(f'Duplicate or self transition: {pair}')
        seen.add(pair)
        mn = float(row.get('min_seconds', 0))
        mx = float(row.get('max_seconds', 25))
        if not (math.isfinite(mn) and math.isfinite(mx) and 0 <= mn <= mx):
            raise ValueError(f'Invalid transition seconds: {pair}')
        if not isinstance(row.get('overlapping_views', False), bool):
            raise ValueError('overlapping_views must be a boolean.')
    if cameras:
        missing = [c for c in cameras if c not in camera_map]
        if missing:
            raise ValueError(f'Cameras not configured in site file: {missing}')
    return site


def transitions_for(site: dict | None) -> dict:
    return {(r['from'], r['to']): Transition(r['from'], r['to'],
            float(r.get('min_seconds', 0.0)), float(r.get('max_seconds', 25.0)),
            bool(r.get('overlapping_views', False))) for r in site.get('transitions', [])} if site else {}


def room_events(tracklets: list[dict], candidates: list[dict], site: dict | None) -> list[dict]:
    """Explainable, review-only room transitions from accepted cross-camera edges.

    No room-entry claim is made without an explicit camera-to-room mapping.
    """
    if not site:
        return []
    by_key = {t['key']: t for t in tracklets}
    cams = site['cameras']
    rooms = site['rooms']
    result = []
    seen = set()
    for candidate in candidates:
        if candidate['status'] != 'linked':
            continue
        a, b = by_key[candidate['source']], by_key[candidate['target']]
        ra, rb = cams[a['camera']]['room'], cams[b['camera']]['room']
        if ra == rb:
            continue
        event_key = (b['key'], ra, rb)
        if event_key in seen:
            continue
        seen.add(event_key)
        gid = b.get('global_id', 'unmatched')
        result.append({
            'type': 'restricted_room_transition' if rooms[rb].get('restricted') else 'room_transition',
            'time': b['start'], 'camera': b['camera'], 'track': b['key'], 'global_id': gid,
            'room_from': ra, 'room_to': rb,
            'description': f'Possible transition {ra} -> {rb}; operator verification required.',
            'appearance_score': candidate['appearance'], 'association_score': candidate['score'],
            'evidence': f"{a['camera']}.mp4;{b['camera']}.mp4", 'severity': 'review',
            'review_status': 'pending', 'reason': 'site_topology_and_appearance',
            'identity_verified': False,
        })
    return sorted(result, key=lambda x: (x['time'], x['camera']))


def predict_next_cameras(tracklets: list[dict], site: dict | None) -> list[dict]:
    """Non-probabilistic possible next sightings. Never generate an absence alarm.

    Prediction is a route suggestion from declared graph edges, not a learned model.
    """
    if not site:
        return []
    by_group = {}
    for t in tracklets:
        gid = t.get('global_id')
        if not gid or gid == 'unmatched':
            continue
        if gid not in by_group or t['end'] > by_group[gid]['end']:
            by_group[gid] = t
    rules = transitions_for(site)
    predictions=[]
    for gid, last in sorted(by_group.items()):
        for (src,dst),r in sorted(rules.items()):
            if src == last['camera']:
                predictions.append({'global_id':gid,'last_camera':src,
                                    'possible_next_camera':dst,
                                    'earliest_time':round(last['end']+r.min_seconds,2),
                                    'latest_time':round(last['end']+r.max_seconds,2),
                                    'type':'topology_only_unverified',
                                    'note':'Possibility only; no alert if person is not observed.'})
    return predictions
