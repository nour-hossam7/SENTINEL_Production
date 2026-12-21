"""SENTINEL v1 local live-camera bridge (prototype, not hardened surveillance VMS).

Reads RTSP/HTTP/file inputs, runs independent per-camera trackers, periodically
computes conservative cross-camera candidate links, and publishes local status.
Never stores embeddings or camera credentials in results. No public web server.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import queue
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable

import cv2

from citic_core import Settings, YoloTracker, ReIDOnnx, ResNet18Features, hsv_feature, summarize_tracklets, link_tracks
from multi_camera_intelligence import AggregateOccupancyRule, RuleEngine, ZoneDwellRule
from site_security import load_site, room_events, predict_next_cameras
from video_processing import CameraManager, DEFAULT_HEALTH_TTL_SECONDS
from video_processing.capture import (
    DEFAULT_MAX_TIMESTAMP_JUMP_SEC,
    VALID_CLOCK_ALIGNMENT_METHODS,
    _utc_iso,
)
from video_processing.processing import CameraProcessingWorker, FrameBudget

MAX_COVERAGE_GAPS = 200


def _append_coverage_gap(gaps, gap):
    """Retain only the newest coverage records in bridge process memory."""
    gaps.append(gap)
    if len(gaps) > MAX_COVERAGE_GAPS:
        del gaps[:-MAX_COVERAGE_GAPS]


def read_config(path):
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding='utf8'))
    if payload.get('version') != 1 or not isinstance(payload.get('sources'), list) or not payload['sources']:
        raise ValueError('Live config must have version 1 and nonempty sources list.')
    names = [s.get('name') for s in payload['sources']]
    if any(not isinstance(n,str) or not n.replace('_','').isalnum() for n in names) or len(set(names)) != len(names):
        raise ValueError('Camera names must be distinct letters/digits/underscores.')
    for item in payload['sources']:
        configured_kinds = [k for k in ('env_var', 'path', 'device_index') if k in item]
        if len(configured_kinds) != 1:
            raise ValueError(f"{item['name']}: configure exactly one of env_var, path, or device_index.")
        if 'env_var' in item and not str(item['env_var']).isidentifier():
            raise ValueError('env_var must be a valid environment variable name.')
        if 'device_index' in item:
            dev = item['device_index']
            if isinstance(dev, bool) or not isinstance(dev, int) or dev < 0:
                raise ValueError(f"{item['name']}: device_index must be a nonnegative integer.")
    ingestion = payload.setdefault('ingestion', {})
    if not isinstance(ingestion, dict):
        raise ValueError('ingestion must be a JSON object.')
    analysis = payload.setdefault('analysis', {})
    if not isinstance(analysis, dict):
        raise ValueError('analysis must be a JSON object.')
    for key in ('conf', 'iou'):
        if key in analysis:
            try:
                threshold = float(analysis[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'analysis.{key} must be a number in (0, 1].') from exc
            if not math.isfinite(threshold) or not 0 < threshold <= 1:
                raise ValueError(f'analysis.{key} must be a number in (0, 1].')
    if 'classes' in analysis and analysis['classes'] is not None:
        classes = analysis['classes']
        if (not isinstance(classes, list) or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in classes)):
            raise ValueError('analysis.classes must be a list of nonnegative class IDs or null.')
    for key in ('min_box_width', 'min_box_height'):
        if key in analysis:
            val = analysis[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f'analysis.{key} must be a positive integer.')
    queue_capacity = ingestion.get('queue_capacity', 4)
    if isinstance(queue_capacity, bool) or not isinstance(queue_capacity, int) or queue_capacity < 1:
        raise ValueError('ingestion.queue_capacity must be at least 1.')
    if ingestion.get('overflow_policy', 'drop_oldest') not in ('drop_oldest', 'drop_newest'):
        raise ValueError('ingestion.overflow_policy must be drop_oldest or drop_newest.')
    try:
        retry = float(ingestion.get('retry_interval', payload.get('retry_seconds', 3.0)))
        retry_max = float(ingestion.get('max_retry_interval', max(retry, 15.0)))
        offline_timeout = float(ingestion.get('offline_timeout', 10.0))
        health_ttl = float(ingestion.get('health_ttl_seconds', DEFAULT_HEALTH_TTL_SECONDS))
        clock_offset_ms = float(ingestion.get('clock_offset_ms', 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError('ingestion retry, clock, and health timeouts must be numeric.') from exc
    if not math.isfinite(retry) or not math.isfinite(retry_max) or retry <= 0 or retry_max < retry:
        raise ValueError('ingestion retry interval must be positive and max_retry_interval >= retry_interval.')
    if not math.isfinite(offline_timeout) or offline_timeout <= 0:
        raise ValueError('ingestion.offline_timeout must be positive.')
    if not math.isfinite(health_ttl) or health_ttl <= 0:
        raise ValueError('ingestion.health_ttl_seconds must be positive.')
    if not math.isfinite(clock_offset_ms):
        raise ValueError('ingestion.clock_offset_ms must be finite.')
    max_retry_attempts = ingestion.get('max_retry_attempts', None)
    if max_retry_attempts is not None and (
        isinstance(max_retry_attempts, bool) or not isinstance(max_retry_attempts, int) or max_retry_attempts < 1
    ):
        raise ValueError('ingestion.max_retry_attempts must be a positive integer or null.')
    max_worker_restarts = ingestion.get('max_worker_restarts', 3)
    if isinstance(max_worker_restarts, bool) or not isinstance(max_worker_restarts, int) or max_worker_restarts < 0:
        raise ValueError('ingestion.max_worker_restarts must be a nonnegative integer.')
    max_ts_jump = ingestion.get('max_timestamp_jump_sec', DEFAULT_MAX_TIMESTAMP_JUMP_SEC)
    if max_ts_jump is not None:
        try:
            max_ts_jump_val = float(max_ts_jump)
        except (TypeError, ValueError) as exc:
            raise ValueError('ingestion.max_timestamp_jump_sec must be numeric or null.') from exc
        if not math.isfinite(max_ts_jump_val) or max_ts_jump_val <= 0:
            raise ValueError('ingestion.max_timestamp_jump_sec must be positive or null.')
    clock_method = ingestion.get('clock_alignment_method', 'host_wall_clock_unverified')
    if clock_method not in VALID_CLOCK_ALIGNMENT_METHODS:
        raise ValueError(f'ingestion.clock_alignment_method must be one of {sorted(VALID_CLOCK_ALIGNMENT_METHODS)}.')
    clock_uncertainty = ingestion.get('clock_uncertainty_ms', None)
    if clock_uncertainty is not None:
        try:
            cu_val = float(clock_uncertainty)
        except (TypeError, ValueError) as exc:
            raise ValueError('ingestion.clock_uncertainty_ms must be numeric or null.') from exc
        if not math.isfinite(cu_val) or cu_val < 0:
            raise ValueError('ingestion.clock_uncertainty_ms must be nonnegative or null.')
    read_timeout = ingestion.get('read_timeout_ms', 5000)
    if isinstance(read_timeout, bool) or not isinstance(read_timeout, int) or read_timeout < 0:
        raise ValueError('ingestion.read_timeout_ms must be a nonnegative integer.')
    if not isinstance(ingestion.get('pace_file_sources', True), bool):
        raise ValueError('ingestion.pace_file_sources must be true or false.')
    site = payload.get('site_config_path')
    if site:
        payload['site_config_path'] = str((path.parent / site).resolve())
        load_site(payload['site_config_path'], names)
    return payload


def _source_value(source, config_dir=None):
    if 'device_index' in source:
        return int(source['device_index'])
    if 'env_var' in source:
        val = os.getenv(source['env_var'])
        if not val:
            raise ValueError(f"Missing camera URL environment variable: {source['env_var']}")
        if not val.startswith(('rtsp://','rtsps://','http://','https://')):
            raise ValueError('Camera URLs must use RTSP or HTTP(S).')
        return val
    value = Path(source['path']).expanduser()
    if not value.is_absolute() and config_dir is not None:
        value = Path(config_dir) / value
    if not value.exists():
        raise FileNotFoundError(f'Local camera video not found: {value}')
    return str(value.resolve())


def _connect(value):
    capture = cv2.VideoCapture(value)
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def _replace_with_retry(temp: Path, target: Path, *, attempts: int = 8, delay: float = 0.02) -> None:
    """Atomically replace target, retrying briefly on Windows reader-lock contention."""
    for attempt in range(attempts):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(delay * (attempt + 1))


def _atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    _replace_with_retry(temp, path)


def run_bridge(config_path, max_frames: int = 0, tracker_factory: Callable | None = None, output_dir=None):
    if max_frames < 0:
        raise ValueError('max_frames must be zero (continuous) or positive.')
    conf = read_config(config_path)
    opts = conf.get('analysis',{})
    cfg = Settings(**{k:v for k,v in opts.items() if k in Settings.__dataclass_fields__})
    cfg.site_config_path = conf.get('site_config_path')
    site=load_site(cfg.site_config_path,[x['name'] for x in conf['sources']]) if cfg.site_config_path else None
    if cfg.appearance_backend == 'onnx' and not cfg.reid_onnx:
        raise ValueError('Set analysis.reid_onnx for ONNX mode')
    if cfg.appearance_backend not in {'onnx', 'resnet18', 'hsv'}:
        raise ValueError('Unknown appearance backend')
    out = Path(output_dir or conf.get('output_dir','live_output')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    save_preview = bool(conf.get('save_previews', False))
    if save_preview:(out/'previews').mkdir(exist_ok=True)
    db = sqlite3.connect(str(out/'events.sqlite3'))
    db.execute('CREATE TABLE IF NOT EXISTS event_log (key TEXT PRIMARY KEY, event_type TEXT NOT NULL, timestamp REAL, camera TEXT, details_json TEXT NOT NULL)')
    db.commit()
    streams = {}
    pipelines = {}
    resolved_sources = {}
    camera_models = {}
    camera_extractors = {}
    model_init_lock = threading.Lock()

    def create_tracker(camera_id):
        if tracker_factory:
            with model_init_lock:
                return tracker_factory(camera_id, cfg)
        # A tracker is recreated per camera/epoch, but its detector model stays
        # camera-local and is reused. The lock also serializes late retries.
        with model_init_lock:
            tracker = YoloTracker(cfg, shared_model=camera_models.get(camera_id))
            camera_models.setdefault(camera_id, tracker.model)
            return tracker

    def create_extractor(camera_id):
        if cfg.appearance_backend == 'hsv':
            return None
        with model_init_lock:
            if camera_id in camera_extractors:
                return camera_extractors[camera_id]
            if cfg.appearance_backend == 'onnx':
                extractor = ReIDOnnx(cfg.reid_onnx)
            else:
                extractor = ResNet18Features(cfg.device)
            camera_extractors[camera_id] = extractor
            return extractor

    for source in conf['sources']:
        name = source['name']
        uri = _source_value(source, Path(config_path).resolve().parent)
        resolved_sources[name] = uri
        streams[name] = {
            'status': 'connecting', 'frames': 0, 'errors': 0, 'last_seen': None,
            'epoch': 0, 'processed_times': [], 'last_frame_index': None,
            'last_packet_timestamp': None, 'last_packet_monotonic': None,
            'last_media_timestamp': None,
            'queue_delay_seconds': None,
            'processing_latency_seconds': None, 'last_error': None,
            'detector_metrics': None, 'processing_worker_restarts': 0,
            'recording_locator': str(uri) if ('path' in source and isinstance(uri, str)) else None,
        }
        pipelines[name] = {
            'tracker': None, 'extractor': None, 'epoch': 0,
            'tracker_initialization_error': None,
            'extractor_initialization_error': None,
            'detector_metrics': None,
        }
        # Model-backed resources are initialized sequentially, but each camera
        # receives its own detector, tracker, and feature extractor.
        try:
            pipelines[name]['tracker'] = create_tracker(name)
        except Exception as exc:
            streams[name]['last_error'] = f"tracker initialization failed: {type(exc).__name__}"
            pipelines[name]['tracker_initialization_error'] = streams[name]['last_error']
            streams[name]['errors'] += 1
        try:
            pipelines[name]['extractor'] = create_extractor(name)
        except Exception as exc:
            streams[name]['last_error'] = f"feature extractor initialization failed: {type(exc).__name__}"
            pipelines[name]['extractor_initialization_error'] = streams[name]['last_error']
            streams[name]['errors'] += 1
    observations = []
    last_report = 0
    count = 0
    emitted=set()
    run_id=f'run-{time.time_ns()}'
    report_every=max(1,int(conf.get('report_every_frames',20)))
    max_observations=max(100,int(conf.get('max_observations',10000)))
    ingest = conf.get('ingestion', {})
    retry_seconds = float(ingest.get('retry_interval', conf.get('retry_seconds', 3.0)))
    max_worker_restarts = int(ingest.get('max_worker_restarts', 3))
    health_ttl_seconds = float(ingest.get('health_ttl_seconds', DEFAULT_HEALTH_TTL_SECONDS))
    clock_alignment_method = ingest.get('clock_alignment_method', 'host_wall_clock_unverified')
    clock_offset_ms = float(ingest.get('clock_offset_ms', 0.0))
    clock_uncertainty_ms = ingest.get('clock_uncertainty_ms', None)
    if clock_uncertainty_ms is not None:
        clock_uncertainty_ms = float(clock_uncertainty_ms)
    min_box_width = int(opts.get('min_box_width', 12))
    min_box_height = int(opts.get('min_box_height', 24))
    manager_kwargs = dict(
        queue_capacity=int(ingest.get('queue_capacity', 4)),
        overflow_policy=ingest.get('overflow_policy', 'drop_oldest'),
        retry_interval=retry_seconds,
        max_retry_interval=float(ingest.get('max_retry_interval', max(retry_seconds, 15.0))),
        offline_timeout=float(ingest.get('offline_timeout', 10.0)),
        pace_file_sources=bool(ingest.get('pace_file_sources', True)),
        read_timeout_ms=int(ingest.get('read_timeout_ms', 5000)),
        max_retry_attempts=ingest.get('max_retry_attempts', None),
        max_timestamp_jump_sec=ingest.get('max_timestamp_jump_sec', DEFAULT_MAX_TIMESTAMP_JUMP_SEC),
        clock_alignment_method=clock_alignment_method,
        clock_offset_ms=clock_offset_ms,
        clock_uncertainty_ms=clock_uncertainty_ms,
        health_ttl_seconds=health_ttl_seconds,
    )
    manager = CameraManager(resolved_sources, **manager_kwargs)
    coverage_gaps = []
    last_health_write = 0.0
    last_analytics = {
        'tracklets': 0, 'linked_pairs': 0, 'recent_events': [],
        'possible_next_cameras': [], 'observation_segments': [],
        'candidate_outcomes': {'confirmed': 0, 'uncertain': 0, 'rejected': 0},
        'rule_events': [],
    }
    worker_shutdown = None
    processing_worker_shutdown = None
    run_partial = False
    result_capacity = int(ingest.get('queue_capacity', 4))
    frame_budget = FrameBudget(max_frames)
    processors = {}
    processor_failure_handled = set()

    def health_snapshot():
        result = manager.health()
        for camera, state in streams.items():
            metrics = result[camera]
            metrics['frames'] = state['frames']  # v1 bridge_status compatibility
            metrics['errors'] = state['errors'] + metrics['failed_reads'] + metrics['failed_open_attempts']
            metrics['last_seen'] = state['last_seen']
            metrics['epoch'] = metrics['stream_epoch']
            metrics['tracker_epoch'] = metrics['stream_epoch']
            metrics['total_processed_frames'] = state['frames']
            if state['last_media_timestamp'] is not None:
                metrics['last_processed_source_timestamp'] = state['last_media_timestamp']
            else:
                metrics['last_processed_source_timestamp'] = None
            pts = state['processed_times']
            metrics['processing_fps'] = round((len(pts) - 1) / (pts[-1] - pts[0]), 3) if len(pts) >= 2 and pts[-1] > pts[0] else None
            metrics['queue_delay_seconds'] = state['queue_delay_seconds']
            metrics['processing_latency_seconds'] = state['processing_latency_seconds']
            metrics['detector'] = state['detector_metrics'] or {
                'inference_calls': state['frames'],
                'inference_failures': None,
                'tracking_failures': None,
                'inference_seconds_total': None,
                'inference_fps': None,
                'metrics_available': False,
            }
            processor = processors.get(camera)
            processor_health = processor.health() if processor is not None else {
                'status': 'error', 'thread_alive': False, 'errors': 0,
                'last_error': 'processing worker unavailable',
                'result_queue_size': 0, 'result_queue_capacity': result_capacity,
            }
            metrics['processing_worker_status'] = processor_health['status']
            metrics['processing_worker_stopped'] = not processor_health['thread_alive']
            metrics['processing_worker_errors'] = processor_health['errors']
            metrics['processing_worker_last_error'] = processor_health['last_error']
            metrics['processing_worker_restarts'] = state['processing_worker_restarts']
            metrics['processing_result_queue_size'] = processor_health['result_queue_size']
            metrics['processing_result_queue_capacity'] = processor_health['result_queue_capacity']
            if state['last_error']:
                metrics['last_error'] = state['last_error']
        return result

    def publish_status(include_analytics=True):
        nonlocal last_analytics
        all_gaps = list(coverage_gaps)
        gap_keys = {(g.get('camera_id'), g.get('type'), g.get('start_timestamp')) for g in all_gaps}
        camera_health = health_snapshot()
        any_camera_degraded = run_partial
        for camera, metrics in camera_health.items():
            if (
                metrics.get('status') in {'offline', 'error'}
                or metrics.get('errors', 0) > 0
                or metrics.get('processing_worker_restarts', 0) > 0
                or metrics.get('capture_worker_restarts', 0) > 0
                or bool(metrics.get('coverage_gaps'))
            ):
                any_camera_degraded = True
            for gap in metrics.get('coverage_gaps', []):
                key = (camera, gap.get('type'), gap.get('start_timestamp'))
                if key not in gap_keys:
                    all_gaps.append(gap)
                    gap_keys.add(key)

        if include_analytics and observations:
            cam_unc_map = {
                cam: metrics.get('clock_uncertainty_ms')
                for cam, metrics in camera_health.items()
                if metrics.get('clock_uncertainty_ms') is not None
            }
            safe_locators = {
                cam: state['recording_locator']
                for cam, state in streams.items()
                if state.get('recording_locator')
            }
            tracks = summarize_tracklets([dict(o) for o in observations], cfg.min_track_samples, cfg.max_track_idle_sec)
            mapping, candidates = link_tracks(
                tracks,
                cfg,
                coverage_gaps=all_gaps,
                camera_clock_uncertainty_ms=cam_unc_map or None,
                recording_locators=safe_locators or None,
            )
            for track in tracks:
                track['global_id'] = mapping.get(track['key'], 'unmatched')
            events = room_events(tracks, candidates, site)
            predictions = predict_next_cameras(tracks, site)
            for event in events:
                key = f"{run_id}:{event['type']}:{event['track']}:{event['room_from']}:{event['room_to']}"
                if key not in emitted:
                    db.execute('INSERT OR IGNORE INTO event_log VALUES (?,?,?,?,?)',
                               (key, event['type'], event['time'], event['camera'], json.dumps(event, ensure_ascii=False)))
                    emitted.add(key)
            db.commit()
            live_zone_rules = [
                ZoneDwellRule(
                    rule_id=f"live_zone_{idx + 1}",
                    zone_id=str(z.get('name', f'zone_{idx + 1}')),
                    camera_id=str(z['camera']),
                    xyxy=tuple(float(v) for v in z['xyxy']),
                    dwell_seconds=float(z.get('dwell_sec', cfg.zone_dwell_sec)),
                    cooldown_seconds=cfg.crowd_cooldown_sec,
                    min_confidence=cfg.conf,
                )
                for idx, z in enumerate(cfg.zones or [])
                if z.get('camera') in streams
            ]
            live_occ_rules = [
                AggregateOccupancyRule(
                    rule_id=f"live_occupancy_{cam}",
                    camera_id=cam,
                    threshold=max(1, int(cfg.crowd_threshold)),
                    cooldown_seconds=cfg.crowd_cooldown_sec,
                    min_confidence=cfg.conf,
                )
                for cam in streams
            ]
            live_rule_out = RuleEngine(
                site_id=run_id,
                zone_rules=live_zone_rules,
                occupancy_rules=live_occ_rules,
                recording_locators=safe_locators,
                camera_clock_uncertainty_ms=cam_unc_map,
            ).evaluate(
                observations,
                coverage_gaps=all_gaps,
                now_unix=time.time(),
                association_result={'mapping': mapping, 'candidates': candidates},
            )
            observation_segments = []
            for track in tracks:
                epoch_token = 1
                parts = str(track['key']).split(':')
                if len(parts) >= 2 and parts[1].startswith('E') and parts[1][1:].isdigit():
                    epoch_token = int(parts[1][1:])
                cam_gaps = [g for g in all_gaps if g.get('camera_id') == track['camera']]
                observation_segments.append({
                    'segment_id': track['key'],
                    'camera_id': track['camera'],
                    'tracker_epoch': epoch_token,
                    'start_at': _utc_iso(track['start']),
                    'end_at': _utc_iso(track['end']),
                    'coverage_state': 'partial' if cam_gaps else 'complete',
                    'model_version': Path(cfg.model).name,
                })
            last_analytics = {
                'tracklets': len(tracks),
                'linked_pairs': sum(candidate['status'] == 'linked' for candidate in candidates),
                'candidate_outcomes': {
                    'confirmed': sum(c.get('outcome') == 'confirmed' for c in candidates),
                    'uncertain': sum(c.get('outcome') == 'uncertain' for c in candidates),
                    'rejected': sum(c.get('outcome') == 'rejected' for c in candidates),
                },
                'recent_events': events[-50:],
                'rule_events': live_rule_out['events'][-50:],
                'possible_next_cameras': predictions[-100:],
                'observation_segments': observation_segments[-200:],
            }
        now_unix = time.time()
        payload = {
            'version': 1, 'run_id': run_id, 'updated_unix': now_unix,
            'updated_at': _utc_iso(now_unix),
            'health_ttl_seconds': health_ttl_seconds,
            'run_partial': any_camera_degraded,
            'processed_frames': count, 'cameras': camera_health,
            'capture_workers_stopped': worker_shutdown,
            'processing_workers_stopped': processing_worker_shutdown,
            'global_ids_provisional': True, **last_analytics,
            'coverage_gaps': all_gaps[-200:],
            'limitations': [
                'Rolling-window global IDs can change; do not use for access decisions.',
                'RTSP sources need synchronized clocks and validated camera topology.',
                'Capture and inference measurements are operational metrics, not accuracy measurements.',
                'No identity verification or production cybersecurity hardening.',
            ],
        }
        _atomic_json(out / 'bridge_status.json', payload)

    def process_camera_packet(packet, pipeline, camera_id):
        errors = 0
        last_error = (
            pipeline.get('tracker_initialization_error')
            or pipeline.get('extractor_initialization_error')
        )
        clear_error = False
        if pipeline['epoch'] and pipeline['epoch'] != packet.stream_epoch:
            try:
                pipeline['tracker'] = create_tracker(camera_id)
                pipeline['tracker_initialization_error'] = None
                last_error = pipeline.get('extractor_initialization_error')
            except Exception as exc:
                pipeline['tracker'] = None
                pipeline['tracker_initialization_error'] = f"tracker reset failed: {type(exc).__name__}"
                errors += 1
                last_error = pipeline['tracker_initialization_error']
        pipeline['epoch'] = packet.stream_epoch

        frame = packet.frame
        detections = []
        try:
            if pipeline['tracker'] is None:
                pipeline['tracker'] = create_tracker(camera_id)
                pipeline['tracker_initialization_error'] = None
            detections = pipeline['tracker'](frame)
            last_error = pipeline.get('extractor_initialization_error')
            clear_error = last_error is None
        except Exception as exc:
            errors += 1
            last_error = f"inference failed: {type(exc).__name__}"
            failed_tracker = pipeline['tracker']
            detections = []
            if getattr(failed_tracker, 'last_failure_stage', None) == 'inference':
                recover = getattr(failed_tracker, 'recover_after_inference_failure', None)
                if callable(recover):
                    try:
                        recover(frame)
                    except Exception as recovery_exc:
                        pipeline['tracker'] = None
                        last_error = (
                            f"inference failed: {type(exc).__name__}; "
                            f"tracker recovery failed: {type(recovery_exc).__name__}"
                        )
                else:
                    pipeline['tracker'] = None
            else:
                pipeline['tracker'] = None

        observations_for_frame = []
        try:
            height, width = frame.shape[:2]
            ts_source = getattr(packet, 'timestamp_source', clock_alignment_method)
            pkt_unc_ms = getattr(packet, 'clock_uncertainty_ms', clock_uncertainty_ms)
            for detection in detections:
                x1, y1, x2, y2 = (int(x) for x in detection['box'])
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                if x2 - x1 < min_box_width or y2 - y1 < min_box_height:
                    continue
                extractor = pipeline['extractor']
                if extractor is None and cfg.appearance_backend != 'hsv':
                    extractor = create_extractor(camera_id)
                    pipeline['extractor'] = extractor
                    pipeline['extractor_initialization_error'] = None
                    last_error = pipeline.get('tracker_initialization_error')
                    clear_error = last_error is None
                feature = extractor(frame, [x1, y1, x2, y2]) if extractor else hsv_feature(
                    frame, [x1, y1, x2, y2]
                )
                lid = int(detection['id'])
                conf_val = float(detection.get('conf', 1))
                key = f"{camera_id}:E{packet.stream_epoch}:L{lid}"
                observations_for_frame.append({
                    'key': key, 'track_segment_id': key,
                    'camera': camera_id, 'camera_id': camera_id,
                    'local_id': lid, 'local_track_id': lid,
                    'frame': packet.frame_index, 'frame_id': packet.frame_index,
                    'time': packet.capture_timestamp, 'frame_timestamp': packet.capture_timestamp,
                    'timestamp_source': ts_source,
                    'media_timestamp': packet.media_timestamp,
                    'tracker_epoch': packet.stream_epoch,
                    'clock_uncertainty_ms': pkt_unc_ms,
                    'timestamp_uncertainty_ms': pkt_unc_ms,
                    'conf': conf_val, 'confidence': conf_val,
                    'feature': feature,
                    'world': None,
                    'box': [x1, y1, x2, y2], 'bbox': [x1, y1, x2, y2],
                    'frame_size': [width, height],
                    'camera_health_state': 'online',
                    'coverage_gap_active': False,
                })
                if save_preview:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (42, 215, 85), 2)
                    cv2.putText(frame, f"Local L{detection['id']}",
                                (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                                .5, (255, 255, 255), 1)
            if save_preview:
                preview = out / 'previews' / f'{camera_id}.jpg'
                temp = preview.with_suffix('.tmp.jpg')
                cv2.imwrite(str(temp), frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                _replace_with_retry(temp, preview)
        except Exception as exc:
            errors += 1
            last_error = f"frame postprocessing failed: {type(exc).__name__}"

        tracker_metrics = getattr(pipeline['tracker'], 'get_performance_statistics', None)
        try:
            pipeline['detector_metrics'] = tracker_metrics() if callable(tracker_metrics) else None
        except Exception:
            pipeline['detector_metrics'] = None
        return {
            'observations': observations_for_frame,
            'error_count': errors,
            'last_error': last_error,
            'clear_error': clear_error and not last_error,
            'detector_metrics': pipeline['detector_metrics'],
        }

    def input_finished(camera_id):
        worker = manager.workers[camera_id]
        return worker.health()['status'] in {'finished', 'stopped', 'error'} and worker.empty()

    def create_processor(camera_id):
        return CameraProcessingWorker(
            camera_id,
            get_packet=lambda camera_id=camera_id: manager.get_frame(camera_id),
            input_finished=lambda camera_id=camera_id: input_finished(camera_id),
            process_packet=lambda packet, context, camera_id=camera_id:
                process_camera_packet(packet, context, camera_id),
            context=pipelines[camera_id],
            result_queue_capacity=result_capacity,
            stride=max(1, cfg.stride),
            frame_budget=frame_budget,
        )

    def apply_result(result, *, allow_publish=True):
        nonlocal count, last_report
        camera_id = result.camera_id
        state = streams[camera_id]
        epoch = result.stream_epoch
        epoch_changed = state['epoch'] != epoch
        if state['epoch'] and epoch_changed:
            state['last_frame_index'] = None
            state['last_seen'] = None
            state['processed_times'].clear()
            state['last_packet_timestamp'] = None
            state['last_packet_monotonic'] = None
        state['epoch'] = epoch
        previous_frame = 0 if epoch_changed else (state['last_frame_index'] or 0)
        if result.frame_index > previous_frame + 1:
            missing = result.frame_index - previous_frame - 1
            _append_coverage_gap(coverage_gaps, {
                'camera_id': camera_id, 'type': 'frame_index_gap',
                'start_timestamp': state['last_packet_timestamp'],
                'end_timestamp': result.capture_timestamp,
                'duration_seconds': round(max(
                    0.0, result.arrival_monotonic - state['last_packet_monotonic']
                ), 3) if state['last_packet_monotonic'] is not None else None,
                'previous_frame_index': previous_frame,
                'current_frame_index': result.frame_index,
                'missing_frames': missing, 'stream_epoch': epoch,
            })
        state['last_frame_index'] = result.frame_index
        state['last_packet_timestamp'] = result.capture_timestamp
        state['last_packet_monotonic'] = result.arrival_monotonic
        if result.media_timestamp is not None:
            state['last_media_timestamp'] = result.media_timestamp
        if not result.selected_for_processing:
            return

        count += 1
        state['frames'] += 1
        state['last_seen'] = result.capture_timestamp
        state['errors'] += result.error_count
        if result.last_error:
            state['last_error'] = result.last_error
        elif result.clear_error:
            state['last_error'] = None
        if result.detector_metrics is not None:
            state['detector_metrics'] = result.detector_metrics
        observations.extend(result.observations)
        state['queue_delay_seconds'] = result.queue_delay_seconds
        state['processing_latency_seconds'] = result.processing_latency_seconds
        if result.processing_finished_monotonic is not None:
            state['processed_times'].append(result.processing_finished_monotonic)
            state['processed_times'] = state['processed_times'][-30:]
        if allow_publish and count - last_report >= report_every:
            publish_status()
            last_report = count

    def drain_results(*, allow_publish=True, drain_all=False):
        found_any = False
        while True:
            found_this_pass = False
            # One result per camera per pass prevents a busy camera monopolizing
            # the coordinator while preserving each result queue's FIFO order.
            for processor in processors.values():
                if processor is None:
                    continue
                try:
                    result = processor.result_queue.get_nowait()
                except queue.Empty:
                    continue
                apply_result(result, allow_publish=allow_publish)
                found_this_pass = True
            found_any = found_any or found_this_pass
            if not drain_all or not found_this_pass:
                break
        if len(observations) > max_observations:
            del observations[:-max_observations]
        return found_any

    def stop_failed_processor_camera(camera_id):
        nonlocal run_partial
        if camera_id in processor_failure_handled:
            return
        processor_failure_handled.add(camera_id)
        run_partial = True
        state = streams[camera_id]
        worker_health = processors[camera_id].health()
        if state['last_error'] is None:
            state['last_error'] = worker_health['last_error'] or 'processing worker failed'
        state['errors'] += 1
        manager.workers[camera_id].stop()
        while manager.get_frame(camera_id) is not None:
            pass

    def handle_processor_failure(camera_id):
        nonlocal run_partial
        if camera_id in processor_failure_handled:
            return
        state = streams[camera_id]
        run_partial = True
        failed_health = processors[camera_id].health()
        state['errors'] += 1
        state['last_error'] = failed_health['last_error'] or state['last_error'] or 'processing worker failed'
        if state['processing_worker_restarts'] < max_worker_restarts:
            state['processing_worker_restarts'] += 1
            now_wall = time.time()
            _append_coverage_gap(coverage_gaps, {
                'camera_id': camera_id,
                'type': 'processing_worker_restart',
                'start_timestamp': now_wall,
                'end_timestamp': now_wall,
                'duration_seconds': 0.0,
                'stream_epoch': state['epoch'],
                'restart_attempt': state['processing_worker_restarts'],
            })
            # Force a fresh camera-local tracker on worker replacement.
            pipelines[camera_id]['tracker'] = None
            replacement = create_processor(camera_id)
            processors[camera_id] = replacement
            replacement.start()
            if replacement.status() == 'error':
                handle_processor_failure(camera_id)
            return
        stop_failed_processor_camera(camera_id)

    def supervise_capture_workers():
        nonlocal run_partial
        for camera_id, worker in list(manager.workers.items()):
            worker_health = worker.health()
            if worker_health.get('is_file_source'):
                continue
            status_val = worker_health.get('status')
            last_err = str(worker_health.get('last_error') or '')
            # Do not restart if max_retry_attempts intentionally exhausted or stopped cleanly.
            if status_val == 'error' and not last_err.startswith('max retry attempts'):
                run_partial = True
                if manager.restart_count(camera_id) < max_worker_restarts:
                    now_wall = time.time()
                    manager.restart_worker(camera_id)
                    _append_coverage_gap(coverage_gaps, {
                        'camera_id': camera_id,
                        'type': 'capture_worker_restart',
                        'start_timestamp': now_wall,
                        'end_timestamp': now_wall,
                        'duration_seconds': 0.0,
                        'stream_epoch': manager.workers[camera_id].health().get('stream_epoch', 0),
                        'restart_attempt': manager.restart_count(camera_id),
                    })

    try:
        manager.start()
        for camera_id in streams:
            processors[camera_id] = create_processor(camera_id)
            processors[camera_id].start()
            if processors[camera_id].status() == 'error':
                handle_processor_failure(camera_id)

        shutdown_requested = False
        while True:
            processed_any = drain_results()
            for camera_id, processor in list(processors.items()):
                if processor is not None and processor.status() == 'error':
                    handle_processor_failure(camera_id)
            if not shutdown_requested:
                supervise_capture_workers()

            if not shutdown_requested:
                if frame_budget.exhausted:
                    worker_shutdown = manager.stop()
                    for processor in processors.values():
                        if processor is not None:
                            processor.request_stop()
                    shutdown_requested = True
                elif manager.all_finished_and_empty():
                    for processor in processors.values():
                        if processor is not None:
                            processor.request_stop()
                    shutdown_requested = True

            processors_done = all(
                processor is None or not processor.is_alive()
                for processor in processors.values()
            )
            result_queues_empty = all(
                processor is None or processor.result_queue.empty()
                for processor in processors.values()
            )
            if shutdown_requested and processors_done and result_queues_empty:
                break

            now_mono = time.monotonic()
            if now_mono - last_health_write >= 1.0:
                publish_status(include_analytics=False)
                last_health_write = now_mono
            if not processed_any:
                time.sleep(.01)
    except KeyboardInterrupt:
        pass
    finally:
        if worker_shutdown is None:
            worker_shutdown = manager.stop()
        for processor in processors.values():
            if processor is not None:
                processor.request_stop()
        # Drain bounded result queues while joining processors. Completed frame
        # results remain visible even when shutdown begins with full queues.
        shutdown_deadline = time.monotonic() + 5.0
        while time.monotonic() < shutdown_deadline and any(
            processor is not None and processor.is_alive()
            for processor in processors.values()
        ):
            drain_results(allow_publish=False)
            for processor in processors.values():
                if processor is not None:
                    processor.join(0.005)
        drain_results(allow_publish=False, drain_all=True)
        processing_worker_shutdown = {
            camera_id: processor is None or processor.join(0)
            for camera_id, processor in processors.items()
        }
        try:
            publish_status(include_analytics=bool(observations))
        finally:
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
