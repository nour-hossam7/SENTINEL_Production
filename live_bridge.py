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
from site_security import load_site, room_events, predict_next_cameras
from video_processing import CameraManager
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
        if ('env_var' in item) == ('path' in item):
            raise ValueError(f"{item['name']}: configure exactly one of env_var or path.")
        if 'env_var' in item and not str(item['env_var']).isidentifier():
            raise ValueError('env_var must be a valid environment variable name.')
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
    queue_capacity = ingestion.get('queue_capacity', 4)
    if isinstance(queue_capacity, bool) or not isinstance(queue_capacity, int) or queue_capacity < 1:
        raise ValueError('ingestion.queue_capacity must be at least 1.')
    if ingestion.get('overflow_policy', 'drop_oldest') not in ('drop_oldest', 'drop_newest'):
        raise ValueError('ingestion.overflow_policy must be drop_oldest or drop_newest.')
    try:
        retry = float(ingestion.get('retry_interval', payload.get('retry_seconds', 3.0)))
        retry_max = float(ingestion.get('max_retry_interval', max(retry, 15.0)))
        offline_timeout = float(ingestion.get('offline_timeout', 10.0))
    except (TypeError, ValueError) as exc:
        raise ValueError('ingestion retry and offline timeouts must be numeric.') from exc
    if not math.isfinite(retry) or not math.isfinite(retry_max) or retry <= 0 or retry_max < retry:
        raise ValueError('ingestion retry interval must be positive and max_retry_interval >= retry_interval.')
    if not math.isfinite(offline_timeout) or offline_timeout <= 0:
        raise ValueError('ingestion.offline_timeout must be positive.')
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


def _atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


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
            'processing_latency_seconds': None, 'last_error': None,
            'detector_metrics': None,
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
    manager = CameraManager(
        resolved_sources,
        queue_capacity=int(ingest.get('queue_capacity', 4)),
        overflow_policy=ingest.get('overflow_policy', 'drop_oldest'),
        retry_interval=retry_seconds,
        max_retry_interval=float(ingest.get('max_retry_interval', max(retry_seconds, 15.0))),
        offline_timeout=float(ingest.get('offline_timeout', 10.0)),
        pace_file_sources=bool(ingest.get('pace_file_sources', True)),
        read_timeout_ms=int(ingest.get('read_timeout_ms', 5000)),
    )
    coverage_gaps = []
    last_health_write = 0.0
    last_analytics = {'tracklets': 0, 'linked_pairs': 0, 'recent_events': [], 'possible_next_cameras': []}
    worker_shutdown = None
    processing_worker_shutdown = None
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
            metrics['total_processed_frames'] = state['frames']
            pts = state['processed_times']
            metrics['processing_fps'] = round((len(pts) - 1) / (pts[-1] - pts[0]), 3) if len(pts) >= 2 and pts[-1] > pts[0] else None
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
            metrics['processing_result_queue_size'] = processor_health['result_queue_size']
            metrics['processing_result_queue_capacity'] = processor_health['result_queue_capacity']
            if state['last_error']:
                metrics['last_error'] = state['last_error']
        return result

    def publish_status(include_analytics=True):
        nonlocal last_analytics
        if include_analytics and observations:
            tracks = summarize_tracklets([dict(o) for o in observations], cfg.min_track_samples, cfg.max_track_idle_sec)
            mapping, candidates = link_tracks(tracks, cfg)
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
            last_analytics = {
                'tracklets': len(tracks),
                'linked_pairs': sum(candidate['status'] == 'linked' for candidate in candidates),
                'recent_events': events[-50:],
                'possible_next_cameras': predictions[-100:],
            }
        all_gaps = list(coverage_gaps)
        gap_keys = {(g.get('camera_id'), g.get('type'), g.get('start_timestamp')) for g in all_gaps}
        camera_health = health_snapshot()
        for camera, metrics in camera_health.items():
            for gap in metrics.get('coverage_gaps', []):
                key = (camera, gap.get('type'), gap.get('start_timestamp'))
                if key not in gap_keys:
                    all_gaps.append(gap)
                    gap_keys.add(key)
        payload = {
            'version': 1, 'run_id': run_id, 'updated_unix': time.time(),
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
            for detection in detections:
                x1, y1, x2, y2 = (int(x) for x in detection['box'])
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                if x2 - x1 < 12 or y2 - y1 < 24:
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
                key = f"{camera_id}:E{packet.stream_epoch}:L{int(detection['id'])}"
                observations_for_frame.append({
                    'key': key, 'camera': camera_id,
                    'local_id': int(detection['id']), 'frame': packet.frame_index,
                    'time': packet.capture_timestamp,
                    'conf': float(detection.get('conf', 1)), 'feature': feature,
                    'world': None, 'box': [x1, y1, x2, y2],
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
                temp.replace(preview)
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
        if camera_id in processor_failure_handled:
            return
        processor_failure_handled.add(camera_id)
        state = streams[camera_id]
        worker_health = processors[camera_id].health()
        if state['last_error'] is None:
            state['last_error'] = worker_health['last_error'] or 'processing worker failed'
        state['errors'] += 1
        manager.workers[camera_id].stop()
        while manager.get_frame(camera_id) is not None:
            pass

    try:
        manager.start()
        for camera_id in streams:
            processors[camera_id] = create_processor(camera_id)
            processors[camera_id].start()
            if processors[camera_id].status() == 'error':
                stop_failed_processor_camera(camera_id)

        shutdown_requested = False
        while True:
            processed_any = drain_results()
            for camera_id, processor in processors.items():
                if processor is not None and processor.status() == 'error':
                    stop_failed_processor_camera(camera_id)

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
