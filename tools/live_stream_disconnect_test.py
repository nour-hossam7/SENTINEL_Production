"""Real live-network-stream multi-camera disconnect/reconnect test for live_bridge.py.

Starts two genuine localhost HTTP MJPEG camera servers streaming real CITIC frames,
feeds them into live_bridge.run_bridge() with real local YOLO11n + ByteTrack,
force-disconnects CAM_01 at the TCP level while CAM_02 stays online, then restores
CAM_01 and verifies isolation, outage recording, epoch increment, and recovery.
"""
from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

import live_bridge


MODEL_PATH = ROOT / "models" / "yolo11n.pt"
CAM1_VIDEO = ROOT / "data" / "CITIC" / "capture1" / "HallWide.mp4"
CAM2_VIDEO = ROOT / "data" / "CITIC" / "capture1" / "PC.mp4"
OUTPUT_DIR = ROOT / "outputs" / "person1" / "live_stream_test"


def _load_jpeg_loop(video_path: Path, start_frame: int, count: int) -> list[bytes]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video: {video_path}")
    jpegs: list[bytes] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start_frame - 1))
        for _ in range(count):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                jpegs.append(buf.tobytes())
    finally:
        cap.release()
    if not jpegs:
        raise RuntimeError(f"No frames loaded from {video_path}")
    return jpegs


class LiveMjpegServer:
    """Minimal threaded HTTP MJPEG server with programmable network outage toggle."""

    def __init__(self, jpegs: list[bytes], fps: float = 15.0):
        self.jpegs = jpegs
        self.frame_interval = 1.0 / max(1.0, fps)
        self.online = threading.Event()
        self.online.set()
        self.stop_event = threading.Event()
        self._active_sockets: list[socket.socket] = []
        self._sock_lock = threading.Lock()
        self.frames_served = 0
        self.connections = 0
        self._server = self._build_server()
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/stream.mjpg"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def _build_server(self) -> ThreadingHTTPServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):
                if not parent.online.is_set() or parent.stop_event.is_set():
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                parent.connections += 1
                with parent._sock_lock:
                    parent._active_sockets.append(self.connection)
                boundary = b"sentinel_frame"
                try:
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header(
                        "Content-Type",
                        f"multipart/x-mixed-replace; boundary={boundary.decode()}",
                    )
                    self.end_headers()
                    idx = 0
                    while parent.online.is_set() and not parent.stop_event.is_set():
                        jpg = parent.jpegs[idx % len(parent.jpegs)]
                        idx += 1
                        part = (
                            b"--" + boundary + b"\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                        parent.frames_served += 1
                        parent.stop_event.wait(parent.frame_interval)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    with parent._sock_lock:
                        if self.connection in parent._active_sockets:
                            parent._active_sockets.remove(self.connection)

        class ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        return ReusableThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def start(self) -> "LiveMjpegServer":
        self._thread.start()
        return self

    def force_disconnect(self) -> None:
        """Simulate a real network camera drop: reject new connects & drop active TCP sockets."""
        self.online.clear()
        with self._sock_lock:
            sockets = list(self._active_sockets)
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def restore(self) -> None:
        self.online.set()

    def stop(self) -> None:
        self.stop_event.set()
        self.force_disconnect()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _read_status(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_live_stream_disconnect_test(device: str = "auto") -> Path:
    for required in (MODEL_PATH, CAM1_VIDEO, CAM2_VIDEO):
        if not required.is_file():
            raise FileNotFoundError(f"Required local file not found: {required}")

    cam1_frames = _load_jpeg_loop(CAM1_VIDEO, start_frame=175, count=60)
    cam2_frames = _load_jpeg_loop(CAM2_VIDEO, start_frame=500, count=60)

    cam1_srv = LiveMjpegServer(cam1_frames, fps=12.0).start()
    cam2_srv = LiveMjpegServer(cam2_frames, fps=12.0).start()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_out = OUTPUT_DIR / f"bridge_run_{stamp}"
    run_out.mkdir(parents=True, exist_ok=True)
    status_path = run_out / "bridge_status.json"

    prev_env_1 = os.environ.get("SENTINEL_TEST_CAM1_URL")
    prev_env_2 = os.environ.get("SENTINEL_TEST_CAM2_URL")
    os.environ["SENTINEL_TEST_CAM1_URL"] = cam1_srv.url
    os.environ["SENTINEL_TEST_CAM2_URL"] = cam2_srv.url

    timeline: list[dict] = []
    bridge_error: list[BaseException] = []

    with tempfile.TemporaryDirectory(prefix="sentinel_live_stream_cfg_") as tmp_dir:
        cfg_path = Path(tmp_dir) / "live_stream_test.json"
        cfg_path.write_text(
            json.dumps({
                "version": 1,
                "sources": [
                    {"name": "CAM_01", "env_var": "SENTINEL_TEST_CAM1_URL"},
                    {"name": "CAM_02", "env_var": "SENTINEL_TEST_CAM2_URL"},
                ],
                "analysis": {
                    "model": str(MODEL_PATH),
                    "device": device,
                    "conf": 0.25,
                    "iou": 0.7,
                    "classes": [0],
                    "stride": 1,
                    "appearance_backend": "hsv",
                    "min_track_samples": 2,
                },
                "ingestion": {
                    "queue_capacity": 4,
                    "overflow_policy": "drop_oldest",
                    "retry_interval": 0.3,
                    "max_retry_interval": 1.0,
                    "read_timeout_ms": 2000,
                    "offline_timeout": 2.0,
                    "health_ttl_seconds": 5.0,
                    "pace_file_sources": False,
                },
                "save_previews": True,
                "report_every_frames": 3,
            }),
            encoding="utf-8",
        )

        def run_worker():
            try:
                live_bridge.run_bridge(cfg_path, max_frames=90, output_dir=run_out)
            except BaseException as exc:  # pragma: no cover
                bridge_error.append(exc)

        bridge_thread = threading.Thread(target=run_worker, daemon=True)
        bridge_thread.start()

        disconnected_at = None
        restored_at = None
        cam2_frames_at_disconnect = None
        cam2_frames_during_outage = None
        cam1_saw_offline = False
        cam1_recovered = False

        try:
            deadline = time.monotonic() + 60.0
            while bridge_thread.is_alive() and time.monotonic() < deadline:
                snap = _read_status(status_path)
                if snap and "cameras" in snap:
                    c1 = snap["cameras"].get("CAM_01", {})
                    c2 = snap["cameras"].get("CAM_02", {})
                    if disconnected_at is None and c1.get("frames", 0) >= 5 and c2.get("frames", 0) >= 5:
                        cam2_frames_at_disconnect = c2.get("frames", 0)
                        cam1_srv.force_disconnect()
                        disconnected_at = time.monotonic()
                        timeline.append({
                            "event": "cam1_force_disconnected",
                            "cam1_frames": c1.get("frames"),
                            "cam2_frames": c2.get("frames"),
                            "cam1_epoch": c1.get("stream_epoch"),
                            "cam2_epoch": c2.get("stream_epoch"),
                        })
                    elif disconnected_at is not None and restored_at is None:
                        if c1.get("status") in {"offline", "reconnecting"} or c1.get("failed_reads", 0) > 0:
                            cam1_saw_offline = True
                        if time.monotonic() - disconnected_at >= 2.2:
                            cam2_frames_during_outage = c2.get("frames", 0)
                            cam1_srv.restore()
                            restored_at = time.monotonic()
                            timeline.append({
                                "event": "cam1_restored",
                                "cam1_status": c1.get("status"),
                                "cam1_failed_reads": c1.get("failed_reads"),
                                "cam2_frames_while_cam1_down": cam2_frames_during_outage,
                                "cam2_epoch": c2.get("stream_epoch"),
                            })
                    elif restored_at is not None:
                        if (
                            c1.get("stream_epoch", 0) >= 2
                            and c1.get("successful_reconnections", 0) >= 1
                            and c1.get("status") == "online"
                        ):
                            cam1_recovered = True
                time.sleep(0.15)
            bridge_thread.join(timeout=15.0)
        finally:
            cam1_srv.stop()
            cam2_srv.stop()
            if prev_env_1 is None:
                os.environ.pop("SENTINEL_TEST_CAM1_URL", None)
            else:
                os.environ["SENTINEL_TEST_CAM1_URL"] = prev_env_1
            if prev_env_2 is None:
                os.environ.pop("SENTINEL_TEST_CAM2_URL", None)
            else:
                os.environ["SENTINEL_TEST_CAM2_URL"] = prev_env_2

    final_status = _read_status(status_path) or {}
    c1_final = final_status.get("cameras", {}).get("CAM_01", {})
    c2_final = final_status.get("cameras", {}).get("CAM_02", {})

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bridge_error": str(bridge_error[0]) if bridge_error else None,
        "cam1_connections_served": cam1_srv.connections,
        "cam2_connections_served": cam2_srv.connections,
        "cam1_saw_offline_or_read_failure": cam1_saw_offline or c1_final.get("failed_reads", 0) > 0,
        "cam1_recovered_to_new_epoch": cam1_recovered or (
            c1_final.get("stream_epoch", 0) >= 2 and c1_final.get("successful_reconnections", 0) >= 1
        ),
        "cam2_continued_during_cam1_outage": (
            cam2_frames_during_outage is not None
            and cam2_frames_at_disconnect is not None
            and cam2_frames_during_outage > cam2_frames_at_disconnect
        ),
        "cam2_remained_epoch_1": c2_final.get("stream_epoch") == 1 and c2_final.get("reconnection_attempts") == 0,
        "cam1_final_health": {
            k: c1_final.get(k)
            for k in (
                "status", "frames", "stream_epoch", "failed_reads", "failed_open_attempts",
                "reconnection_attempts", "successful_reconnections", "dropped_frames",
                "capture_backend_name", "processing_fps", "processing_latency_seconds",
                "detector",
            )
        },
        "cam2_final_health": {
            k: c2_final.get(k)
            for k in (
                "status", "frames", "stream_epoch", "failed_reads", "failed_open_attempts",
                "reconnection_attempts", "successful_reconnections", "dropped_frames",
                "capture_backend_name", "processing_fps", "processing_latency_seconds",
                "detector",
            )
        },
        "outage_gaps_recorded": [
            g for g in final_status.get("coverage_gaps", []) if g.get("type") == "capture_outage"
        ],
        "run_partial": final_status.get("run_partial"),
        "previews_written": {
            "CAM_01": (run_out / "previews" / "CAM_01.jpg").is_file(),
            "CAM_02": (run_out / "previews" / "CAM_02.jpg").is_file(),
        },
        "timeline": timeline,
        "bridge_status_path": str(status_path),
    }
    report_path = OUTPUT_DIR / f"live_stream_disconnect_report_{stamp}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Live stream disconnect report saved: {report_path}")
    return report_path


if __name__ == "__main__":
    run_live_stream_disconnect_test()
