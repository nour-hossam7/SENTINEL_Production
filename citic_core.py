"""CITIC-MTMC offline analytics: real detections/tracks, provisional camera links,
reference floor trajectories and evidence. No face recognition or identity authentication.
This is an evaluable research application, NOT a certified/production security system.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional
from site_security import load_site, transitions_for, room_events, predict_next_cameras
from multi_camera_intelligence import (
    AggregateOccupancyRule,
    AssociationConfig,
    RuleEngine,
    ZoneDwellRule,
    associate_track_segments,
)
import csv
import json
import math
import re
import time

import cv2
import numpy as np

CAMERAS = ('HallSeg', 'HallWide', 'PC', 'PF', 'Showroom')
CUSTOM_CAPTURE = 'capture_custom'
VIDEO_SUFFIXES = ('.mp4', '.avi', '.mov', '.mkv')
FPS_GT = 25.0  # Dataset author: recordings normalized to 25 FPS.


@dataclass
class Settings:
    model: str = 'models/yolo11n.pt'
    conf: float = 0.25
    imgsz: int = 640
    stride: int = 5
    start_sec: float = 0.0
    duration_sec: float = 30.0
    device: str = 'auto'
    min_track_samples: int = 3
    match_appearance_min: float = 0.68
    match_score_min: float = 0.67
    max_gap_sec: float = 25.0
    ambiguity_margin: float = 0.06
    crowd_threshold: int = 5
    crowd_cooldown_sec: float = 10.0
    zone_dwell_sec: float = 2.0
    allowed_edges: Optional[list] = None  # explicit topology if supplied
    zones: Optional[list] = None  # {camera,name,xyxy:[normalized], dwell_sec}
    camera_offsets: Optional[dict] = None  # verified per-camera clock offsets in seconds
    calibration_file: Optional[str] = None  # OPTIONAL per-camera image->floor homography
    reid_onnx: Optional[str] = None  # OPTIONAL pretrained person Re-ID embedding network
    appearance_backend: str = 'hsv'  # hsv, resnet18 (ImageNet), onnx (person Re-ID)
    max_track_idle_sec: float = 3.0  # split reused IDs after camera gaps
    site_config_path: Optional[str] = None  # verified camera/room topology JSON
    max_world_speed: Optional[float] = None  # only if calibrated world units per second
    allow_cross_camera_overlap: Optional[list] = None  # explicit pairs with overlapping views
    iou: float = 0.7  # Ultralytics NMS IoU threshold; matches the library default
    classes: Optional[list] = None  # defaults to person-only detection in YoloTracker
    tracker_config: str = 'configs/custom_bytetrack.yaml'  # explicit ByteTrack YAML path


def discover_dataset(root: str | Path) -> Path:
    """Resolve downloaded Zenodo ZIP *extracted* directory, even with nested folders."""
    p = Path(root).expanduser()
    if not p.exists():
        raise FileNotFoundError(f'Dataset path not found: {p}')
    if not p.is_dir():
        raise ValueError('Select the extracted dataset folder, not the ZIP file.')
    candidates = [p] + [v for v in p.glob('*') if v.is_dir()] + [v for v in p.glob('*/*') if v.is_dir()] + [v for v in p.glob('*/*/*') if v.is_dir()]
    for candidate in candidates:
        if any(folder.is_dir() and folder.name.startswith('capture') and list(folder.glob('*.mp4')) for folder in candidate.iterdir()):
            return candidate.resolve()
    raise ValueError('No video capture folders found. The GitHub source ZIP contains annotations but not the videos. Download/extract the 763.4 MB Zenodo release.')


def inspect_dataset(root: str | Path) -> dict:
    root = discover_dataset(root)
    records = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not directory.name.startswith('capture'):
            continue
        capture = directory.name
        videos = {p.stem: str(p) for p in directory.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES and (p.stem in CAMERAS or capture == CUSTOM_CAPTURE)}
        gt = root / f'{capture}_gt.mot.txt'
        if not gt.exists():
            gt = root / f'{capture}_gt.mot'
        records[capture] = {'videos': videos, 'gt': str(gt) if gt.exists() else None}
    return {'root': str(root), 'captures': records, 'map': str(root / 'map_config' / 'citic_map_765x405_cps.png') if (root / 'map_config' / 'citic_map_765x405_cps.png').exists() else None}


def read_gt(path: str | Path | None) -> list[dict]:
    """MOT15 CITIC labels have *world* x/y/z, not per-camera bounding boxes.
    The columns bb_left/top/width/height are usually -1 and must never be used as image GT.
    """
    if not path or not Path(path).exists():
        return []
    rows = []
    with open(path, encoding='utf-8-sig', newline='') as fp:
        for line_no, record in enumerate(csv.reader(fp), start=1):
            if not record or (record[0].strip().startswith('#')):
                continue
            if len(record) < 10:
                raise ValueError(f'Invalid GT line {line_no}: expected 10 MOT15 columns.')
            frame, person_id = int(float(record[0])), int(float(record[1]))
            x, y, z = (float(record[i]) for i in (7, 8, 9))
            if math.isfinite(x) and math.isfinite(y):
                rows.append({'frame':frame, 'time':round((frame-1)/FPS_GT, 3), 'person_id':person_id,
                             'x':x,'y':y,'z':z})
    return rows


def safe_video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Could not read: {path}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or w <= 0 or h <= 0:
            raise RuntimeError(f'Invalid video metadata: {path}')
        return {'fps':fps,'frames':frames,'width':w,'height':h,'duration':frames/fps if frames else 0}
    finally:
        cap.release()


def hsv_feature(frame: np.ndarray, box) -> Optional[list]:
    x1,y1,x2,y2 = [int(v) for v in box]
    h,w = frame.shape[:2]
    x1,x2 = max(0,x1),min(w,x2)
    y1,y2 = max(0,y1),min(h,y2)
    if x2-x1 < 12 or y2-y1 < 24: return None
    yy1 = y1+int(.20*(y2-y1)); yy2=y1+int(.73*(y2-y1))
    xx1 = x1+int(.18*(x2-x1)); xx2=x2-int(.18*(x2-x1))
    crop = frame[yy1:yy2,xx1:xx2]
    if crop.size == 0: return None
    hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv],[0,1],None,[16,8],[0,180,0,256]).reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm <= 0: return None
    return (hist/norm).tolist()


def feature_similarity(a,b, mode='hsv'):
    if a is None or b is None: return None
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
    if a.shape!=b.shape or a.size==0 or not np.any(a) or not np.any(b): return None
    if mode=='onnx':
        denom=float(np.linalg.norm(a)*np.linalg.norm(b))
        return float(np.clip(np.dot(a,b)/denom,-1.,1.)) if denom>0 else None
    return float(np.clip(1.0-cv2.compareHist(a,b,cv2.HISTCMP_BHATTACHARYYA),0.,1.))


def load_homographies(path: str | None, cameras: list[str]):
    """Only explicit validated image-to-world 3x3 matrices; never fabricate calibrations."""
    if not path: return {}
    p=Path(path)
    if not p.exists(): raise FileNotFoundError(f'Calibration JSON not found: {p}')
    raw=json.loads(p.read_text(encoding='utf8'))
    matrices={}
    for camera in cameras:
        if camera not in raw: continue
        arr=np.asarray(raw[camera],dtype=float)
        if arr.shape != (3,3) or not np.isfinite(arr).all() or abs(float(np.linalg.det(arr))) < 1e-10:
            raise ValueError(f'Invalid 3x3 homography for {camera}')
        matrices[camera]=arr
    return matrices


def world_point(box, H):
    if H is None: return None
    x1,y1,x2,y2=box
    src=np.array([[[float(x1+x2)/2.,float(y2)]]],dtype=np.float64)
    dst=cv2.perspectiveTransform(src,H)[0,0]
    if not np.isfinite(dst).all():return None
    return [float(dst[0]),float(dst[1])]


class ReIDOnnx:
    """Optional trained person embedding model. Assumes NCHW RGB ImageNet normalization
    and [N,D] embeddings, typically 256x128. No identity classification accepted.
    Model preparation must match training preprocessing; do not silently guess.
    """
    def __init__(self, path: str):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError('For deep Re-ID run: pip install onnxruntime') from e
        model=Path(path)
        if not model.exists():raise FileNotFoundError(f'Re-ID ONNX weights not found: {model}')
        self.session=ort.InferenceSession(str(model),providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0]
        dims=self.input.shape
        if len(dims)!=4 or isinstance(dims[1],int) and dims[1]!=3:
            raise ValueError('Expected ONNX [N,3,H,W] input.')
        self.height=dims[2] if isinstance(dims[2],int) else 256
        self.width=dims[3] if isinstance(dims[3],int) else 128

    def __call__(self,frame,box):
        x1,y1,x2,y2=[int(x) for x in box]
        h,w=frame.shape[:2]
        crop=frame[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]
        if crop.shape[0]<24 or crop.shape[1]<12:return None
        rgb=cv2.cvtColor(cv2.resize(crop,(self.width,self.height)),cv2.COLOR_BGR2RGB)
        a=rgb.astype(np.float32)/255.0
        a=(a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        batch=np.transpose(a,(2,0,1))[None].astype(np.float32)
        result=self.session.run(None,{self.input.name:batch})[0]
        values=np.asarray(result,dtype=np.float32).reshape(-1)
        if values.size<16 or not np.isfinite(values).all():
            raise ValueError('ONNX must output a nonempty person embedding (not class scores).')
        norm=float(np.linalg.norm(values))
        return (values/norm).tolist() if norm>1e-9 else None


def get_appearance_backend_info(backend: str, model_path: Optional[str] = None) -> dict:
    """Return structured provenance, preprocessing, and Re-ID suitability metadata."""
    mode = str(backend or "hsv").lower()
    if mode == "hsv":
        return {
            "backend": "hsv",
            "provenance": "OpenCV 2D Hue-Saturation torso histogram (16x8 bins, 20%-73% height, 18%-82% width)",
            "preprocessing": "BGR->HSV crop, 16x8 H-S histogram, L2-normalized",
            "feature_dim": 128,
            "normalization": "l2",
            "similarity_metric": "1 - Bhattacharyya distance",
            "is_person_reid_trained": False,
            "limitations": "Sensitive to illumination changes and similar clothing; baseline only.",
        }
    if mode == "resnet18":
        return {
            "backend": "resnet18",
            "provenance": "ImageNet-1K pretrained ResNet18 penultimate layer (torchvision); NOT trained for person Re-ID",
            "preprocessing": "RGB resize/crop + ImageNet mean/std normalization, 512-D L2-normalized",
            "feature_dim": 512,
            "normalization": "l2",
            "similarity_metric": "clipped cosine similarity [0, 1]",
            "is_person_reid_trained": False,
            "model_path": model_path,
            "limitations": "Generic ImageNet object classification features; do not treat as verified person Re-ID.",
        }
    if mode == "onnx":
        return {
            "backend": "onnx",
            "provenance": "User-supplied local ONNX embedding model",
            "preprocessing": "RGB resize to model [H,W] (default 256x128) + ImageNet mean/std, NCHW float32, L2-normalized",
            "feature_dim": None,
            "normalization": "l2",
            "similarity_metric": "clipped cosine similarity [0, 1]",
            "is_person_reid_trained": "user_supplied_unverified",
            "model_path": model_path,
            "limitations": "Preprocessing and identity generalization must be verified against the model's training recipe.",
        }
    raise ValueError(f"Unsupported appearance backend: {backend}")


class ResNet18Features:
    """Pretrained ImageNet appearance baseline, *not* a specialized person Re-ID model.

    Feature vectors are extracted from images and kept ephemeral. By default,
    weights must already be staged locally (either via ``weights_path`` or in the
    local Torch Hub cache) so runtime execution never silently downloads models.
    """
    FEATURE_DIM = 512

    def __init__(
        self,
        device='auto',
        *,
        weights_path: Optional[str] = None,
        allow_download: bool = False,
    ):
        try:
            import torch
            from torchvision.models import resnet18, ResNet18_Weights
            from PIL import Image
        except (ImportError,RuntimeError) as e:
            raise RuntimeError('Install a compatible PyTorch/torchvision build for ResNet18 mode.') from e
        self.torch=torch;self.Image=Image
        self.device='cuda:0' if device!='cpu' and torch.cuda.is_available() else 'cpu'
        self.transform=ResNet18_Weights.DEFAULT.transforms()
        if weights_path is not None:
            local_weights = Path(weights_path)
            if not local_weights.is_file():
                raise FileNotFoundError(f'ResNet18 local weights not found: {local_weights}')
            net = resnet18(weights=None)
            state = torch.load(str(local_weights), map_location='cpu', weights_only=True)
            net.load_state_dict(state)
            self.weights_source = str(local_weights)
        else:
            cached = Path(torch.hub.get_dir()) / 'checkpoints' / Path(ResNet18_Weights.DEFAULT.url).name
            if not cached.is_file() and not allow_download:
                raise FileNotFoundError(
                    f'ResNet18 weights are not present locally at {cached}. '
                    'Runtime weight downloads are disabled; pre-stage local weights or pass weights_path.'
                )
            net=resnet18(weights=ResNet18_Weights.DEFAULT)
            self.weights_source = str(cached)
        net.fc=torch.nn.Identity()
        self.model=net.eval().to(self.device)

    def __call__(self,frame,box):
        x1,y1,x2,y2=[int(x) for x in box]
        h,w=frame.shape[:2]
        crop=frame[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]
        if crop.shape[0]<24 or crop.shape[1]<12:return None
        img=self.Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
        inp=self.transform(img).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            feat=self.model(inp).float().cpu().numpy().reshape(-1)
        if feat.size != self.FEATURE_DIM or not np.isfinite(feat).all():
            return None
        norm=float(np.linalg.norm(feat))
        return (feat/norm).tolist() if norm>1e-9 else None



class YoloTracker:
    """
    YOLO11 person detector with duplicate filtering before ByteTrack.

    Each YoloTracker instance owns an independent ByteTrack tracker.
    Create one instance per camera and recreate it after reconnecting.
    """

    def __init__(self, cfg: Settings, shared_model=None):
        from types import SimpleNamespace

        try:
            import torch
            from ultralytics import YOLO
            from ultralytics.trackers.byte_tracker import BYTETracker
        except ImportError as e:
            raise RuntimeError(
                "Install dependencies first: pip install -r requirements.txt"
            ) from e

        self.cfg = cfg
        try:
            self.conf = float(cfg.conf)
            self.iou = float(cfg.iou)
        except (TypeError, ValueError) as exc:
            raise ValueError('Detection confidence and IoU thresholds must be numeric.') from exc
        if not math.isfinite(self.conf) or not 0.0 < self.conf <= 1.0:
            raise ValueError('Detection confidence threshold must be in (0, 1].')
        if not math.isfinite(self.iou) or not 0.0 < self.iou <= 1.0:
            raise ValueError('Detection IoU threshold must be in (0, 1].')
        if cfg.classes is not None and (
            not isinstance(cfg.classes, (list, tuple))
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in cfg.classes)
        ):
            raise ValueError('Detection classes must be a list of nonnegative class IDs or None.')
        if isinstance(cfg.imgsz, bool) or not isinstance(cfg.imgsz, int) or cfg.imgsz <= 0:
            raise ValueError('Detection image size (imgsz) must be a positive integer.')
        project_dir = Path(__file__).resolve().parent

        # Resolve YOLO weights relative to the project directory.
        model_path = Path(cfg.model)
        if not model_path.is_absolute():
            model_path = project_dir / model_path
            # Older version 1 configs used the bare filename while weights
            # shipped under models/. Keep those configs local and download-free.
            if not model_path.is_file() and Path(cfg.model).parent == Path('.'):
                bundled_model = project_dir / 'models' / Path(cfg.model).name
                if bundled_model.is_file():
                    model_path = bundled_model

        if not model_path.is_file():
            raise FileNotFoundError(
                f"YOLO model weights not found: {model_path}"
            )

        # Load the configured project ByteTrack configuration.
        tracker_path = Path(getattr(cfg, "tracker_config", "configs/custom_bytetrack.yaml"))
        if not tracker_path.is_absolute():
            tracker_path = project_dir / tracker_path
        if not tracker_path.is_file():
            raise FileNotFoundError(
                f"ByteTrack configuration not found: {tracker_path}"
            )

        try:
            import yaml
        except ImportError as e:
            raise RuntimeError(
                "PyYAML is required to read configs/custom_bytetrack.yaml. "
                "Install it with: pip install PyYAML"
            ) from e

        with tracker_path.open("r", encoding="utf-8") as file:
            tracker_config = yaml.safe_load(file) or {}

        if tracker_config.get("tracker_type") != "bytetrack":
            raise ValueError(
                "custom_bytetrack.yaml must contain tracker_type: bytetrack"
            )

        # Convert the YAML settings into the namespace expected by Ultralytics.
        tracker_args = SimpleNamespace(**tracker_config)

        configured_device = cfg.device
        if configured_device == 'auto':
            self.device = 0 if torch.cuda.is_available() else 'cpu'
        elif isinstance(configured_device, str) and configured_device.lower() == 'cpu':
            self.device = 'cpu'
        else:
            device_text = str(configured_device).lower()
            if device_text.startswith('cuda:'):
                device_text = device_text.split(':', 1)[1]
            if device_text == 'cuda':
                device_text = '0'
            if not device_text.isdigit():
                raise ValueError("Invalid device. Use 'auto', 'cpu', or an available CUDA index such as '0'.")
            device_index = int(device_text)
            if not torch.cuda.is_available():
                raise ValueError(f"CUDA device {device_index} requested, but CUDA is unavailable; choose device='cpu'.")
            if device_index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {device_index} is unavailable; this host has {torch.cuda.device_count()} CUDA device(s).")
            self.device = device_index

        # Orchestrators process cameras serially and may share the expensive
        # detector object while keeping a separate ByteTrack per camera.
        if shared_model is not None:
            self.model = shared_model
        else:
            try:
                self.model = YOLO(str(model_path))
            except Exception as exc:
                raise ValueError(
                    f"Failed to load local YOLO weights from '{model_path}': {type(exc).__name__}: {exc}"
                ) from exc

        # Ultralytics BYTETracker reads its settings from this namespace.
        self.model_path = str(model_path)
        self.model_version = model_path.name
        try:
            from video_processing.evaluation import compute_file_sha256
            self.model_sha256 = compute_file_sha256(model_path) if model_path.stat().st_size > 0 else None
        except Exception:
            self.model_sha256 = None
        self.tracker_config_path = str(tracker_path)
        self.track_buffer_updates = int(tracker_config.get("track_buffer", 90))
        self._byte_tracker_class = BYTETracker
        self._tracker_args = tracker_args
        self.tracker = BYTETracker(
            args=tracker_args
        )
        self.last_failure_stage = None

        # Conservative duplicate-filter thresholds.
        self.containment_threshold = 0.90
        self.center_x_threshold = 0.25
        self.bottom_alignment_threshold = 0.08

        self.total_raw_detections = 0
        self.total_kept_detections = 0
        self.total_removed_detections = 0
        self.inference_seconds_total = 0.0
        self.inference_calls = 0
        self.inference_successes = 0
        self.inference_failures = 0
        self.tracking_calls = 0
        self.tracking_updates = 0
        self.tracking_failures = 0
        self.tracking_seconds_total = 0.0

    @staticmethod
    def _containment_ratio(box_a, box_b) -> float:
        """Return intersection over the smaller area (symmetric containment)."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = (
            max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        )
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        smaller_area = min(area_a, area_b)

        if smaller_area <= 0.0:
            return 0.0

        return intersection / smaller_area

    def _is_duplicate(self, candidate: dict, accepted: dict) -> bool:
        """Check whether candidate is a near-identical nested person box."""
        if candidate["class_id"] != accepted["class_id"]:
            return False

        containment = self._containment_ratio(
            candidate["box"], accepted["box"]
        )
        if containment < self.containment_threshold:
            return False

        ax1, ay1, ax2, ay2 = candidate["box"]
        bx1, by1, bx2, by2 = accepted["box"]

        center_a = (ax1 + ax2) / 2.0
        center_b = (bx1 + bx2) / 2.0
        accepted_width = max(bx2 - bx1, 1.0)
        accepted_height = max(by2 - by1, 1.0)

        center_difference = abs(center_a - center_b) / accepted_width
        bottom_difference = abs(ay2 - by2) / accepted_height

        return (
            center_difference <= self.center_x_threshold
            and bottom_difference <= self.bottom_alignment_threshold
        )

    def _filter_duplicates(
        self, detections: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """
        Keep the highest-confidence box among detections that satisfy
        the conservative duplicate conditions.
        """
        ordered = sorted(
            detections,
            key=lambda item: item["confidence"],
            reverse=True
        )

        kept = []
        removed = []

        for candidate in ordered:
            duplicate = any(
                self._is_duplicate(candidate, accepted)
                for accepted in kept
            )

            if duplicate:
                removed.append(candidate)
            else:
                kept.append(candidate)

        return kept, removed

    def __call__(self, frame: np.ndarray) -> list[dict]:
        import torch
        from ultralytics.engine.results import Boxes

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("Input frame must be a valid NumPy array.")

        if frame.size == 0:
            raise ValueError("Input frame is empty.")

        if frame.ndim not in (2, 3) or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise ValueError(f"Input frame must be a 2D or 3D image array; got shape {frame.shape}.")

        # 1. Detect people without running the built-in tracker.
        self.last_failure_stage = None
        inference_start = time.perf_counter()
        try:
            result = self.model.predict(
                source=frame,
                classes=[0] if self.cfg.classes is None else self.cfg.classes,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.cfg.imgsz,
                device=self.device,
                verbose=False
            )[0]
        except Exception:
            self.last_failure_stage = "inference"
            self.inference_failures += 1
            raise
        finally:
            self.inference_seconds_total += time.perf_counter() - inference_start
            self.inference_calls += 1
        self.inference_successes += 1

        raw_detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            coordinates = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.int().cpu().numpy()

            height, width = frame.shape[:2]
            for box, score, class_id in zip(
                coordinates, scores, classes
            ):
                x1, y1, x2, y2 = (float(value) for value in box)
                score_f = float(score)
                if not (
                    math.isfinite(x1) and math.isfinite(y1)
                    and math.isfinite(x2) and math.isfinite(y2)
                    and math.isfinite(score_f) and 0.0 < score_f <= 1.0
                ):
                    continue
                x1, x2 = max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))
                y1, y2 = max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                raw_detections.append({
                    "box": [x1, y1, x2, y2],
                    "confidence": score_f,
                    "class_id": int(class_id)
                })

        # 2. Remove duplicate boxes before they reach ByteTrack.
        filtered_detections, removed_detections = (
            self._filter_duplicates(raw_detections)
        )

        self.total_raw_detections += len(raw_detections)
        self.total_kept_detections += len(filtered_detections)
        self.total_removed_detections += len(removed_detections)

        # 3. Convert filtered detections into the Nx6 tensor expected by Boxes.
        if filtered_detections:
            filtered_data = [
                item["box"] + [
                    item["confidence"],
                    float(item["class_id"])
                ]
                for item in filtered_detections
            ]
            filtered_tensor = torch.tensor(
                filtered_data,
                dtype=torch.float32
            )
        else:
            filtered_tensor = torch.empty(
                (0, 6),
                dtype=torch.float32
            )

        # 4. Build the filtered Boxes object.
        filtered_boxes = Boxes(
            filtered_tensor,
            orig_shape=frame.shape[:2]
        )

        # 5. Pass Boxes directly to ByteTrack. Keep tracking failures separate
        # from successful detector calls and let the bridge isolate the camera.
        tracking_start = time.perf_counter()
        self.tracking_calls += 1
        try:
            tracks = self.tracker.update(filtered_boxes, frame)
            self.tracking_updates += 1
        except Exception:
            self.last_failure_stage = "tracking"
            self.tracking_failures += 1
            raise
        finally:
            self.tracking_seconds_total += time.perf_counter() - tracking_start

        # 6. Preserve the output contract used by run_analysis(), rejecting invalid
        #    or duplicate active track IDs within the same camera frame.
        if tracks is None or len(tracks) == 0:
            return []

        by_active_id: dict[int, dict] = {}
        height, width = frame.shape[:2]
        for track in tracks:
            raw_x1, raw_y1, raw_x2, raw_y2 = (float(v) for v in track[:4])
            raw_id = float(track[4])
            confidence = float(track[5])
            if not (
                math.isfinite(raw_x1) and math.isfinite(raw_y1)
                and math.isfinite(raw_x2) and math.isfinite(raw_y2)
                and math.isfinite(raw_id) and math.isfinite(confidence)
            ):
                continue
            track_id = int(raw_id)
            if track_id <= 0 or not (0.0 <= confidence <= 1.0):
                continue
            x1 = max(0, min(width, int(raw_x1)))
            y1 = max(0, min(height, int(raw_y1)))
            x2 = max(0, min(width, int(raw_x2)))
            y2 = max(0, min(height, int(raw_y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            candidate = {
                "id": track_id,
                "box": [x1, y1, x2, y2],
                "conf": confidence,
            }
            existing = by_active_id.get(track_id)
            if existing is None or confidence > existing["conf"]:
                by_active_id[track_id] = candidate

        return list(by_active_id.values())

    def reset(self) -> None:
        """Reset this camera instance's ByteTrack state cleanly (e.g., on reconnect)."""
        self.tracker = self._byte_tracker_class(args=self._tracker_args)
        self.last_failure_stage = None

    def recover_after_inference_failure(self, frame: np.ndarray) -> None:
        """Advance this camera's ByteTrack state with an empty frame.

        Ultralytics BYTETracker accepts an empty ``Boxes`` object (also used
        for ordinary no-detection frames), allowing lost-track aging without
        discarding IDs after one recoverable detector error. If that update
        itself fails, replace only this instance's tracker to avoid retaining
        potentially stale state.
        """
        import torch
        from ultralytics.engine.results import Boxes

        empty_boxes = Boxes(torch.empty((0, 6), dtype=torch.float32), orig_shape=frame.shape[:2])
        started = time.perf_counter()
        self.tracking_calls += 1
        try:
            self.tracker.update(empty_boxes, frame)
            self.tracking_updates += 1
        except Exception:
            self.tracking_failures += 1
            self.tracker = self._byte_tracker_class(args=self._tracker_args)
        finally:
            self.tracking_seconds_total += time.perf_counter() - started

    def get_filter_statistics(self) -> dict:
        return {
            "raw_detections": self.total_raw_detections,
            "kept_detections": self.total_kept_detections,
            "removed_detections": self.total_removed_detections
        }

    def get_performance_statistics(self) -> dict:
        """Return operational counters, not detection-accuracy metrics."""
        stride = max(1, int(getattr(self.cfg, 'stride', 1)))
        track_buffer = int(getattr(self, 'track_buffer_updates', 90))
        return {
            'model_version': getattr(self, 'model_version', Path(self.cfg.model).name),
            'model_sha256': getattr(self, 'model_sha256', None),
            'tracker_config': getattr(self, 'tracker_config_path', getattr(self.cfg, 'tracker_config', 'configs/custom_bytetrack.yaml')),
            'track_buffer_updates': track_buffer,
            'effective_track_buffer_sec_at_25fps': round(track_buffer * stride / FPS_GT, 2),
            'inference_calls': self.inference_calls,
            'inference_successes': self.inference_successes,
            'inference_failures': self.inference_failures,
            'detection_failures': self.inference_failures,
            'inference_seconds_total': round(self.inference_seconds_total, 4),
            'inference_fps': round(self.inference_successes / self.inference_seconds_total, 3)
            if self.inference_seconds_total > 0 else None,
            'tracking_calls': self.tracking_calls,
            'tracking_updates': self.tracking_updates,
            'tracking_failures': self.tracking_failures,
            'tracking_update_failures': self.tracking_failures,
            'tracking_seconds_total': round(self.tracking_seconds_total, 4),
            'raw_detections': self.total_raw_detections,
            'kept_detections': self.total_kept_detections,
            'removed_detections': self.total_removed_detections,
        }


def _normalized_foot(obs: dict) -> Optional[list[float]]:
    box = obs.get('box')
    if not box or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return None
    frame_size = obs.get('frame_size')
    if frame_size and len(frame_size) == 2:
        w, h = float(frame_size[0]), float(frame_size[1])
        if w > 0 and h > 0:
            return [round((x1 + x2) / (2.0 * w), 4), round(y2 / h, 4)]
    if 0.0 <= x1 and x2 <= 1.0 and 0.0 <= y1 and y2 <= 1.0:
        return [round((x1 + x2) / 2.0, 4), round(y2, 4)]
    return None


def summarize_tracklets(observations: list[dict], min_samples=3, max_idle_seconds=3.) -> list[dict]:
    """Split local-ID reuse after long gaps; update observation keys for correct joins.

    Important: local tracker IDs can restart in live sessions. Upstream callers must
    namespace their observations by camera and session.
    """
    if max_idle_seconds <= 0:
        raise ValueError('max_idle_seconds must be positive')
    grouped=defaultdict(list)
    for ob in observations:
        grouped[ob['key']].append(ob)
    summaries=[]
    for original_key, raw_items in grouped.items():
        raw_items.sort(key=lambda r:(r['time'],r['frame']))
        chunks=[[]]
        for ob in raw_items:
            if chunks[-1] and ob['time']-chunks[-1][-1]['time']>max_idle_seconds:
                chunks.append([])
            chunks[-1].append(ob)
        for segment_no, items in enumerate(chunks,1):
            key=original_key if len(chunks)==1 else f'{original_key}:S{segment_no}'
            for ob in items:
                ob['key']=key
            if len(items)<min_samples:
                continue
            features=[o['feature'] for o in items if o.get('feature') is not None]
            early_len=max(3,len(items)//3)
            feats_early=[o['feature'] for o in items[:early_len] if o.get('feature') is not None]
            feats_late=[o['feature'] for o in items[-early_len:] if o.get('feature') is not None]
            def avg(arr):
                if not arr:return None
                vals=np.mean(np.asarray(arr,dtype=np.float32),axis=0)
                norm=np.linalg.norm(vals)
                return (vals/norm).tolist() if norm>0 else None
            unc_values=[float(o['clock_uncertainty_ms']) for o in items if o.get('clock_uncertainty_ms') is not None]
            summaries.append({'key':key,'camera':items[0]['camera'],'local_id':items[0]['local_id'],
                'tracker_epoch':items[0].get('tracker_epoch', 1),
                'start':items[0]['time'],'end':items[-1]['time'],'samples':len(items),
                'mean_conf':round(float(np.mean([o['conf'] for o in items])),3),
                'feature':avg(features),'start_feature':avg(feats_early),'end_feature':avg(feats_late),
                'start_world':items[0].get('world'),'end_world':items[-1].get('world'),
                'start_box':items[0].get('box'),'end_box':items[-1].get('box'),
                'start_foot':_normalized_foot(items[0]),'end_foot':_normalized_foot(items[-1]),
                'clock_uncertainty_ms':max(unc_values) if unc_values else None,
                'start_frame':items[0]['frame'],'end_frame':items[-1]['frame'],
                'thumbnail':items[0].get('thumbnail','')})
    return sorted(summaries,key=lambda r:(r['start'],r['camera'],r['local_id'],r['key']))


def _allowed(a,b,edges):
    if edges is None:return True
    return [a,b] in edges or (a,b) in edges


def link_tracks(
    tracklets: list[dict],
    cfg: Settings,
    *,
    coverage_gaps: Optional[list[dict]] = None,
    camera_clock_uncertainty_ms: Optional[dict[str, float]] = None,
    recording_locators: Optional[dict[str, str]] = None,
) -> tuple[dict, list[dict]]:
    """Conservative time/appearance/topology matching, no identity authentication.

    Delegates to Person 2's `multi_camera_intelligence.associate_track_segments`,
    preserving v1 compatibility while adding clock-uncertainty tolerance,
    coverage-gap awareness, explicit `confirmed`/`rejected`/`uncertain` outcomes,
    and clip evidence references.
    """
    site = load_site(cfg.site_config_path) if cfg.site_config_path else None
    rules = transitions_for(site)
    transition_rules = {
        pair: {
            "min_seconds": rule.min_seconds,
            "max_seconds": rule.max_seconds,
            "overlapping_views": rule.overlapping_views,
        }
        for pair, rule in rules.items()
    } if rules else None
    assoc_cfg = AssociationConfig(
        mode="full",
        appearance_mode="hsv" if cfg.appearance_backend == "hsv" else "onnx",
        confirm_appearance_min=cfg.match_appearance_min,
        confirm_score_min=cfg.match_score_min,
        uncertain_score_min=round(max(0.35, cfg.match_score_min - 0.15), 3),
        ambiguity_margin=cfg.ambiguity_margin,
        max_gap_sec=cfg.max_gap_sec,
        max_world_speed=cfg.max_world_speed,
        allowed_edges=cfg.allowed_edges,
        allow_cross_camera_overlap=cfg.allow_cross_camera_overlap,
        transition_rules=transition_rules,
    )
    result = associate_track_segments(
        tracklets,
        assoc_cfg,
        coverage_gaps=coverage_gaps,
        camera_clock_uncertainty_ms=camera_clock_uncertainty_ms,
        recording_locators=recording_locators,
    )
    # Preserve v1 behavior: physically impossible speed pairs are excluded from candidate rows.
    candidates = [c for c in result["candidates"] if c.get("status") != "rejected_world_speed"]
    return result["mapping"], candidates


def _write_csv(path,rows,fields):
    with open(path,'w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        if rows:writer.writerows(rows)


def _json(obj):
    return json.dumps(obj,ensure_ascii=False,indent=2)


def run_analysis(dataset_root: str | Path, capture: str, cameras: list[str], cfg: Settings,
                 output_root: str | Path, progress: Optional[Callable[[float,str],None]]=None,
                 tracker_factory=None) -> Path:
    """Execute actual offline model inference, plus analytics. Returns run directory.
    Inject tracker_factory to test IO and downstream logic without GPU/YOLO.
    """
    catalog=inspect_dataset(dataset_root)
    if capture not in catalog['captures']:raise ValueError(f'Capture not found: {capture}')
    if not cameras:raise ValueError('Select at least one camera')
    entry=catalog['captures'][capture]
    unknown=[name for name in cameras if name not in entry['videos']]
    if unknown:raise ValueError(f'Missing videos: {unknown}')
    if not (1<=cfg.stride<=50):raise ValueError('stride must be 1-50')
    if cfg.duration_sec<=0:raise ValueError('duration must be positive')
    site=load_site(cfg.site_config_path,cameras) if cfg.site_config_path else None
    run_dir=Path(output_root).resolve() / f'{capture}_{time.strftime("%Y%m%d_%H%M%S")}'
    if run_dir.exists():run_dir=run_dir.with_name(run_dir.name+f'_{time.time_ns()%1000000}')
    run_dir.mkdir(parents=True)
    videos_dir=run_dir/'videos';shots_dir=run_dir/'thumbnails'
    videos_dir.mkdir();shots_dir.mkdir()
    observations=[];occupancy=[];events=[]; camera_stats=[]
    Hs=load_homographies(cfg.calibration_file,cameras)
    if cfg.appearance_backend=='onnx':
        if not cfg.reid_onnx:raise ValueError('An ONNX Re-ID model file is required for this mode.')
        extractor=ReIDOnnx(cfg.reid_onnx)
    elif cfg.appearance_backend=='resnet18':
        extractor=ResNet18Features(cfg.device)
    elif cfg.appearance_backend=='hsv':
        extractor=None
    else:raise ValueError('Unsupported appearance backend')
    zones=cfg.zones or []
    shared_detector_model=None
    for cam_index,cam_name in enumerate(cameras):
        path=Path(entry['videos'][cam_name]);info=safe_video_info(path)
        begin_frame=max(0,int(round(cfg.start_sec*info['fps'])))
        stop_frame=min(info['frames'] or 999999999,begin_frame+int(math.ceil(cfg.duration_sec*info['fps'])))
        if begin_frame>=info['frames']:
            raise ValueError(f'{cam_name}: start time {cfg.start_sec:.2f}s is beyond video length {info["duration"]:.2f}s')
        cap=cv2.VideoCapture(str(path))
        if begin_frame>0:cap.set(cv2.CAP_PROP_POS_FRAMES,begin_frame)
        if tracker_factory:
            tracker=tracker_factory(cam_name,cfg)
        else:
            tracker=YoloTracker(cfg,shared_model=shared_detector_model)
            if shared_detector_model is None:
                shared_detector_model=tracker.model
        processed=0; unique_ids=set();last_crowd=-float('inf');inside_since={};reported=set()
        current=begin_frame
        writer=None
        processing_started=time.perf_counter()
        try:
            while current<stop_frame:
                ok,frame=cap.read()
                if not ok:break
                frame_index=current+1 # frame numbers 1-based like GT
                current+=1
                if (current-begin_frame-1)%cfg.stride!=0:continue
                offset_s = float((cfg.camera_offsets or {}).get(cam_name,0.0))
                ts=round((frame_index-1)/info['fps']+offset_s,3)
                ts_source = 'configured_offset' if offset_s != 0.0 else 'source_pts'
                dets=tracker(frame)
                processed+=1
                active=[];now_inside=set()
                for det in dets:
                    x1,y1,x2,y2=det['box']
                    x1,x2=max(0,x1),min(info['width']-1,x2)
                    y1,y2=max(0,y1),min(info['height']-1,y2)
                    if x2<=x1 or y2<=y1:continue
                    lid=int(det['id']);key=f'{cam_name}:L{lid}'
                    unique_ids.add(key);active.append(key)
                    point=world_point([x1,y1,x2,y2],Hs.get(cam_name))
                    appearance=extractor(frame,[x1,y1,x2,y2]) if extractor else hsv_feature(frame,[x1,y1,x2,y2]);thumb=str(shots_dir/f'{cam_name}_L{lid}.jpg')
                    if not Path(thumb).exists():
                        # Store anonymized torso strip only (omit head by cropping 20%-73%).
                        ylo=y1+int(.20*(y2-y1));yhi=y1+int(.73*(y2-y1))
                        torso=frame[ylo:yhi,x1:x2]
                        if torso.size:cv2.imwrite(thumb,torso,[int(cv2.IMWRITE_JPEG_QUALITY),80])
                    conf_val = round(float(det.get('conf',1.)),3)
                    obs={
                        'camera':cam_name,'camera_id':cam_name,
                        'local_id':lid,'local_track_id':lid,
                        'tracker_epoch':1,
                        'key':key,'track_segment_id':key,
                        'frame':frame_index,'frame_id':frame_index,
                        'time':ts,'frame_timestamp':ts,
                        'timestamp_source':ts_source,
                        'timestamp_uncertainty_ms':None,
                        'box':[x1,y1,x2,y2],'bbox':[x1,y1,x2,y2],
                        'frame_size':[info['width'], info['height']],
                        'conf':conf_val,'confidence':conf_val,
                        'feature':appearance,'world':point,
                        'camera_health_state':'online','coverage_gap_active':False,
                        'thumbnail':str(Path('thumbnails')/f'{cam_name}_L{lid}.jpg'),
                    }
                    observations.append(obs)
                    # Zones are normalized image rectangles for an authorized controlled test.
                    foot_x=(x1+x2)/(2*info['width']);foot_y=y2/info['height']
                    for zone in zones:
                        if zone.get('camera')!=cam_name:continue
                        zx1,zy1,zx2,zy2=map(float,zone['xyxy'])
                        zone_name=str(zone.get('name','zone'))
                        track_zone=(key,zone_name)
                        if zx1<=foot_x<=zx2 and zy1<=foot_y<=zy2:
                            now_inside.add(track_zone)
                            inside_since.setdefault(track_zone,ts)
                            dwell=float(zone.get('dwell_sec',cfg.zone_dwell_sec))
                            if ts-inside_since[track_zone]>=dwell and track_zone not in reported:
                                reported.add(track_zone)
                                events.append({'type':'zone_dwell','time':ts,'camera':cam_name,'track':key,
                                               'description':f'{zone_name}: present for >= {dwell:.1f}s',
                                               'evidence':f'{cam_name}.mp4','severity':'review'})
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(51,210,120),2)
                    cv2.putText(frame,f'L{lid}',(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,(25,235,255),2)
                for tz in list(inside_since):
                    if tz[0].startswith(cam_name+':') and tz not in now_inside:
                        inside_since.pop(tz,None)
                if len(active)>=cfg.crowd_threshold and ts-last_crowd>=cfg.crowd_cooldown_sec:
                    events.append({'type':'occupancy_threshold','time':ts,'camera':cam_name,'track':'',
                                   'description':f'{len(active)} active local tracks (threshold {cfg.crowd_threshold})',
                                   'evidence':f'{cam_name}.mp4','severity':'review'})
                    last_crowd=ts
                occupancy.append({'camera':cam_name,'time':ts,'count':len(active)})
                cv2.putText(frame,f'{cam_name}  t={ts:.1f}s  local={len(active)}',(10,27),
                            cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2)
                if writer is None:
                    codec=cv2.VideoWriter_fourcc(*'mp4v')
                    writer=cv2.VideoWriter(str(videos_dir/f'{cam_name}.mp4'),codec,max(.1,info['fps']/cfg.stride),
                                           (info['width'],info['height']))
                    if not writer.isOpened():raise RuntimeError(f'Cannot create annotated video for {cam_name}')
                writer.write(frame)
                if progress and processed%20==0:
                    total=max(1,(stop_frame-begin_frame)//cfg.stride)
                    progress((cam_index+min(1.,processed/total))/len(cameras), f'{cam_name}: {processed} frames analyzed')
        finally:
            cap.release()
            if writer:
                writer.release()
                _h264_if_possible(videos_dir / f'{cam_name}.mp4')
        processing_seconds=time.perf_counter()-processing_started
        detector_stats=getattr(tracker,'get_performance_statistics',None)
        camera_stats.append({'camera':cam_name,'source':str(path),'fps':info['fps'],
                             'frames_processed':processed,'local_tracks':len(unique_ids),
                             'duration_processed_approx_s':round(processed*cfg.stride/info['fps'],2),
                             'processing_seconds_total':round(processing_seconds,4),
                             'processing_fps':round(processed/processing_seconds,3) if processing_seconds>0 else None,
                             'detector':detector_stats() if callable(detector_stats) else None,
                             'camera_offset_sec':float((cfg.camera_offsets or {}).get(cam_name,0.0)),
                             'annotated_video':str(Path('videos')/f'{cam_name}.mp4') if writer else None})
        if progress:progress((cam_index+1)/len(cameras),f'{cam_name} complete')
    tracks=summarize_tracklets(observations,cfg.min_track_samples,cfg.max_track_idle_sec)
    for o in observations:
        o['track_segment_id'] = o['key']
    rec_locators = {cam: f"videos/{cam}.mp4" for cam in cameras}
    mapping,candidates=link_tracks(tracks,cfg,recording_locators=rec_locators)
    for t in tracks:
        t['global_id']=mapping.get(t['key'],'unmatched')
    # Re-associate local alerts with the correct segment after splitting tracker IDs.
    for event in events:
        eligible=[o for o in observations if o['camera']==event['camera'] and
                  o['time']<=event['time'] and o['key'].split(':S')[0]==event['track']] if event['track'] else []
        if eligible:event['track']=max(eligible,key=lambda x:x['time'])['key']
    events.extend(room_events(tracks,candidates,site))
    predictions=predict_next_cameras(tracks,site)
    # Video display labels are completed *after* global grouping. They are estimates,
    # not verified identities. Separate original annotated files remain available.
    render_global_outputs(run_dir, entry, cameras, cfg, mapping, observations)
    # Save human-readable metadata; deliberately never persist raw appearance embeddings.
    saved_obs=[{k:v for k,v in o.items() if k!='feature'}|{'global_id':mapping.get(o['key'],'unmatched')} for o in observations]
    saved_tracks=[{k:v for k,v in t.items() if k not in ('feature','start_feature','end_feature')} for t in tracks]
    for event in events:
        event['global_id']=mapping.get(event['track'],'unmatched') if event['track'] else ''
        event['review_status']='pending'
    # Person 2 versioned RuleEngine timeline export (additive alongside v1 events.json).
    cam_resolutions = {
        stat['camera']: (safe_video_info(stat['source'])['width'], safe_video_info(stat['source'])['height'])
        for stat in camera_stats
    }
    p2_zone_rules = [
        ZoneDwellRule(
            rule_id=f"zone_dwell_{idx + 1}",
            zone_id=str(z.get('name', f'zone_{idx + 1}')),
            camera_id=str(z['camera']),
            xyxy=tuple(float(v) for v in z['xyxy']),
            dwell_seconds=float(z.get('dwell_sec', cfg.zone_dwell_sec)),
            cooldown_seconds=cfg.crowd_cooldown_sec,
            min_confidence=cfg.conf,
        )
        for idx, z in enumerate(zones)
        if z.get('camera') in cameras
    ]
    p2_occ_rules = [
        AggregateOccupancyRule(
            rule_id=f"aggregate_occupancy_{cam}",
            camera_id=cam,
            threshold=max(1, int(cfg.crowd_threshold)),
            cooldown_seconds=cfg.crowd_cooldown_sec,
            min_confidence=cfg.conf,
        )
        for cam in cameras
    ]
    rule_engine_output = RuleEngine(
        site_id=capture,
        zone_rules=p2_zone_rules,
        occupancy_rules=p2_occ_rules,
        camera_resolutions=cam_resolutions,
        recording_locators=rec_locators,
    ).evaluate(
        observations,
        now_unix=time.time(),
        association_result={"mapping": mapping, "candidates": candidates},
    )
    summary={'schema_version':2,'product_version':'1.0','capture':capture,'dataset_root':catalog['root'],
        'cameras':cameras,'settings':asdict(cfg),'camera_stats':camera_stats,
        'statistics':{'observations':len(saved_obs),'tracklets':len(tracks),
          'global_tracks':len(set(mapping.values())),'candidate_pairs':len(candidates),
          'linked_pairs':sum(c['status'] in ('linked','linked_existing') for c in candidates),
          'confirmed_candidates':sum(c.get('outcome')=='confirmed' for c in candidates),
          'uncertain_candidates':sum(c.get('outcome')=='uncertain' for c in candidates),
          'rejected_candidates':sum(c.get('outcome')=='rejected' for c in candidates),
          'events':len(events),'rule_events':rule_engine_output['summary']['total_events'],
          'topology_predictions':len(predictions)},
        'rule_engine_summary': rule_engine_output['summary'],
        'appearance_backend':{'hsv':'HSV torso clothing histogram', 'onnx':'ONNX pretrained person Re-ID embeddings (user supplied)','resnet18':'ImageNet ResNet18 pretrained appearance embeddings (NOT person-ReID trained)'}[cfg.appearance_backend],
        'limitations':[{'hsv':'Appearance matching is HSV clothing histogram, NOT a trained person Re-ID model.', 'onnx':'Appearance matching uses user-supplied pretrained ONNX person embeddings; preprocessing must be verified.', 'resnet18':'Appearance matching uses ImageNet ResNet18 embeddings, NOT a specialized person Re-ID model.'}[cfg.appearance_backend],
                       'Link scores are heuristic, not calibrated probabilities or accuracy.',
                       'CITIC MOT ground truth contains world position but no per-camera person boxes.',
                       'No automatic ID accuracy metric can be inferred without additional association labels.',
                       'Camera time zero alignment must be checked against timesyncs.csv; offsets default to zero.',
                       'Physical room map and travel constraints must be explicitly provided; never inferred from camera names.',
                       'All room and security events require human review; no authorization status can be inferred from pixels.',
                       'Offline dataset application; no deployed VMS, SIEM, RBAC, SOC integration.']}
    (run_dir/'summary.json').write_text(_json(summary),encoding='utf-8')
    (run_dir/'observations.json').write_text(_json(saved_obs),encoding='utf-8')
    (run_dir/'tracklets.json').write_text(_json(saved_tracks),encoding='utf-8')
    (run_dir/'candidates.json').write_text(_json(candidates),encoding='utf-8')
    (run_dir/'events.json').write_text(_json(events),encoding='utf-8')
    (run_dir/'rule_events.json').write_text(_json(rule_engine_output['events']),encoding='utf-8')
    (run_dir/'predictions.json').write_text(_json(predictions),encoding='utf-8')
    _write_csv(run_dir/'observations.csv',saved_obs,
               ['camera','local_id','key','frame','time','box','conf','world','global_id','thumbnail'])
    _write_csv(run_dir/'tracklets.csv',saved_tracks,
               ['key','camera','local_id','start','end','samples','mean_conf','start_world','end_world','start_frame','end_frame','global_id','thumbnail'])
    _write_csv(run_dir/'candidates.csv',candidates,
               ['source','target','camera_from','camera_to','appearance','time_score','gap_seconds',
                'overlap_seconds','clock_uncertainty_ms','coverage_gap_overlapping','world_distance',
                'score','eligible','outcome','status','topology_verified','identity_verified'])
    _write_csv(run_dir/'predictions.csv',predictions,
               ['global_id','last_camera','possible_next_camera','earliest_time','latest_time','type','note'])
    _write_csv(run_dir/'events.csv',events,
               ['type','time','camera','track','global_id','description','evidence','severity','review_status','room_from','room_to','reason','identity_verified'])
    _write_csv(run_dir/'occupancy.csv',occupancy,['camera','time','count'])
    if progress:progress(1.0,'Analysis and export complete')
    return run_dir


def load_run(run_dir: str | Path):
    directory=Path(run_dir)
    names=['summary','observations','tracklets','candidates','events']
    result={name:json.loads((directory/f'{name}.json').read_text(encoding='utf-8')) for name in names}
    predictions=directory/'predictions.json'
    result['predictions']=json.loads(predictions.read_text(encoding='utf8')) if predictions.exists() else []
    result['path']=directory
    return result


def zip_run(run_dir: str | Path,include_videos=False) -> bytes:
    import io, zipfile
    buf=io.BytesIO();root=Path(run_dir)
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.is_file() and (include_videos or f.suffix!='.mp4'):
                z.write(f,f.relative_to(root))
    return buf.getvalue()


def _h264_if_possible(path: Path) -> bool:
    """Convert OpenCV mp4v recording to browser-compatible H.264 using imageio-ffmpeg.
    If unavailable, leave the MP4 usable with desktop players; never imply success.
    """
    import subprocess
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError):
        import shutil
        ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg: return False
    tmp = path.with_name(path.stem + '.browser.mp4')
    try:
        proc = subprocess.run([str(ffmpeg),'-nostdin','-loglevel','error','-y','-i',str(path),
             '-c:v','libx264','-preset','veryfast','-crf','27','-pix_fmt','yuv420p',
             '-movflags','+faststart',str(tmp)],capture_output=True,timeout=180)
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(path)
            return True
    except (OSError,subprocess.TimeoutExpired): pass
    tmp.unlink(missing_ok=True)
    return False


def render_global_outputs(run_dir, entry, cameras, cfg, mapping, observations):
    """Export usable global-ID overlay footage and 3-view synchronized montage.
    No identity inference is performed here; draws the already estimated mapping.
    """
    global_dir=run_dir/'videos_global'
    global_dir.mkdir(exist_ok=True)
    obs_index=defaultdict(list)
    for obs in observations:
        obs_index[(obs['camera'],obs['frame'])].append(obs)
    generated=[]
    display_w, display_h=640,360
    for camera in cameras:
        input_path=entry['videos'][camera]
        info=safe_video_info(input_path)
        start=max(0,int(round(cfg.start_sec*info['fps'])))
        end=min(info['frames'],start+int(math.ceil(cfg.duration_sec*info['fps'])))
        src=cv2.VideoCapture(input_path)
        src.set(cv2.CAP_PROP_POS_FRAMES,start)
        output_path=global_dir/f'{camera}.mp4'
        writer=cv2.VideoWriter(str(output_path),cv2.VideoWriter_fourcc(*'mp4v'),
                               max(.1,info['fps']/cfg.stride),(display_w,display_h))
        if not writer.isOpened():
            src.release()
            raise RuntimeError(f'Cannot write global overlay video: {output_path}')
        frame_idx=start
        count=0
        try:
            while frame_idx<end:
                success, frame=src.read()
                if not success: break
                current=frame_idx+1
                frame_idx+=1
                if (current-start-1)%cfg.stride: continue
                resized=cv2.resize(frame,(display_w,display_h),interpolation=cv2.INTER_AREA)
                sx=display_w/info['width']; sy=display_h/info['height']
                for item in obs_index.get((camera,current),[]):
                    x1,y1,x2,y2=item['box'];lid=item['local_id']
                    box=(int(x1*sx),int(y1*sy),int(x2*sx),int(y2*sy))
                    gid=mapping.get(item['key'],'?')
                    cv2.rectangle(resized,box[:2],box[2:],(42,215,85),2)
                    cv2.putText(resized,f'{gid}  L{lid}  (unverified)',
                       (box[0],max(19,box[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.47,(0,228,255),2)
                rel=(current-1)/info['fps']+float((cfg.camera_offsets or {}).get(camera,0.))
                cv2.rectangle(resized,(0,0),(display_w,28),(17,25,42),-1)
                cv2.putText(resized,f'{camera}   aligned time {rel:06.1f}s   ESTIMATED Global IDs',
                            (8,19),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1)
                writer.write(resized);count+=1
        finally:
            src.release();writer.release()
        if count:
            _h264_if_possible(output_path)
            generated.append(output_path)
    if len(generated)>1:
        # Create an actual time-aligned montage: offset-specific trimming to the
        # intersection of all camera recording timelines. Never claim alignment
        # when no common global-time window exists.
        streams=[]
        for camera, path in zip(cameras, generated):
            source_info=safe_video_info(entry['videos'][camera])
            output_info=safe_video_info(path)
            aligned_start=cfg.start_sec+float((cfg.camera_offsets or {}).get(camera,0.))
            streams.append({'camera':camera,'path':path,'fps':output_info['fps'],
                            'frames':output_info['frames'],'aligned_start':aligned_start,
                            'aligned_end':aligned_start+output_info['duration']})
        begin=max(s['aligned_start'] for s in streams)
        end=min(s['aligned_end'] for s in streams)
        if end<=begin:
            (run_dir/'montage_warning.txt').write_text(
                'No common time interval after applying camera offsets. Montage skipped.',encoding='utf8')
            return
        tile_cols=3;tile_rows=math.ceil(len(streams)/tile_cols)
        cell_w,cell_h=480,270
        fps=min(12.,min(s['fps'] for s in streams))
        total_frames=max(1,int(math.floor((end-begin)*fps)))
        captures=[cv2.VideoCapture(str(s['path'])) for s in streams]
        positions=[-1]*len(streams)
        montage=run_dir/'multi_camera_monitor.mp4'
        writer=cv2.VideoWriter(str(montage),cv2.VideoWriter_fourcc(*'mp4v'),fps,
                               (cell_w*tile_cols,cell_h*tile_rows))
        try:
            if not writer.isOpened():raise RuntimeError('Could not create synchronized montage')
            for n in range(total_frames):
                global_t=begin+n/fps
                canvas=np.zeros((cell_h*tile_rows,cell_w*tile_cols,3),dtype=np.uint8)
                for j, stream in enumerate(streams):
                    target=int(round((global_t-stream['aligned_start'])*stream['fps']))
                    if target<0 or target>=stream['frames']:continue
                    frame=None
                    while positions[j]<target:
                        ok,next_frame=captures[j].read()
                        positions[j]+=1
                        if not ok:break
                        frame=next_frame
                    if frame is None:
                        # Important when higher output fps requests same frame.
                        if positions[j]==target and 'last_frame' in stream:
                            frame=stream['last_frame']
                        else:continue
                    stream['last_frame']=frame
                    tile=cv2.resize(frame,(cell_w,cell_h))
                    y=(j//tile_cols)*cell_h;x=(j%tile_cols)*cell_w
                    canvas[y:y+cell_h,x:x+cell_w]=tile
                writer.write(canvas)
        finally:
            writer.release()
            for capture in captures:capture.release()
        _h264_if_possible(montage)
