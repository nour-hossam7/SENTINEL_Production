"""Person 1 Evaluation & Integrity Module: Detection Accuracy, Single-Camera MOT, and Model Hashing.

Provides scientifically rigorous, reproducible evaluators for:
  - Model weight SHA-256 verification against ``configs/model_manifest.json``.
  - Image-space person detection accuracy (Precision, Recall, F1, AP@0.5 / mAP@0.5,
    mAP@0.5:0.95, FPR, FNR, TP/FP/FN, inference latency percentiles, FPS).
  - Single-camera multi-object tracking accuracy (MOTA, MOTP, IDF1, HOTA, DetA,
    AssA, LocA, ID Switches, Track Fragmentation, Mostly Tracked, Mostly Lost).
  - Strict annotation loaders (COCO JSON and 2D MOT CSV) that explicitly reject
    world-coordinate-only MOT15 files (where ``bb_left == -1`` or box size <= 0)
    so metrics are never fabricated from incompatible ground truth.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np


COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.50 + 0.05 * i, 2) for i in range(10)
)
HOTA_ALPHAS: tuple[float, ...] = tuple(
    round(0.05 * i, 2) for i in range(1, 20)
)


def compute_file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return uppercase SHA-256 hex digest for a local file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for hashing: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fp:
        while True:
            chunk = fp.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between ``[N, 4]`` and ``[M, 4]`` xyxy boxes."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _solve_max_weight_matching(weights: np.ndarray) -> list[tuple[int, int, float]]:
    """Return optimal one-to-one (row, col, weight) pairs for positive entries."""
    if weights.size == 0:
        return []
    max_val = float(weights.max())
    if max_val <= 0.0:
        return []
    n_rows, n_cols = weights.shape
    try:
        import lap

        cost = (max_val - weights).astype(np.float64)
        # Disallow zero-weight pairs by giving them cost strictly larger than max_val.
        cost = np.where(weights > 0.0, cost, max_val + 1e6)
        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=max_val + 0.5)
        pairs = []
        for r, c in enumerate(x):
            if c >= 0 and weights[r, c] > 0.0:
                pairs.append((int(r), int(c), float(weights[r, c])))
        return pairs
    except ImportError:
        pairs = []
        used_r: set[int] = set()
        used_c: set[int] = set()
        for idx in np.argsort(-weights, axis=None):
            r, c = divmod(int(idx), n_cols)
            w = float(weights[r, c])
            if w <= 0.0:
                break
            if r in used_r or c in used_c:
                continue
            used_r.add(r)
            used_c.add(c)
            pairs.append((r, c, w))
        return pairs


def load_coco_person_annotations(
    path: str | Path,
    *,
    person_category_name: str = "person",
) -> dict[str, Any]:
    """Load COCO-format JSON annotations filtered to the person category.

    Returns ``{"format": "coco_json", "dataset_path": ..., "frames": {image_id: [{"box": [x1,y1,x2,y2], ...}]}}``.
    """
    ann_path = Path(path)
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")
    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "annotations" not in payload or "images" not in payload:
        raise ValueError("Invalid COCO JSON: expected top-level 'images' and 'annotations' keys.")

    categories = payload.get("categories") or []
    person_cat_ids = {
        int(c["id"])
        for c in categories
        if isinstance(c, dict) and str(c.get("name", "")).strip().lower() == person_category_name.lower()
    }
    if not person_cat_ids and not categories:
        # Single-class COCO exports sometimes omit categories and use category_id 1 or 0.
        person_cat_ids = {0, 1}

    frames: dict[int, list[dict[str, Any]]] = {}
    image_meta: dict[int, dict[str, Any]] = {}
    for img in payload.get("images", []):
        img_id = int(img["id"])
        frames[img_id] = []
        image_meta[img_id] = {
            "id": img_id,
            "file_name": img.get("file_name"),
            "width": img.get("width"),
            "height": img.get("height"),
        }

    valid_boxes = 0
    for ann in payload.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        cat_id = int(ann.get("category_id", -1))
        if person_cat_ids and cat_id not in person_cat_ids:
            continue
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = (float(v) for v in bbox)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
            continue
        if w <= 0.0 or h <= 0.0:
            continue
        img_id = int(ann["image_id"])
        frames.setdefault(img_id, []).append({
            "box": [x, y, x + w, y + h],
            "id": ann.get("track_id", ann.get("id")),
        })
        valid_boxes += 1

    return {
        "format": "coco_json",
        "dataset_path": str(ann_path),
        "num_frames": len(frames),
        "num_boxes": valid_boxes,
        "images": image_meta,
        "frames": frames,
    }


def load_mot2d_annotations(path: str | Path) -> dict[str, Any]:
    """Load 2D image-space MOTChallenge CSV/TXT annotations: ``frame,id,x,y,w,h[,conf,...]``.

    Explicitly rejects world-coordinate-only MOT15 files (such as CITIC ``capture*_gt.mot.txt``)
    whose bounding-box columns are ``-1`` or non-positive so accuracy metrics are never fabricated.
    """
    ann_path = Path(path)
    if not ann_path.is_file():
        raise FileNotFoundError(f"MOT annotation file not found: {ann_path}")

    frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
    total_rows = 0
    invalid_box_rows = 0

    with ann_path.open("r", encoding="utf-8-sig", newline="") as fp:
        for line_no, row in enumerate(csv.reader(fp), start=1):
            if not row or row[0].strip().startswith("#"):
                continue
            if len(row) < 6:
                raise ValueError(f"Invalid MOT2D line {line_no}: expected at least 6 columns.")
            total_rows += 1
            frame_id = int(float(row[0]))
            track_id = int(float(row[1]))
            x, y, w, h = (float(row[2]), float(row[3]), float(row[4]), float(row[5]))
            # MOTChallenge convention: column 7 (index 6) == 0 means ignore region.
            if len(row) >= 7:
                try:
                    if float(row[6]) == 0.0:
                        continue
                except ValueError:
                    pass
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
                invalid_box_rows += 1
                continue
            if w <= 0.0 or h <= 0.0 or x < -1e3 or y < -1e3:
                invalid_box_rows += 1
                continue
            frames[frame_id].append({
                "id": track_id,
                "box": [x, y, x + w, y + h],
            })

    valid_boxes = sum(len(v) for v in frames.values())
    if total_rows > 0 and valid_boxes == 0:
        raise ValueError(
            f"Annotation file '{ann_path.name}' contains {total_rows} rows but 0 valid 2D image "
            "bounding boxes (e.g., world-coordinate-only MOT15 with bb_left/w/h == -1). "
            "Image-space detection/tracking accuracy cannot be computed from world-only GT."
        )

    return {
        "format": "mot2d_csv",
        "dataset_path": str(ann_path),
        "num_frames": len(frames),
        "num_boxes": valid_boxes,
        "skipped_invalid_rows": invalid_box_rows,
        "frames": dict(frames),
    }


def load_annotations_auto(path: str | Path) -> dict[str, Any]:
    """Detect COCO JSON vs. MOT2D CSV by extension and load validated 2D boxes."""
    ann_path = Path(path)
    if ann_path.suffix.lower() == ".json":
        return load_coco_person_annotations(ann_path)
    return load_mot2d_annotations(ann_path)


def _compute_ap_at_iou(
    predictions_by_frame: dict[Any, list[dict[str, Any]]],
    gt_by_frame: dict[Any, list[dict[str, Any]]],
    iou_threshold: float,
) -> dict[str, Any]:
    """Compute COCO-style 101-point interpolated AP plus exact TP/FP/FN at one IoU threshold."""
    gt_boxes_map: dict[Any, np.ndarray] = {}
    gt_matched_map: dict[Any, np.ndarray] = {}
    total_gt = 0
    for frame_id, items in gt_by_frame.items():
        if items:
            boxes = np.asarray([it["box"] for it in items], dtype=np.float64).reshape(-1, 4)
            gt_boxes_map[frame_id] = boxes
            gt_matched_map[frame_id] = np.zeros(len(boxes), dtype=bool)
            total_gt += len(boxes)
        else:
            gt_boxes_map[frame_id] = np.zeros((0, 4), dtype=np.float64)
            gt_matched_map[frame_id] = np.zeros(0, dtype=bool)

    flat_preds: list[tuple[float, Any, np.ndarray]] = []
    for frame_id, items in predictions_by_frame.items():
        for it in items:
            conf = float(it.get("conf", it.get("confidence", 1.0)))
            box = np.asarray(it["box"], dtype=np.float64).reshape(4)
            flat_preds.append((conf, frame_id, box))

    # Deterministic descending confidence sort (tie-break by frame_id string).
    flat_preds.sort(key=lambda item: (-item[0], str(item[1])))

    tp_flags = np.zeros(len(flat_preds), dtype=np.float64)
    fp_flags = np.zeros(len(flat_preds), dtype=np.float64)

    for idx, (_conf, frame_id, pred_box) in enumerate(flat_preds):
        gt_boxes = gt_boxes_map.get(frame_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fp_flags[idx] = 1.0
            continue
        ious = box_iou_matrix(pred_box[None, :], gt_boxes)[0]
        matched_flags = gt_matched_map[frame_id]
        available_ious = np.where(~matched_flags, ious, -1.0)
        best_gt = int(np.argmax(available_ious))
        if available_ious[best_gt] >= iou_threshold:
            matched_flags[best_gt] = True
            tp_flags[idx] = 1.0
        else:
            fp_flags[idx] = 1.0

    tp = int(tp_flags.sum())
    fp = int(fp_flags.sum())
    fn = max(0, total_gt - tp)

    if total_gt == 0:
        ap = None
    elif len(flat_preds) == 0:
        ap = 0.0
    else:
        cum_tp = np.cumsum(tp_flags)
        cum_fp = np.cumsum(fp_flags)
        recalls = cum_tp / float(total_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        # 101-point COCO interpolation.
        recall_grid = np.linspace(0.0, 1.0, 101)
        interp_prec = []
        for r in recall_grid:
            mask = recalls >= r
            interp_prec.append(float(precisions[mask].max()) if np.any(mask) else 0.0)
        ap = float(np.mean(interp_prec))

    return {"tp": tp, "fp": fp, "fn": fn, "total_gt": total_gt, "ap": ap}


def evaluate_detections(
    predictions_by_frame: dict[Any, list[dict[str, Any]]],
    gt_by_frame: dict[Any, list[dict[str, Any]]],
    *,
    iou_thresholds: tuple[float, ...] = COCO_IOU_THRESHOLDS,
    primary_iou: float = 0.5,
    latencies_sec: Optional[list[float]] = None,
) -> dict[str, Any]:
    """Compute detection Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, FPR, FNR, and latency.

    Never fabricates accuracy metrics when ``gt_by_frame`` is empty.
    """
    all_frames = sorted(set(gt_by_frame.keys()) | set(predictions_by_frame.keys()), key=str)
    total_gt = sum(len(gt_by_frame.get(f, [])) for f in all_frames)
    total_preds = sum(len(predictions_by_frame.get(f, [])) for f in all_frames)

    latency_stats: dict[str, Optional[float]] = {
        "mean_latency_ms": None,
        "median_latency_ms": None,
        "p95_latency_ms": None,
        "fps": None,
    }
    if latencies_sec:
        valid_lat = [float(x) for x in latencies_sec if math.isfinite(float(x)) and float(x) >= 0.0]
        if valid_lat:
            total_t = sum(valid_lat)
            latency_stats = {
                "mean_latency_ms": round(float(np.mean(valid_lat)) * 1000.0, 3),
                "median_latency_ms": round(float(np.median(valid_lat)) * 1000.0, 3),
                "p95_latency_ms": round(float(np.percentile(valid_lat, 95)) * 1000.0, 3),
                "fps": round(len(valid_lat) / total_t, 3) if total_t > 0.0 else None,
            }

    if not all_frames or (not gt_by_frame):
        return {
            "evaluated_frames": len(all_frames),
            "total_gt_boxes": total_gt,
            "total_predicted_boxes": total_preds,
            "primary_iou": primary_iou,
            "tp": 0,
            "fp": total_preds,
            "fn": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "map_50": None,
            "map_50_95": None,
            "false_positive_rate_per_frame": None,
            "false_positive_rate_negative_frames": None,
            "false_negative_rate": None,
            "ap_by_iou": {},
            **latency_stats,
            "status": "no_ground_truth",
        }

    primary = _compute_ap_at_iou(predictions_by_frame, gt_by_frame, primary_iou)
    tp, fp, fn = primary["tp"], primary["fp"], primary["fn"]

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if total_gt == 0 else 0.0)
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (recall is not None and (precision + recall) > 0.0)
        else (0.0 if recall is not None else None)
    )
    fnr = (fn / total_gt) if total_gt > 0 else None
    fpr_per_frame = fp / len(all_frames) if all_frames else None

    negative_frames = [f for f in all_frames if len(gt_by_frame.get(f, [])) == 0]
    if negative_frames:
        neg_with_fp = sum(1 for f in negative_frames if len(predictions_by_frame.get(f, [])) > 0)
        fpr_negative_frames: Optional[float] = neg_with_fp / len(negative_frames)
    else:
        fpr_negative_frames = None

    ap_by_iou: dict[str, Optional[float]] = {}
    valid_aps: list[float] = []
    for thr in iou_thresholds:
        res = _compute_ap_at_iou(predictions_by_frame, gt_by_frame, thr)
        ap_val = res["ap"]
        ap_by_iou[f"{thr:.2f}"] = round(ap_val, 4) if ap_val is not None else None
        if ap_val is not None:
            valid_aps.append(ap_val)

    map_50 = ap_by_iou.get("0.50")
    if map_50 is None and primary["ap"] is not None and abs(primary_iou - 0.5) < 1e-6:
        map_50 = round(primary["ap"], 4)
    map_50_95 = round(float(np.mean(valid_aps)), 4) if valid_aps else None

    return {
        "evaluated_frames": len(all_frames),
        "total_gt_boxes": total_gt,
        "total_predicted_boxes": total_preds,
        "primary_iou": primary_iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "map_50": map_50,
        "map_50_95": map_50_95,
        "false_positive_rate_per_frame": round(fpr_per_frame, 4) if fpr_per_frame is not None else None,
        "false_positive_rate_negative_frames": (
            round(fpr_negative_frames, 4) if fpr_negative_frames is not None else None
        ),
        "false_negative_rate": round(fnr, 4) if fnr is not None else None,
        "ap_by_iou": ap_by_iou,
        **latency_stats,
        "status": "evaluated",
    }


def _evaluate_hota_at_alpha(
    frames: list[Any],
    predictions_by_frame: dict[Any, list[dict[str, Any]]],
    gt_by_frame: dict[Any, list[dict[str, Any]]],
    alpha: float,
) -> tuple[float, float, float, float]:
    """Compute (HOTA, DetA, AssA, LocA) at a single IoU threshold ``alpha`` (Luiten et al. 2021)."""
    tpa: dict[tuple[Any, Any], int] = defaultdict(int)
    gt_id_counts: dict[Any, int] = defaultdict(int)
    pred_id_counts: dict[Any, int] = defaultdict(int)
    frame_matches: list[tuple[Any, Any, float]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for frame_id in frames:
        gts = gt_by_frame.get(frame_id, [])
        preds = predictions_by_frame.get(frame_id, [])
        for g in gts:
            gt_id_counts[g["id"]] += 1
        for p in preds:
            pred_id_counts[p["id"]] += 1
        if not gts and not preds:
            continue
        if not gts:
            total_fp += len(preds)
            continue
        if not preds:
            total_fn += len(gts)
            continue
        gt_boxes = np.asarray([g["box"] for g in gts], dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.asarray([p["box"] for p in preds], dtype=np.float64).reshape(-1, 4)
        ious = box_iou_matrix(gt_boxes, pred_boxes)
        gated = np.where(ious >= alpha, ious, 0.0)
        matches = _solve_max_weight_matching(gated)
        total_tp += len(matches)
        total_fp += len(preds) - len(matches)
        total_fn += len(gts) - len(matches)
        for r, c, iou_val in matches:
            gid = gts[r]["id"]
            pid = preds[c]["id"]
            tpa[(gid, pid)] += 1
            frame_matches.append((gid, pid, iou_val))

    det_denom = total_tp + total_fp + total_fn
    deta = (total_tp / det_denom) if det_denom > 0 else 0.0
    if total_tp == 0:
        return 0.0, deta, 0.0, 0.0

    ass_scores = []
    loc_scores = []
    for gid, pid, iou_val in frame_matches:
        tp_pair = tpa[(gid, pid)]
        fn_pair = gt_id_counts[gid] - tp_pair
        fp_pair = pred_id_counts[pid] - tp_pair
        denom = tp_pair + fn_pair + fp_pair
        ass_scores.append(tp_pair / denom if denom > 0 else 0.0)
        loc_scores.append(iou_val)

    assa = float(np.mean(ass_scores))
    loca = float(np.mean(loc_scores))
    hota = math.sqrt(max(0.0, deta * assa))
    return hota, deta, assa, loca


def evaluate_single_camera_tracking(
    predictions_by_frame: dict[Any, list[dict[str, Any]]],
    gt_by_frame: dict[Any, list[dict[str, Any]]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute MOTA, MOTP, IDF1, HOTA, ID Switches, Fragmentation, MT, and ML.

    Inputs map ``frame_id -> [{"id": int|str, "box": [x1, y1, x2, y2]}]``.
    Returns explicit ``null`` metrics when ground truth is absent or empty.
    """
    frames = sorted(set(gt_by_frame.keys()) | set(predictions_by_frame.keys()))
    total_gt = sum(len(gt_by_frame.get(f, [])) for f in frames)
    total_preds = sum(len(predictions_by_frame.get(f, [])) for f in frames)

    if not frames or total_gt == 0:
        return {
            "evaluated_frames": len(frames),
            "total_gt_objects": total_gt,
            "total_pred_objects": total_preds,
            "iou_threshold": iou_threshold,
            "mota": None,
            "motp": None,
            "idf1": None,
            "idp": None,
            "idr": None,
            "hota": None,
            "deta": None,
            "assa": None,
            "loca": None,
            "tp": 0,
            "fp": total_preds,
            "fn": 0,
            "id_switches": 0,
            "track_fragmentations": 0,
            "gt_tracks": 0,
            "mostly_tracked": 0,
            "partially_tracked": 0,
            "mostly_lost": 0,
            "status": "no_ground_truth",
        }

    tp = 0
    fp = 0
    fn = 0
    id_switches = 0
    fragmentations = 0
    iou_sum = 0.0

    last_matched_pred: dict[Any, Any] = {}
    was_tracked_prev_obs: dict[Any, bool] = {}
    gt_total_frames: dict[Any, int] = defaultdict(int)
    gt_matched_frames: dict[Any, int] = defaultdict(int)
    cooccurrence: dict[tuple[Any, Any], int] = defaultdict(int)
    gt_ids_set: set[Any] = set()
    pred_ids_set: set[Any] = set()

    for frame_id in frames:
        gts = gt_by_frame.get(frame_id, [])
        preds = predictions_by_frame.get(frame_id, [])
        for g in gts:
            gt_ids_set.add(g["id"])
            gt_total_frames[g["id"]] += 1
        for p in preds:
            pred_ids_set.add(p["id"])

        matched_gt_to_pred: dict[Any, tuple[Any, float]] = {}
        if gts and preds:
            gt_boxes = np.asarray([g["box"] for g in gts], dtype=np.float64).reshape(-1, 4)
            pred_boxes = np.asarray([p["box"] for p in preds], dtype=np.float64).reshape(-1, 4)
            ious = box_iou_matrix(gt_boxes, pred_boxes)
            gated = np.where(ious >= iou_threshold, ious, 0.0)
            # Small tie-break bonus for preserving previous frame's GT->Pred ID assignment (CLEAR MOT).
            weights = gated.copy()
            for r, g in enumerate(gts):
                prev_p = last_matched_pred.get(g["id"])
                if prev_p is not None:
                    for c, p in enumerate(preds):
                        if p["id"] == prev_p and weights[r, c] > 0.0:
                            weights[r, c] += 1e-4
            matches = _solve_max_weight_matching(weights)
            for r, c, _w in matches:
                gid = gts[r]["id"]
                pid = preds[c]["id"]
                matched_gt_to_pred[gid] = (pid, float(ious[r, c]))

        tp += len(matched_gt_to_pred)
        fp += len(preds) - len(matched_gt_to_pred)
        fn += len(gts) - len(matched_gt_to_pred)

        for g in gts:
            gid = g["id"]
            if gid in matched_gt_to_pred:
                pid, iou_val = matched_gt_to_pred[gid]
                iou_sum += iou_val
                gt_matched_frames[gid] += 1
                cooccurrence[(gid, pid)] += 1
                if gid in last_matched_pred and last_matched_pred[gid] != pid:
                    id_switches += 1
                if gid in was_tracked_prev_obs and not was_tracked_prev_obs[gid]:
                    fragmentations += 1
                last_matched_pred[gid] = pid
                was_tracked_prev_obs[gid] = True
            else:
                if gid in was_tracked_prev_obs:
                    was_tracked_prev_obs[gid] = False

    mota = 1.0 - (fn + fp + id_switches) / float(total_gt)
    motp = (iou_sum / tp) if tp > 0 else 0.0

    # Global IDF1 via optimal bipartite matching on (gt_id, pred_id) co-occurrence counts.
    gt_list = sorted(gt_ids_set, key=str)
    pred_list = sorted(pred_ids_set, key=str)
    gt_idx = {g: i for i, g in enumerate(gt_list)}
    pred_idx = {p: i for i, p in enumerate(pred_list)}
    w_mat = np.zeros((len(gt_list), len(pred_list)), dtype=np.float64)
    for (gid, pid), cnt in cooccurrence.items():
        w_mat[gt_idx[gid], pred_idx[pid]] = float(cnt)
    id_matches = _solve_max_weight_matching(w_mat)
    idtp = int(round(sum(w for _, _, w in id_matches)))
    idfp = max(0, total_preds - idtp)
    idfn = max(0, total_gt - idtp)
    idp = (idtp / (idtp + idfp)) if (idtp + idfp) > 0 else 0.0
    idr = (idtp / (idtp + idfn)) if (idtp + idfn) > 0 else 0.0
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else 0.0

    # Mostly Tracked (>=80%), Partially Tracked (20%-80%), Mostly Lost (<20%).
    mt = pt = ml = 0
    for gid, total_f in gt_total_frames.items():
        ratio = gt_matched_frames.get(gid, 0) / float(total_f)
        if ratio >= 0.80:
            mt += 1
        elif ratio < 0.20:
            ml += 1
        else:
            pt += 1

    # Multi-alpha HOTA sweep.
    hota_vals, deta_vals, assa_vals, loca_vals = [], [], [], []
    for alpha in HOTA_ALPHAS:
        h, d, a, l = _evaluate_hota_at_alpha(frames, predictions_by_frame, gt_by_frame, alpha)
        hota_vals.append(h)
        deta_vals.append(d)
        assa_vals.append(a)
        if l > 0.0:
            loca_vals.append(l)

    return {
        "evaluated_frames": len(frames),
        "total_gt_objects": total_gt,
        "total_pred_objects": total_preds,
        "iou_threshold": iou_threshold,
        "mota": round(mota, 4),
        "motp": round(motp, 4),
        "idf1": round(idf1, 4),
        "idp": round(idp, 4),
        "idr": round(idr, 4),
        "hota": round(float(np.mean(hota_vals)), 4),
        "deta": round(float(np.mean(deta_vals)), 4),
        "assa": round(float(np.mean(assa_vals)), 4),
        "loca": round(float(np.mean(loca_vals)), 4) if loca_vals else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switches": id_switches,
        "track_fragmentations": fragmentations,
        "gt_tracks": len(gt_total_frames),
        "mostly_tracked": mt,
        "partially_tracked": pt,
        "mostly_lost": ml,
        "status": "evaluated",
    }
