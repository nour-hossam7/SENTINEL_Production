"""Optional local preflight: python validate_setup.py [data\\CITIC]"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from citic_core import inspect_dataset, safe_video_info, read_gt


def verify_model_manifest(root: Path = PROJECT_ROOT) -> list[dict]:
    """Verify local model files against configs/model_manifest.json."""
    manifest_path = root / "configs" / "model_manifest.json"
    if not manifest_path.is_file():
        return [{"id": "manifest", "ok": False, "detail": f"Missing {manifest_path}"}]
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = []
    for entry in payload.get("models", []):
        model_path = root / entry["path"]
        if not model_path.is_file():
            results.append({
                "id": entry["id"],
                "ok": False,
                "detail": f"Missing weights: {model_path}",
            })
            continue
        actual_size = model_path.stat().st_size
        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest().upper()
        expected_sha = str(entry.get("sha256", "")).upper()
        expected_size = entry.get("size_bytes")
        ok = (actual_sha == expected_sha) and (expected_size is None or actual_size == expected_size)
        detail = (
            f"SHA-256 verified ({actual_size} bytes, license: {entry.get('license', 'unspecified')})"
            if ok
            else f"Checksum/size mismatch (got {actual_size} B / {actual_sha[:16]}...)"
        )
        results.append({"id": entry["id"], "ok": ok, "detail": detail})
    return results


def verify_h264_encoder() -> tuple[bool, str]:
    """Check whether imageio-ffmpeg bundles an FFmpeg binary advertising libx264."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        return False, f"imageio_ffmpeg unavailable: {exc}"
    try:
        proc = subprocess.run(
            [str(ffmpeg_exe), "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        has_x264 = proc.returncode == 0 and "libx264" in proc.stdout
        return has_x264, f"{Path(ffmpeg_exe).name} (libx264={'yes' if has_x264 else 'no'})"
    except Exception as exc:
        return False, f"FFmpeg check failed: {exc}"


def validate_project_configs(root: Path = PROJECT_ROOT) -> list[dict]:
    """Validate project YAML and JSON configuration files."""
    import yaml
    from live_bridge import read_config
    from site_security import load_site

    results: list[dict] = []

    byte_path = root / "configs" / "custom_bytetrack.yaml"
    try:
        data = yaml.safe_load(byte_path.read_text(encoding="utf-8"))
        ok = isinstance(data, dict) and data.get("tracker_type") == "bytetrack" and int(data.get("track_buffer", 0)) > 0
        results.append({
            "config": "configs/custom_bytetrack.yaml",
            "ok": ok,
            "detail": f"tracker_type={data.get('tracker_type')}, track_buffer={data.get('track_buffer')}" if ok else "invalid ByteTrack YAML",
        })
    except Exception as exc:
        results.append({"config": "configs/custom_bytetrack.yaml", "ok": False, "detail": str(exc)})

    bot_path = root / "configs" / "custom_botsort.yaml"
    try:
        data = yaml.safe_load(bot_path.read_text(encoding="utf-8"))
        ok = isinstance(data, dict) and data.get("tracker_type") == "botsort"
        results.append({
            "config": "configs/custom_botsort.yaml",
            "ok": ok,
            "detail": f"tracker_type={data.get('tracker_type')}, with_reid={data.get('with_reid')}" if ok else "invalid BoT-SORT YAML",
        })
    except Exception as exc:
        results.append({"config": "configs/custom_botsort.yaml", "ok": False, "detail": str(exc)})

    site_path = root / "configs" / "site_example.json"
    try:
        site = load_site(site_path)
        results.append({
            "config": "configs/site_example.json",
            "ok": site is not None,
            "detail": f"{len(site['cameras'])} cameras, {len(site['transitions'])} transitions" if site else "empty",
        })
    except Exception as exc:
        results.append({"config": "configs/site_example.json", "ok": False, "detail": str(exc)})

    live_path = root / "configs" / "live_cameras.example.json"
    try:
        cfg = read_config(live_path)
        results.append({
            "config": "configs/live_cameras.example.json",
            "ok": True,
            "detail": f"{len(cfg['sources'])} sources, queue={cfg['ingestion'].get('queue_capacity')}",
        })
    except Exception as exc:
        results.append({"config": "configs/live_cameras.example.json", "ok": False, "detail": str(exc)})

    manifest_path = root / "configs" / "model_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ok = isinstance(manifest, dict) and manifest.get("schema_version") == 1 and bool(manifest.get("models"))
        results.append({
            "config": "configs/model_manifest.json",
            "ok": ok,
            "detail": f"schema_version={manifest.get('schema_version')}, models={len(manifest.get('models', []))}" if ok else "invalid manifest schema",
        })
    except Exception as exc:
        results.append({"config": "configs/model_manifest.json", "ok": False, "detail": str(exc)})

    return results


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    print(f"SENTINEL Person 1 & Environment Preflight (Python {sys.version.split()[0]})")
    core_packages = (
        "cv2",
        "numpy",
        "ultralytics",
        "lap",
        "yaml",
        "torch",
        "torchvision",
        "imageio_ffmpeg",
        "psutil",
        "PIL",
        "pytest",
    )
    ui_packages = ("pandas", "streamlit", "plotly")

    core_ok = True
    print("Core CV / Tracking / Video packages:")
    for name in core_packages:
        try:
            module = __import__(name)
            print(f"  [OK] {name}: {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            core_ok = False
            print(f"  [MISSING] {name}: {exc}")

    print("Optional UI packages (required for app.py):")
    for name in ui_packages:
        try:
            module = __import__(name)
            print(f"  [OK] {name}: {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            print(f"  [MISSING] {name}: {exc}")

    try:
        import torch

        gpu = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if gpu else "none"
        print(f"  [INFO] PyTorch CUDA available: {gpu} ({gpu_name})")
    except Exception:
        pass

    enc_ok, enc_detail = verify_h264_encoder()
    print(f"  [{'OK' if enc_ok else 'WARN'}] H.264 encoder: {enc_detail}")

    print("Configuration validation:")
    configs_ok = True
    for item in validate_project_configs():
        status = "OK" if item["ok"] else "FAIL"
        if not item["ok"]:
            configs_ok = False
        print(f"  [{status}] {item['config']}: {item['detail']}")

    print("Model manifest & checksum verification:")
    manifest_ok = True
    for item in verify_model_manifest():
        status = "OK" if item["ok"] else "FAIL"
        if not item["ok"]:
            manifest_ok = False
        print(f"  [{status}] {item['id']}: {item['detail']}")

    if argv:
        try:
            data = inspect_dataset(argv[0])
            print("Dataset:", data["root"])
            for capture, entry in data["captures"].items():
                print(capture, "cameras:", list(entry["videos"]))
                print(
                    "  video seconds:",
                    {k: round(safe_video_info(v)["duration"], 1) for k, v in entry["videos"].items()},
                )
                print("  GT positions:", len(read_gt(entry["gt"])))
        except Exception as exc:
            print("DATASET ERROR:", exc)
            return 1
    else:
        print("Tip: pass your extracted dataset folder (e.g., data\\CITIC) to verify videos.")

    return 0 if (core_ok and configs_ok and manifest_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
