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

    return 0 if (core_ok and manifest_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
