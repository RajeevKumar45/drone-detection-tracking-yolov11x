"""Flask web interface for YOLOv11x Drone Detection, Tracking, and Heatmap Visualization."""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "best.pt"
SAMPLE_VIDEO = PROJECT_ROOT / "sample_drone.mp4"
DEFAULT_TRACK_AVI = PROJECT_ROOT / "runs" / "local" / "track_output" / "sample_drone.avi"
DEFAULT_HEATMAP_MP4 = PROJECT_ROOT / "runs" / "local" / "heatmap_output" / "heatmap_output.mp4"

UI_OUTPUT_DIR = PROJECT_ROOT / "runs" / "ui"
UPLOAD_DIR = UI_OUTPUT_DIR / "uploads"
DEMO_DIR = UI_OUTPUT_DIR / "demo"

for d in (UI_OUTPUT_DIR, UPLOAD_DIR, DEMO_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

DEVICE = "0" if torch.cuda.is_available() else "cpu"
MODEL_LOCK = threading.Lock()
_MODEL: YOLO | None = None
JOBS: dict[str, dict[str, Any]] = {}


def get_model() -> YOLO:
    """Lazily load and cache the YOLOv11x model."""
    global _MODEL
    if _MODEL is None:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")
        _MODEL = YOLO(str(WEIGHTS_PATH))
    return _MODEL


def video_to_webp(video_path: Path, webp_path: Path, max_width: int = 720) -> bool:
    """Convert a video file into a browser-playable animated WebP."""
    if not video_path.exists():
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    duration_ms = max(30, int(1000 / min(fps, 24.0)))
    frames: list[Image.Image] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if w > max_width:
            new_h = int(h * (max_width / w))
            frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))
    cap.release()

    if not frames:
        return False

    frames[0].save(
        webp_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        quality=82,
    )
    return True


def ensure_demo_previews() -> dict[str, str | None]:
    """Ensure animated WebP previews exist for the pre-generated local demo."""
    track_webp = DEMO_DIR / "demo_track.webp"
    heatmap_webp = DEMO_DIR / "demo_heatmap.webp"

    if DEFAULT_TRACK_AVI.exists() and not track_webp.exists():
        video_to_webp(DEFAULT_TRACK_AVI, track_webp)
    if DEFAULT_HEATMAP_MP4.exists() and not heatmap_webp.exists():
        video_to_webp(DEFAULT_HEATMAP_MP4, heatmap_webp)

    return {
        "track_webp": "/outputs/demo/demo_track.webp" if track_webp.exists() else None,
        "heatmap_webp": "/outputs/demo/demo_heatmap.webp" if heatmap_webp.exists() else None,
        "track_download": "/local_runs/track_output/sample_drone.avi" if DEFAULT_TRACK_AVI.exists() else None,
        "heatmap_download": "/local_runs/heatmap_output/heatmap_output.mp4" if DEFAULT_HEATMAP_MP4.exists() else None,
    }


def save_frames_as_outputs(
    frames_bgr: list[Any],
    fps: float,
    mp4_path: Path,
    webp_path: Path,
) -> None:
    """Write BGR frames to both MP4 (for download) and animated WebP (for browser)."""
    if not frames_bgr:
        return
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, fps, (w, h))
    pil_frames: list[Image.Image] = []
    max_width = 720
    for frame in frames_bgr:
        writer.write(frame)
        resized = frame
        if w > max_width:
            new_h = int(h * (max_width / w))
            resized = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
        pil_frames.append(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
    writer.release()

    duration_ms = max(30, int(1000 / min(fps or 15.0, 24.0)))
    pil_frames[0].save(
        webp_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        quality=82,
    )


def apply_heatmap_step(
    heatmap_acc: np.ndarray,
    frame: np.ndarray,
    boxes_xyxy: Any,
) -> np.ndarray:
    """Accumulate radial detection hotspots and blend a JET colormap onto `frame`."""
    h, w = heatmap_acc.shape[:2]
    for box in boxes_xyxy:
        x0, y0, x1, y1 = map(int, box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        radius = max(1.0, min(x1 - x0, y1 - y0) / 2.0)
        yv, xv = np.ogrid[y0:y1, x0:x1]
        dist_norm = ((xv - cx) ** 2 + (yv - cy) ** 2) / (radius ** 2)
        falloff = np.clip(1.0 - dist_norm, 0.0, 1.0)
        heatmap_acc[y0:y1, x0:x1] += falloff * 2.5

    if not heatmap_acc.any():
        return frame.copy()

    blurred = cv2.GaussianBlur(heatmap_acc, (0, 0), sigmaX=15, sigmaY=15)
    norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 0.55, colored, 0.45, 0)


def run_job(
    job_id: str,
    source_path: Path,
    mode: str,
    conf: float,
    iou: float,
    max_frames: int,
) -> None:
    """Execute detection/tracking and/or heatmap inference in a background thread."""
    job = JOBS[job_id]
    job_dir = UI_OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        is_image = source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        with MODEL_LOCK:
            model = get_model()

            if is_image:
                job["total_frames"] = 1
                img = cv2.imread(str(source_path))
                if img is None:
                    raise RuntimeError(f"Could not read image: {source_path}")
                t0 = time.perf_counter()
                results = model.predict(
                    source=img, conf=conf, iou=iou, imgsz=640, device=DEVICE, verbose=False
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                annotated = results[0].plot()
                out_img = job_dir / "detect_result.png"
                cv2.imwrite(str(out_img), annotated)

                boxes = results[0].boxes
                confs = boxes.conf.tolist() if boxes is not None and len(boxes) > 0 else []
                job["frame"] = 1
                job["detections"] = len(confs)
                job["avg_conf"] = round(sum(confs) / len(confs), 3) if confs else 0.0
                job["avg_ms"] = round(elapsed_ms, 1)
                job["track_webp"] = f"/outputs/{job_id}/detect_result.png"
                job["track_download"] = f"/outputs/{job_id}/detect_result.png"
                job["status"] = "done"
                return

            cap = cv2.VideoCapture(str(source_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {source_path}")

            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 30
            target_frames = (
                min(total_video_frames, max_frames) if max_frames > 0 else total_video_frames
            )
            fps = cap.get(cv2.CAP_PROP_FPS) or 15.0

            raw_frames: list[Any] = []
            while len(raw_frames) < target_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                raw_frames.append(frame)
            cap.release()

            if not raw_frames:
                raise RuntimeError("No frames could be read from the video.")

            run_track = mode in ("track", "detect", "both")
            run_heat = mode in ("heatmap", "both")
            job["total_frames"] = len(raw_frames)

            total_detections = 0
            conf_values: list[float] = []
            infer_times: list[float] = []
            track_frames: list[Any] = []
            heatmap_frames: list[Any] = []
            h, w = raw_frames[0].shape[:2]
            heatmap_acc = np.zeros((h, w), dtype=np.float32)

            if hasattr(model, "predictor") and model.predictor is not None:
                model.predictor = None

            for idx, frame in enumerate(raw_frames, start=1):
                t0 = time.perf_counter()
                if mode == "detect":
                    res = model.predict(
                        source=frame, conf=conf, iou=iou, imgsz=640, device=DEVICE, verbose=False
                    )
                else:
                    res = model.track(
                        source=frame,
                        conf=conf,
                        iou=iou,
                        imgsz=640,
                        device=DEVICE,
                        persist=True,
                        verbose=False,
                    )
                infer_times.append((time.perf_counter() - t0) * 1000)

                boxes = res[0].boxes
                xyxy = boxes.xyxy.tolist() if boxes is not None and len(boxes) > 0 else []
                if boxes is not None and len(boxes) > 0:
                    c_list = boxes.conf.tolist()
                    total_detections += len(c_list)
                    conf_values.extend(c_list)

                if run_track:
                    track_frames.append(res[0].plot())
                if run_heat:
                    heatmap_frames.append(apply_heatmap_step(heatmap_acc, frame, xyxy))

                job["frame"] = idx
                job["detections"] = total_detections
                job["avg_conf"] = (
                    round(sum(conf_values) / len(conf_values), 3) if conf_values else 0.0
                )
                job["avg_ms"] = round(sum(infer_times) / len(infer_times), 1)

            if run_track:
                save_frames_as_outputs(
                    track_frames,
                    fps,
                    job_dir / "track_output.mp4",
                    job_dir / "track_output.webp",
                )
                job["track_webp"] = f"/outputs/{job_id}/track_output.webp"
                job["track_download"] = f"/outputs/{job_id}/track_output.mp4"

            if run_heat:
                save_frames_as_outputs(
                    heatmap_frames,
                    fps,
                    job_dir / "heatmap_output.mp4",
                    job_dir / "heatmap_output.webp",
                )
                job["heatmap_webp"] = f"/outputs/{job_id}/heatmap_output.webp"
                job["heatmap_download"] = f"/outputs/{job_id}/heatmap_output.mp4"

            job["frames_processed"] = len(raw_frames)
            job["status"] = "done"

    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)


@app.route("/")
def index():
    return render_template(
        "index.html",
        device="CUDA GPU" if DEVICE != "cpu" else "CPU",
    )


@app.route("/api/demo")
def api_demo():
    previews = ensure_demo_previews()
    return jsonify(
        {
            **previews,
            "frames_processed": 30,
            "detections": 30,
            "avg_conf": 0.72,
            "avg_ms": 616.6,
        }
    )


@app.route("/api/run", methods=["POST"])
def api_run():
    mode = request.form.get("mode", "both")
    conf = float(request.form.get("conf", 0.30))
    iou = float(request.form.get("iou", 0.50))
    max_frames = int(request.form.get("max_frames", 30))
    use_demo = request.form.get("use_demo", "false").lower() == "true"

    job_id = uuid.uuid4().hex[:10]

    if use_demo or "file" not in request.files or request.files["file"].filename == "":
        if not SAMPLE_VIDEO.exists():
            return jsonify({"error": "Demo sample video not found."}), 404
        source_path = SAMPLE_VIDEO
    else:
        uploaded = request.files["file"]
        ext = Path(uploaded.filename or "upload.mp4").suffix or ".mp4"
        source_path = UPLOAD_DIR / f"{job_id}{ext}"
        uploaded.save(source_path)

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "frame": 0,
        "total_frames": 1,
        "frames_processed": 0,
        "detections": 0,
        "avg_conf": 0.0,
        "avg_ms": 0.0,
        "track_webp": None,
        "heatmap_webp": None,
        "track_download": None,
        "heatmap_download": None,
        "error": None,
    }

    thread = threading.Thread(
        target=run_job,
        args=(job_id, source_path, mode, conf, iou, max_frames),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def api_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    as_attachment = request.args.get("download") == "1"
    return send_from_directory(UI_OUTPUT_DIR, filename, as_attachment=as_attachment)


@app.route("/local_runs/<path:filename>")
def serve_local_runs(filename: str):
    as_attachment = request.args.get("download") == "1"
    return send_from_directory(PROJECT_ROOT / "runs" / "local", filename, as_attachment=as_attachment)


if __name__ == "__main__":
    ensure_demo_previews()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
