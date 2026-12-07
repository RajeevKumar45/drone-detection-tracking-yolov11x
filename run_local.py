"""Local runner for YOLOv11x Drone Detection, Tracking, and Heatmap Visualization."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import torch
from ultralytics import YOLO, solutions


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
DEFAULT_GIF = PROJECT_ROOT / "assets" / "pexels-joseph-redfield-8459631 (1080p).gif"
DEFAULT_SAMPLE_MP4 = PROJECT_ROOT / "sample_drone.mp4"


def resolve_device(device_arg: str) -> str:
    """Return '0' when CUDA is available unless overridden, else 'cpu'."""
    if device_arg != "auto":
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


def prepare_sample_video(gif_path: Path, mp4_path: Path, max_frames: int = 30) -> Path:
    """Extract up to `max_frames` from the bundled demo GIF into an MP4 file."""
    if mp4_path.exists():
        return mp4_path
    if not gif_path.exists():
        raise FileNotFoundError(
            f"No --source provided and demo GIF not found at {gif_path}"
        )

    cap = cv2.VideoCapture(str(gif_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open demo GIF: {gif_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(mp4_path), fourcc, fps, (width, height))

    frames_written = 0
    while frames_written < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        frames_written += 1

    cap.release()
    out.release()
    print(f"Prepared {frames_written}-frame sample video at {mp4_path}")
    return mp4_path


def run_detect_or_track(
    weights: Path,
    source: str,
    mode: str,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    show: bool,
    output_dir: Path,
) -> None:
    """Run YOLOv11x detection or multi-object tracking."""
    model = YOLO(str(weights))
    common_kwargs = dict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        show=show,
        save=True,
        project=str(output_dir),
        name=f"{mode}_output",
        exist_ok=True,
    )
    if mode == "detect":
        model.predict(**common_kwargs)
    else:
        model.track(**common_kwargs)
    print(f"{mode.capitalize()} complete. Results saved under {output_dir / f'{mode}_output'}")


def run_heatmap(
    weights: Path,
    source: str,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    show: bool,
    output_dir: Path,
) -> None:
    """Generate a cumulative drone activity heatmap video."""
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source for heatmap: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    heatmap_dir = output_dir / "heatmap_output"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    out_path = heatmap_dir / "heatmap_output.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    heatmap = solutions.Heatmap(
        colormap=cv2.COLORMAP_JET,
        show=show,
        model=str(weights),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
    )

    try:
        while cap.isOpened():
            success, im0 = cap.read()
            if not success:
                break
            results = heatmap(im0)
            out.write(results.plot_im)
    finally:
        cap.release()
        out.release()
        if show:
            cv2.destroyAllWindows()

    print(f"Heatmap complete. Saved to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv11x drone detection, tracking, and heatmap locally."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to video/image or webcam index (e.g. '0'). Defaults to a 30-frame sample from assets.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to trained weights (.pt). Defaults to {DEFAULT_WEIGHTS}",
    )
    parser.add_argument(
        "--mode",
        choices=["track", "detect", "heatmap", "all"],
        default="track",
        help="Inference mode to run (default: track).",
    )
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device ('auto', 'cpu', '0', etc.).",
    )
    parser.add_argument("--show", action="store_true", help="Display live window.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "local",
        help="Output directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.weights.exists():
        print(f"Error: weights file not found at {args.weights}", file=sys.stderr)
        return 1

    device = resolve_device(args.device)
    source = (
        args.source
        if args.source is not None
        else str(prepare_sample_video(DEFAULT_GIF, DEFAULT_SAMPLE_MP4))
    )
    print(f"Running mode='{args.mode}' on device='{device}' with source='{source}'")

    if args.mode in ("detect", "track", "all"):
        run_mode = "detect" if args.mode == "detect" else "track"
        run_detect_or_track(
            weights=args.weights,
            source=source,
            mode=run_mode,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=device,
            show=args.show,
            output_dir=args.output,
        )

    if args.mode in ("heatmap", "all"):
        run_heatmap(
            weights=args.weights,
            source=source,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=device,
            show=args.show,
            output_dir=args.output,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
