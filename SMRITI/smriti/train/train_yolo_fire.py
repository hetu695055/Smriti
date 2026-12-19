"""Train YOLOv8 specialist detector for fire and smoke (D-Fire / FASDD YOLO format)."""

from __future__ import annotations

import argparse
from pathlib import Path


def train_fire_yolo(
    data_yaml: Path,
    base_model: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 8,
    output_weights: Path = Path("weights/fire_smoke_yolov8n.pt"),
) -> None:
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Fire/smoke YOLO data.yaml not found at {data_yaml}. "
            "Download D-Fire (https://github.com/gaia-solutions-on-demand/DFireDataset) "
            "and pass --data path/to/data.yaml."
        )

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs/yolo_fire",
        name="exp",
        exist_ok=True,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=5.0,
        fliplr=0.5,
        mosaic=0.8,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        output_weights.parent.mkdir(parents=True, exist_ok=True)
        output_weights.write_bytes(best_pt.read_bytes())
        print(f"Saved best fire/smoke YOLO weights to {output_weights}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Path to YOLO data.yaml (D-Fire/FASDD)")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("weights/fire_smoke_yolov8n.pt"))
    args = parser.parse_args()
    train_fire_yolo(args.data, args.model, args.epochs, args.imgsz, args.batch, args.out)


if __name__ == "__main__":
    main()
