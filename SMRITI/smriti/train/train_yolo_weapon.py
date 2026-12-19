"""Train YOLOv8 specialist detector for weapons (handgun / knife datasets)."""

from __future__ import annotations

import argparse
from pathlib import Path


def train_weapon_yolo(
    data_yaml: Path,
    base_model: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 8,
    output_weights: Path = Path("weights/weapon_yolov8n.pt"),
) -> None:
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Weapon YOLO data.yaml not found at {data_yaml}. "
            "Download Granada/Olmos or Roboflow weapon dataset in YOLO format and pass --data."
        )

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs/yolo_weapon",
        name="exp",
        exist_ok=True,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=0.8,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        output_weights.parent.mkdir(parents=True, exist_ok=True)
        output_weights.write_bytes(best_pt.read_bytes())
        print(f"Saved best weapon YOLO weights to {output_weights}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Path to YOLO weapon data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("weights/weapon_yolov8n.pt"))
    args = parser.parse_args()
    train_weapon_yolo(args.data, args.model, args.epochs, args.imgsz, args.batch, args.out)


if __name__ == "__main__":
    main()
