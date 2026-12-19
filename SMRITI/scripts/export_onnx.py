"""Export trained SMRITI video classifier to ONNX (ready for Jetson Orin Nano / TensorRT)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from smriti.models.video_classifier import DualHeadVideoClassifier


def export_to_onnx(
    checkpoint_path: str | Path = "checkpoints/video_classifier/best.pt",
    output_path: str | Path = "checkpoints/video_classifier/smriti_video.onnx",
    num_frames: int = 16,
    image_size: int = 224,
) -> Path:
    model, _ = DualHeadVideoClassifier.from_checkpoint(checkpoint_path, map_location="cpu")
    model.eval()
    dummy = torch.randn(1, num_frames, 3, image_size, image_size)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["pixel_values"],
        output_names=["binary_logit", "class_logits"],
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "binary_logit": {0: "batch_size"},
            "class_logits": {0: "batch_size"},
        },
        opset_version=17,
    )
    print(f"Exported ONNX model to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/video_classifier/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/video_classifier/smriti_video.onnx"))
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    export_to_onnx(args.checkpoint, args.output, args.num_frames, args.image_size)


if __name__ == "__main__":
    main()
