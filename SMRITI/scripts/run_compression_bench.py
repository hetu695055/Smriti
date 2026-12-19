"""Benchmark end-to-end detection + smart compression + verification on >=5 held-out UCF-Crime test videos."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from smriti.compress.encoder import compress_video_by_priority
from smriti.compress.priority_map import build_priority_map, save_priority_map
from smriti.compress.verify import verify_compression
from smriti.infer.pipeline import InferencePipeline
from smriti.utils import REPO_ROOT, get_ffmpeg_exe, load_yaml


def _transcode_hevc_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-i", str(src),
        "-c:v", "libx265", "-crf", "26", "-preset", "fast",
        "-x265-params", "log-level=error", "-tag:v", "hvc1", "-an",
        str(dst),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return dst


def run_compression_benchmark(
    test_videos_csv: Path = Path("data/splits/test_videos.csv"),
    out_root: Path = Path("data/processed/compression_bench"),
    profile: str = "balanced",
) -> list[dict[str, Any]]:
    df = pd.read_csv(test_videos_csv)
    out_root = REPO_ROOT / out_root if not out_root.is_absolute() else out_root
    out_root.mkdir(parents=True, exist_ok=True)

    df["duration_est"] = df["total_frames"] / df["fps"].clip(lower=1.0)
    norm_df = df[df["is_abnormal"] == 0].sort_values("duration_est", ascending=False)
    abn_df = df[df["is_abnormal"] == 1].copy()
    abn_df["num_spans"] = abn_df["spans_json"].apply(lambda s: len(json.loads(s)))

    selected: list[tuple[str, Path]] = []
    if len(norm_df) >= 1:
        selected.append(("01_normal_only_long", Path(norm_df.iloc[0]["video_path"])))
    if len(abn_df[abn_df["num_spans"] == 1]) >= 1:
        row = abn_df[abn_df["num_spans"] == 1].sort_values("duration_est", ascending=False).iloc[0]
        selected.append((f"02_single_incident_{row['class_name']}", Path(row["video_path"])))
    if len(abn_df[abn_df["num_spans"] >= 2]) >= 1:
        row = abn_df[abn_df["num_spans"] >= 2].iloc[0]
        selected.append((f"03_multi_incident_{row['class_name']}", Path(row["video_path"])))
    if len(abn_df) >= 2:
        row = abn_df.sort_values("duration_est").iloc[0]
        selected.append((f"04_short_busy_{row['class_name']}", Path(row["video_path"])))
    if len(norm_df) >= 2:
        h265_src = Path(norm_df.iloc[1]["video_path"])
        h265_dst = out_root / "05_already_h265_normal" / "input_h265.mp4"
        _transcode_hevc_copy(h265_src, h265_dst)
        selected.append(("05_already_h265_normal", h265_dst))

    pipeline = InferencePipeline()
    comp_cfg = load_yaml("configs/compress.yaml")
    scfg = comp_cfg["safety"]
    mcfg = comp_cfg.get("motion", {})

    results: list[dict[str, Any]] = []
    for name, vid_path in selected:
        vdir = out_root / name
        vdir.mkdir(parents=True, exist_ok=True)
        summary = pipeline.analyze_video(vid_path, vdir / "analysis", extract_clips=False)
        events = summary["events"]
        scores = json.loads((vdir / "analysis" / "scores.json").read_text(encoding="utf-8"))
        motion = json.loads((vdir / "analysis" / "motion.json").read_text(encoding="utf-8"))
        keyframes = json.loads((vdir / "analysis" / "keyframes.json").read_text(encoding="utf-8"))

        prio_segs = build_priority_map(
            duration=summary["video"]["duration"],
            events=events,
            scores_by_sec=scores,
            motion_by_sec=motion,
            keyframes=keyframes,
            p0_margin_before=float(scfg.get("p0_margin_before_seconds", 5.0)),
            p0_margin_after=float(scfg.get("p0_margin_after_seconds", 5.0)),
            p1_score_threshold=float(scfg.get("p1_score_threshold", 0.28)),
            p1_neighbor_seconds=float(scfg.get("p1_neighbor_seconds", 4.0)),
            motion_active_threshold=float(mcfg.get("active_threshold", 0.035)),
        )
        save_priority_map(prio_segs, vdir / "priority_map.json")

        enc = compress_video_by_priority(vid_path, prio_segs, vdir / "compressed", profile=profile, encoder="x265")
        rep = verify_compression(
            original_video=vid_path,
            compressed_video=enc["compressed_path"],
            segments_manifest=enc["segments"],
            original_events=events,
            encode_meta=enc,
            output_dir=vdir / "compressed",
            pipeline=pipeline,
        )
        results.append(
            {
                "video": name,
                "source_file": vid_path.name,
                "source_codec": summary["video"]["codec"],
                "duration_sec": rep["duration_sec"],
                "orig_mb": round(rep["original_size_bytes"] / (1024 * 1024), 3),
                "comp_mb": round(rep["compressed_size_bytes"] / (1024 * 1024), 3),
                "pct_saved": rep["pct_saved"],
                "num_events": len(events),
                "p0_quality": rep["quality_by_priority"].get("P0"),
                "redetection_recall": rep["redetection"].get("recall"),
                "too_aggressive": rep["too_aggressive"],
            }
        )

    (out_root / "compression_bench_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-videos-csv", type=Path, default=Path("data/splits/test_videos.csv"))
    parser.add_argument("--out-root", type=Path, default=Path("data/processed/compression_bench"))
    parser.add_argument("--profile", type=str, default="balanced")
    args = parser.parse_args()
    run_compression_benchmark(args.test_videos_csv, args.out_root, args.profile)


if __name__ == "__main__":
    main()
