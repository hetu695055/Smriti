"""HOT / WARM / COLD storage tier manager (folder-backed simulation)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from smriti.utils import REPO_ROOT, get_ffmpeg_exe, load_yaml


@dataclass
class TierConfig:
    storage_root: Path
    hot_dir: Path
    warm_dir: Path
    cold_dir: Path
    hot_max_hours_routine: float
    warm_max_days_routine: float
    cold_incident_retention_days: int
    cold_routine_retention_days: int
    cold_recompress_crf: int
    retrieval_delay_note: str


class StorageTierManager:
    """Manages HOT, WARM, and COLD storage directories and retention transitions."""

    def __init__(self, config_path: str | Path = "configs/tiering.yaml") -> None:
        cfg = load_yaml(config_path)
        root = Path(cfg.get("storage_root", "storage"))
        if not root.is_absolute():
            root = REPO_ROOT / root
        tiers = cfg["tiers"]

        def _resolve(rel: str) -> Path:
            p = Path(rel)
            return p if p.is_absolute() else REPO_ROOT / p

        self.config = TierConfig(
            storage_root=root,
            hot_dir=_resolve(tiers["hot"]["path"]),
            warm_dir=_resolve(tiers["warm"]["path"]),
            cold_dir=_resolve(tiers["cold"]["path"]),
            hot_max_hours_routine=float(tiers["hot"].get("max_age_hours_routine", 72)),
            warm_max_days_routine=float(tiers["warm"].get("max_age_days_routine", 30)),
            cold_incident_retention_days=int(tiers["cold"].get("incident_retention_days", 365)),
            cold_routine_retention_days=int(tiers["cold"].get("routine_retention_days", 90)),
            cold_recompress_crf=int(tiers["cold"].get("recompress_routine_crf", 40)),
            retrieval_delay_note=str(
                tiers["cold"].get("retrieval_delay_note", "Stored in COLD archive; retrieval may take longer")
            ),
        )
        for d in (self.config.hot_dir, self.config.warm_dir, self.config.cold_dir):
            d.mkdir(parents=True, exist_ok=True)

    def tier_dir(self, tier_name: str) -> Path:
        t = tier_name.upper()
        if t == "HOT":
            return self.config.hot_dir
        if t == "WARM":
            return self.config.warm_dir
        if t == "COLD":
            return self.config.cold_dir
        raise ValueError(f"Unknown tier: {tier_name!r}")

    def assign_initial_tier(self, video_id: str, source_dir: Path) -> str:
        """Place newly processed artifacts into HOT storage."""
        dest = self.config.hot_dir / video_id
        if dest != source_dir:
            dest.mkdir(parents=True, exist_ok=True)
        return "HOT"

    def move_video_to_tier(
        self,
        video_id: str,
        current_dir: Path,
        target_tier: str,
        has_incidents: bool,
        recompress_routine_on_cold: bool = True,
    ) -> dict[str, Any]:
        """Move video folder to target tier without ever altering P0 evidence files."""
        target_tier = target_tier.upper()
        dest_dir = self.tier_dir(target_tier) / video_id
        current_resolved = current_dir.resolve()
        dest_resolved = dest_dir.resolve()

        if current_resolved != dest_resolved:
            dest_resolved.parent.mkdir(parents=True, exist_ok=True)
            if dest_resolved.exists():
                shutil.rmtree(dest_resolved)
            shutil.move(str(current_resolved), str(dest_resolved))

        # Optionally re-compress routine-only non-P0 compressed video when archiving to COLD
        recompressed = False
        if target_tier == "COLD" and recompress_routine_on_cold and not has_incidents:
            comp_file = dest_resolved / "compressed.mp4"
            if comp_file.exists():
                tmp_file = dest_resolved / "compressed_cold_tmp.mp4"
                ffmpeg = get_ffmpeg_exe()
                cmd = [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(comp_file),
                    "-c:v",
                    "libx265",
                    "-preset",
                    "fast",
                    "-crf",
                    str(self.config.cold_recompress_crf),
                    "-x265-params",
                    "log-level=error",
                    "-tag:v",
                    "hvc1",
                    "-an",
                    str(tmp_file),
                ]
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if res.returncode == 0 and tmp_file.exists() and tmp_file.stat().st_size > 0:
                    if tmp_file.stat().st_size < comp_file.stat().st_size:
                        tmp_file.replace(comp_file)
                        recompressed = True
                    else:
                        tmp_file.unlink(missing_ok=True)

        return {
            "video_id": video_id,
            "tier": target_tier,
            "storage_dir": str(dest_resolved),
            "recompressed_on_cold": recompressed,
            "retrieval_note": self.config.retrieval_delay_note if target_tier == "COLD" else None,
        }

    def evaluate_target_tier(self, created_at_iso: str, has_incidents: bool, simulated_age_days: float | None = None) -> str:
        """Determine HOT / WARM / COLD based on age and incident presence."""
        if simulated_age_days is not None:
            age_days = float(simulated_age_days)
        else:
            dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0

        age_hours = age_days * 24.0
        if has_incidents:
            # Incidents remain in HOT through 30 days, then move to COLD archive (P0 untouched)
            if age_days >= self.config.warm_max_days_routine:
                return "COLD"
            return "HOT"

        if age_hours <= self.config.hot_max_hours_routine:
            return "HOT"
        if age_days <= self.config.warm_max_days_routine:
            return "WARM"
        return "COLD"

    def get_tier_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for name in ("HOT", "WARM", "COLD"):
            d = self.tier_dir(name)
            total_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if d.exists() else 0
            videos = [p.name for p in d.iterdir() if p.is_dir()] if d.exists() else []
            stats[name] = {
                "path": str(d),
                "video_count": len(videos),
                "videos": sorted(videos),
                "size_bytes": total_bytes,
                "size_mb": round(total_bytes / (1024 * 1024), 2),
                "retrieval_note": self.config.retrieval_delay_note if name == "COLD" else None,
            }
        return stats
