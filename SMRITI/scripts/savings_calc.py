"""City-scale storage & cost savings calculator driven by measured prototype percentages.

Clearly labels output as "measured on N videos, extrapolated to city scale".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def compute_savings_table(
    measured_pcts: list[float],
    cameras: int = 6500,
    gb_per_camera_per_day: float = 50.0,
    retention_days: int = 30,
    cost_per_tb_per_month_inr: float | None = None,
) -> dict[str, Any]:
    if not measured_pcts:
        raise ValueError("Provide at least one measured saving percentage.")
    sorted_pcts = sorted(measured_pcts)
    low = sorted_pcts[0]
    typical = sorted_pcts[len(sorted_pcts) // 2]
    high = sorted_pcts[-1]

    raw_tb_per_day = (cameras * gb_per_camera_per_day) / 1024.0
    raw_tb_per_year = raw_tb_per_day * 365.0
    raw_tb_active_pool = raw_tb_per_day * retention_days

    rows = []
    for label, pct in [("low", low), ("typical", typical), ("high", high)]:
        frac = pct / 100.0
        tb_saved_day = raw_tb_per_day * frac
        tb_saved_year = raw_tb_per_year * frac
        tb_saved_pool = raw_tb_active_pool * frac
        row: dict[str, Any] = {
            "scenario": label,
            "measured_saving_pct": round(pct, 2),
            "tb_saved_per_day": round(tb_saved_day, 2),
            "tb_saved_per_year": round(tb_saved_year, 2),
            "tb_saved_retention_pool": round(tb_saved_pool, 2),
        }
        if cost_per_tb_per_month_inr is not None:
            # Recurring monthly pool saving * 12 months
            annual_inr = tb_saved_pool * cost_per_tb_per_month_inr * 12.0
            row["annual_saving_inr"] = round(annual_inr, 2)
            row["annual_saving_crore_inr"] = round(annual_inr / 1e7, 3)
        else:
            row["annual_saving_inr"] = None
            row["note"] = "Supply --cost-per-tb-month-inr to compute rupee savings (no assumed contract price)"
        rows.append(row)

    return {
        "label": f"Measured on {len(measured_pcts)} videos, extrapolated to {cameras} cameras (estimate: {gb_per_camera_per_day} GB/cam/day)",
        "inputs": {
            "cameras": cameras,
            "gb_per_camera_per_day_estimate": gb_per_camera_per_day,
            "retention_days": retention_days,
            "cost_per_tb_per_month_inr": cost_per_tb_per_month_inr,
            "raw_tb_per_day": round(raw_tb_per_day, 2),
            "raw_tb_per_year": round(raw_tb_per_year, 2),
        },
        "sensitivity_table": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SMRITI measured-then-extrapolated storage savings calculator.")
    parser.add_argument("--measured-pcts", type=float, nargs="+", default=None, help="Measured saving percentages per test video.")
    parser.add_argument("--reports-glob", type=str, default=None, help="Optional glob to compression_report.json files.")
    parser.add_argument("--cameras", type=int, default=6500)
    parser.add_argument("--gb-per-cam-day", type=float, default=50.0)
    parser.add_argument("--retention-days", type=int, default=30)
    parser.add_argument("--cost-per-tb-month-inr", type=float, default=None, help="User-supplied storage contract cost in INR/TB/month.")
    args = parser.parse_args()

    pcts = list(args.measured_pcts or [])
    if args.reports_glob:
        for p in sorted(Path().glob(args.reports_glob)):
            data = json.loads(p.read_text(encoding="utf-8"))
            if "pct_saved" in data:
                pcts.append(float(data["pct_saved"]))

    if not pcts:
        raise SystemExit("No measured saving percentages provided. Pass --measured-pcts or --reports-glob.")

    out = compute_savings_table(
        measured_pcts=pcts,
        cameras=args.cameras,
        gb_per_camera_per_day=args.gb_per_cam_day,
        retention_days=args.retention_days,
        cost_per_tb_per_month_inr=args.cost_per_tb_month_inr,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
