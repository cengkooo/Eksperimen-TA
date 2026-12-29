"""
DMDD (Deezer 2018) Distribution Analysis vs Shaurya Gaur (2023) Table 2 & Table 3.

Verifies song count (18,644), unique Valence-Arousal coordinates (2,720),
max tracks sharing a single point (1,732), and quadrant distribution.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(EXP_ROOT / ".env")
except ImportError:
    pass

from src.models.baseline_gaur.dmdd_loader import (
    compute_dmdd_distribution_stats,
    load_dmdd_raw,
)
from src.models.baseline_gaur.wandb_utils import (
    finish_wandb_run,
    init_wandb_run,
    log_file_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DMDD distribution vs Gaur (2023) Tables 2 & 3.")
    parser.add_argument("--dmdd-path", type=str, default=None, help="Path to deezer.zip or extracted DMDD directory")
    parser.add_argument("--download-if-missing", action="store_true", help="Download CSVs from official Deezer GitHub")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: results/tables/dmdd_distribution_stats.json)",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["auto", "online", "offline", "disabled"],
        default="disabled",
    )
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--upload-artifacts", action="store_true")
    args = parser.parse_args()

    df = load_dmdd_raw(dmdd_path=args.dmdd_path, download_if_missing=args.download_if_missing)
    stats = compute_dmdd_distribution_stats(df)

    out_path = (
        Path(args.output)
        if args.output
        else EXP_ROOT / "results" / "tables" / "dmdd_distribution_stats.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=" * 72)
    print(" [DMDD / DEEZER 2018 DISTRIBUTION vs GAUR (2023) TABLE 2 & TABLE 3] ")
    print("=" * 72)
    print(f"Total Lagu          : {stats['total_songs']} (Gaur Tabel 2: 18,644)")
    print(f"Titik V-A Unik (raw): {stats['unique_points_raw']} (Gaur Tabel 2: 2,720)")
    print(f"Titik V-A Unik (4dp): {stats['unique_points_rounded_4dp']}")
    freq = stats["unique_points"]["frequency"]
    print(
        f"Frekuensi / Titik   : mean={freq['mean']:.4f}, std={freq['std']:.4f}, "
        f"median={freq['median']:.2f}, max={freq['max']:.0f} (Gaur Tabel 2 max: 1,732)"
    )
    print("All Songs Valence   :", {k: round(v, 6) for k, v in stats["all_songs"]["valence"].items()})
    print("All Songs Arousal   :", {k: round(v, 6) for k, v in stats["all_songs"]["arousal"].items()})
    print("Kuadran Lagu (raw)  :", stats["quadrants_songs_raw_sign"])
    print("Kuadran Titik (raw) :", stats["quadrants_unique_points_raw_sign"])
    print(f"[OK] Disimpan ke    : {out_path}")

    run, _ = init_wandb_run(
        job_type="dmdd-eda",
        mode=args.wandb_mode,
        group=args.wandb_group,
        config={"dmdd_source": df.attrs.get("dmdd_source_path")},
        tags=["gaur-2023", "dmdd", "eda"],
    )
    if run is not None:
        run.log({
            "dmdd/total_songs": float(stats["total_songs"]),
            "dmdd/unique_points_raw": float(stats["unique_points_raw"]),
            "dmdd/freq_mean": float(freq["mean"]),
            "dmdd/freq_max": float(freq["max"]),
        })
        if args.upload_artifacts:
            log_file_artifact(
                run,
                name="dmdd-distribution-stats",
                artifact_type="analysis",
                paths=[out_path],
                metadata={
                    "total_songs": stats["total_songs"],
                    "unique_points_raw": stats["unique_points_raw"],
                },
            )
        finish_wandb_run(run)


if __name__ == "__main__":
    main()
