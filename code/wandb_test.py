"""
Weights & Biases (W&B) connectivity & runtime metadata check for TA experiments.
Reads `WANDB_API_KEY` from environment or local `.env` (never prints secrets).
Defaults to `--mode offline` unless `--mode online` is passed explicitly.
"""

import argparse
import os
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

from src.models.baseline_gaur.utils_cuda import get_runtime_metadata

PLACEHOLDER_KEY = "your_wandb_api_key_here"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify W&B setup and runtime metadata logging.")
    parser.add_argument("--entity", type=str, default="andryanoshevchenkolimbong-itera")
    parser.add_argument("--project", type=str, default="TA-123140205-KNN-GAUR-DEAM")
    parser.add_argument("--mode", choices=["offline", "online", "disabled"], default="offline")
    args = parser.parse_args()

    meta = get_runtime_metadata()
    api_key = os.environ.get("WANDB_API_KEY", "").strip()
    has_real_key = bool(api_key) and api_key != PLACEHOLDER_KEY

    if args.mode == "online" and not has_real_key:
        raise RuntimeError(
            "WANDB_API_KEY is missing or still a placeholder in .env. "
            "Configure a valid key in local .env or Colab Secrets before using --mode online."
        )

    import wandb

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        mode=args.mode,
        job_type="env-check",
        tags=["env-check", meta["env_name"]],
        config=meta,
    )
    run.log({"env_check/ok": 1.0})
    print(f"[+] W&B check finished (mode={args.mode}, env={meta['env_name']}, gpu={meta['gpu_name']}, git={meta['git_commit_sha']}).")
    run.finish()


if __name__ == "__main__":
    main()
