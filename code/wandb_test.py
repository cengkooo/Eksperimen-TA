"""
Weights & Biases (W&B) connectivity & runtime metadata check for TA experiments.
Reads `WANDB_API_KEY` from environment or local `.env` (never prints secrets).
"""

import argparse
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
from src.models.baseline_gaur.wandb_utils import (
    DEFAULT_ENTITY,
    DEFAULT_PROJECT,
    finish_wandb_run,
    init_wandb_run,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify W&B setup and runtime metadata logging.")
    parser.add_argument("--entity", type=str, default=DEFAULT_ENTITY)
    parser.add_argument("--project", type=str, default=DEFAULT_PROJECT)
    parser.add_argument(
        "--mode",
        choices=["auto", "offline", "online", "disabled"],
        default="auto",
        help="W&B mode (default: auto -> online if key present, else offline)",
    )
    parser.add_argument("--group", type=str, default=None, help="Optional W&B run group")
    args = parser.parse_args()

    meta = get_runtime_metadata()
    run, effective_mode = init_wandb_run(
        job_type="env-check",
        mode=args.mode,
        entity=args.entity,
        project=args.project,
        group=args.group,
        tags=["env-check"],
        config=meta,
    )
    if run is not None:
        run.log({"env_check/ok": 1.0})
    print(
        f"[+] W&B check finished (mode={effective_mode}, env={meta['env_name']}, "
        f"gpu={meta['gpu_name']}, git={meta['git_commit_sha']})."
    )
    finish_wandb_run(run)


if __name__ == "__main__":
    main()
