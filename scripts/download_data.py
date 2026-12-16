"""Download FreshRetailNet-50K Big Data Parquet files from Hugging Face Hub."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

# Allow running as standalone script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import HF_REPO_ID, RAW_DATA_DIR, RAW_EVAL_PATH, RAW_TRAIN_PATH


def download_fresh_retail_net(force: bool = False) -> tuple[Path, Path]:
    """Download train.parquet (~4.5M rows) and eval.parquet (~350k rows)."""
    targets = [
        ("data/train.parquet", RAW_TRAIN_PATH),
        ("data/eval.parquet", RAW_EVAL_PATH),
    ]

    for remote_file, local_dest in targets:
        if local_dest.exists() and not force:
            size_mb = local_dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {local_dest.name} already exists ({size_mb:.2f} MB)")
            continue

        print(f"[DOWNLOAD] Fetching {HF_REPO_ID}/{remote_file} ...")
        cached_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=remote_file,
            repo_type="dataset",
        )
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_path, local_dest)
        size_mb = local_dest.stat().st_size / (1024 * 1024)
        print(f"[DONE] Saved to {local_dest} ({size_mb:.2f} MB)")

    return RAW_TRAIN_PATH, RAW_EVAL_PATH


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    train_path, eval_path = download_fresh_retail_net(force=force_flag)
    print(f"\nDataset ready:\n  Train: {train_path}\n  Eval : {eval_path}")
