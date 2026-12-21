"""Download Corporación Favorita Supermarket Sales (3M+ rows, 6 relational tables) from Hugging Face."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import HF_REPO_ID, RAW_DATA_DIR, RAW_FILES


def download_supermarket_dataset(force: bool = False) -> dict[str, Path]:
    """Download all 6 CSV tables for multi-region supermarket demand forecasting."""
    paths: dict[str, Path] = {}
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename in RAW_FILES:
        dest = RAW_DATA_DIR / filename
        paths[filename] = dest
        if dest.exists() and not force:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {filename} already exists ({size_mb:.2f} MB)")
            continue

        print(f"[DOWNLOAD] Fetching {HF_REPO_ID}/{filename} ...")
        cached = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="dataset",
        )
        shutil.copy2(cached, dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[DONE] Saved {filename} ({size_mb:.2f} MB)")

    return paths


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    downloaded = download_supermarket_dataset(force=force_flag)
    print(f"\nAll {len(downloaded)} supermarket tables are ready in {RAW_DATA_DIR}")
