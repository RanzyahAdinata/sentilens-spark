"""Collect 150k+ REAL Indonesian E-Commerce Customer Reviews (up to Dec 2026).

Combines:
1. Live Google Play Store Indonesia reviews (Shopee, Tokopedia, Lazada, Blibli — 2025 to Dec 2026).
2. Tokopedia Product Reviews dataset from Hugging Face (40,607 real product reviews).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import time
from pathlib import Path

from google_play_scraper import Sort, reviews
from huggingface_hub import hf_hub_download
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    HF_TOKOPEDIA_FILE,
    HF_TOKOPEDIA_REPO,
    PLAY_STORE_APPS,
    RAW_DATA_DIR,
    RAW_REVIEWS_PATH,
)


def fetch_playstore_platform(platform: str, app_id: str, target_count: int = 30_000) -> pd.DataFrame:
    """Fetch latest Indonesian customer reviews for a given e-commerce app."""
    t0 = time.time()
    collected: list[dict] = []
    continuation_token = None
    batch_size = 2000

    while len(collected) < target_count:
        remaining = min(batch_size, target_count - len(collected))
        try:
            batch, continuation_token = reviews(
                app_id,
                lang="id",
                country="id",
                sort=Sort.NEWEST,
                count=remaining,
                continuation_token=continuation_token,
            )
        except Exception as exc:
            print(f"[WARN] {platform}: stopped early at {len(collected):,} reviews ({exc})")
            break

        if not batch:
            break

        for r in batch:
            txt = (r.get("content") or "").strip()
            if not txt:
                continue
            dt_val = r.get("at")
            collected.append({
                "platform": platform,
                "source_type": "Live Play Store Indonesia (2025–2026)",
                "review_date": dt_val.strftime("%Y-%m-%d") if dt_val else None,
                "rating": int(r.get("score") or 3),
                "review_text": txt,
                "thumbs_up": int(r.get("thumbsUpCount") or 0),
                "product_category": "Aplikasi & Layanan E-Commerce",
            })

        if continuation_token is None:
            break

    df = pd.DataFrame(collected)
    min_d = df["review_date"].min() if len(df) else "?"
    max_d = df["review_date"].max() if len(df) else "?"
    print(f"[LIVE] {platform:10s}: {len(df):6,} reviews ({min_d} -> {max_d}) in {time.time() - t0:.1f}s")
    return df


def fetch_tokopedia_product_reviews() -> pd.DataFrame:
    """Download real Indonesian Tokopedia product reviews (40,607 rows) from Hugging Face."""
    print(f"[HF] Downloading {HF_TOKOPEDIA_REPO}/{HF_TOKOPEDIA_FILE} ...")
    cached = hf_hub_download(repo_id=HF_TOKOPEDIA_REPO, filename=HF_TOKOPEDIA_FILE, repo_type="dataset")
    raw = pd.read_csv(cached)

    # Flexible column detection
    text_col = "text" if "text" in raw.columns else raw.columns[1]
    rating_col = "rating" if "rating" in raw.columns else "score"
    cat_col = "category" if "category" in raw.columns else None

    out = pd.DataFrame({
        "platform": "Tokopedia",
        "source_type": "Ulasan Produk Tokopedia (HF)",
        "review_date": None,
        "rating": pd.to_numeric(raw[rating_col], errors="coerce").fillna(5).clip(1, 5).astype(int),
        "review_text": raw[text_col].astype(str).str.strip(),
        "thumbs_up": 0,
        "product_category": raw[cat_col].astype(str) if cat_col else "Produk E-Commerce",
    })
    out = out[out["review_text"].str.len() > 2].reset_index(drop=True)
    print(f"[HF] Tokopedia Product Reviews: {len(out):,} rows loaded")
    return out


def collect_all_reviews(per_app_count: int = 30_000, force: bool = False) -> Path:
    if RAW_REVIEWS_PATH.exists() and not force:
        size_mb = RAW_REVIEWS_PATH.stat().st_size / (1024 * 1024)
        print(f"[SKIP] {RAW_REVIEWS_PATH.name} already exists ({size_mb:.2f} MB)")
        return RAW_REVIEWS_PATH

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    print(f"[COLLECT] Fetching up to {per_app_count:,} live Indonesian reviews per platform...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {
            ex.submit(fetch_playstore_platform, plat, app_id, per_app_count): plat
            for plat, app_id in PLAY_STORE_APPS.items()
        }
        for fut in as_completed(futures):
            df_p = fut.result()
            if len(df_p) > 0:
                frames.append(df_p)

    # Add Tokopedia product-level reviews for category diversity
    try:
        frames.append(fetch_tokopedia_product_reviews())
    except Exception as exc:
        print(f"[WARN] Could not fetch HF Tokopedia product reviews: {exc}")

    full_df = pd.concat(frames, ignore_index=True)
    full_df.to_parquet(RAW_REVIEWS_PATH, index=False)
    size_mb = RAW_REVIEWS_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[DONE] Saved {len(full_df):,} Indonesian E-Commerce reviews -> {RAW_REVIEWS_PATH} ({size_mb:.2f} MB)")
    print(full_df["platform"].value_counts().to_string())
    return RAW_REVIEWS_PATH


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    collect_all_reviews(per_app_count=30_000, force=force_flag)
