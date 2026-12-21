"""Train & benchmark Indonesian E-Commerce Sentiment AI models (ML + PyTorch Deep Learning + Hybrid)
and export a real-time inference pipeline for the Streamlit Live Review Tester.
"""

from __future__ import annotations

from collections import Counter
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    INDONESIAN_STOPWORDS,
    LIVE_MODEL_PATH,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    SPARK_TEST_PATH,
    SPARK_TRAIN_PATH,
)
from src.models.metrics import classification_metrics, compute_confusion_dict


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, vocab: dict[str, int], max_len: int = 80):
        self.encoded = []
        for t in texts:
            ids = [vocab.get(w, 1) for w in t.split()[:max_len]]
            self.encoded.append(ids if ids else [0])
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.encoded[idx], self.labels[idx]


def collate_embedding_bag(batch):
    texts, offsets, labels = [], [0], []
    for seq, lbl in batch:
        texts.extend(seq)
        offsets.append(offsets[-1] + len(seq))
        labels.append(lbl)
    return (
        torch.tensor(texts, dtype=torch.long),
        torch.tensor(offsets[:-1], dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class SentiLensDeepNet(nn.Module):
    """PyTorch Neural Text Classifier (EmbeddingBag + Residual MLP) for Indonesian Reviews."""

    def __init__(self, vocab_size: int, emb_dim: int = 96, hidden_dim: int = 128, num_classes: int = 3):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, emb_dim, mode="mean", sparse=False)
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, text: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.net(self.emb(text, offsets))


def train_pytorch_nlp(train_texts: list[str], y_train: np.ndarray, test_texts: list[str], y_test: np.ndarray, epochs: int = 8):
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[PyTorch] Training SentiLensDeepNet on device={device} (epochs={epochs})...")

    # Build Indonesian vocabulary (top 25,000 tokens)
    counter = Counter()
    for t in train_texts:
        counter.update(t.split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, cnt in counter.most_common(25000):
        if cnt >= 2:
            vocab[word] = len(vocab)

    train_loader = DataLoader(
        TextDataset(train_texts, y_train, vocab),
        batch_size=512, shuffle=True, collate_fn=collate_embedding_bag,
    )
    test_loader = DataLoader(
        TextDataset(test_texts, y_test, vocab),
        batch_size=1024, shuffle=False, collate_fn=collate_embedding_bag,
    )

    # Mild class weighting to help rare Neutral class without hurting overall accuracy
    counts = np.bincount(y_train, minlength=3).astype(np.float32)
    weights = np.power(counts.sum() / (3.0 * np.maximum(counts, 1.0)), 0.35)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    model = SentiLensDeepNet(vocab_size=len(vocab), emb_dim=96, hidden_dim=128, num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for bt, bo, by in train_loader:
            bt, bo, by = bt.to(device), bo.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bt, bo), by)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())
            nb += 1
        scheduler.step()

        model.eval()
        probs_list = []
        with torch.no_grad():
            for bt, bo, _ in test_loader:
                logits = model(bt.to(device), bo.to(device))
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        probs = np.vstack(probs_list)
        preds = probs.argmax(axis=1)
        m = classification_metrics(y_test, preds)
        history.append({"epoch": ep, "train_loss": round(tot_loss / max(nb, 1), 4), "test_accuracy_pct": m["accuracy_pct"], "test_f1_pct": m["weighted_f1_pct"]})
        print(f"  Epoch {ep:02d}/{epochs} | loss={history[-1]['train_loss']:.4f} | acc={m['accuracy_pct']}% | F1={m['weighted_f1_pct']}%")

    torch.save(model.state_dict(), MODELS_DIR / "sentilens_deepnet.pt")
    elapsed = round(time.time() - t0, 2)
    return probs, history, elapsed


def run_nlp_benchmark() -> None:
    print("[LOAD] Reading Spark-cleaned Indonesian reviews Parquet splits...")
    tr_df = pq.read_table(SPARK_TRAIN_PATH, columns=["clean_text", "sentiment_id", "platform"]).to_pandas()
    te_df = pq.read_table(SPARK_TEST_PATH, columns=["clean_text", "sentiment_id", "platform"]).to_pandas()

    X_tr_txt = tr_df["clean_text"].fillna("").tolist()
    y_tr = tr_df["sentiment_id"].values.astype(int)
    X_te_txt = te_df["clean_text"].fillna("").tolist()
    y_te = te_df["sentiment_id"].values.astype(int)

    print(f"[LOAD] Train: {len(tr_df):,} reviews | Test: {len(te_df):,} reviews")

    # Shared TF-IDF Unigram + Bigram Vectorizer (60,000 Indonesian features)
    t_vec = time.time()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=60000,
        min_df=3,
        sublinear_tf=True,
        stop_words=INDONESIAN_STOPWORDS,
    )
    X_tr_tfidf = vectorizer.fit_transform(X_tr_txt)
    X_te_tfidf = vectorizer.transform(X_te_txt)
    print(f"[TF-IDF] Built {X_tr_tfidf.shape[1]:,} n-gram features in {time.time() - t_vec:.1f}s")

    rows = []
    confusions = {}

    # 1. Multinomial Naive Bayes (TF-IDF)
    t0 = time.time()
    mnb = MultinomialNB(alpha=0.5)
    mnb.fit(X_tr_tfidf, y_tr)
    p_mnb = mnb.predict_proba(X_te_tfidf)
    rt_mnb = round(time.time() - t0, 2)
    rows.append({"model": "TF-IDF + Multinomial Naive Bayes", "runtime_sec": rt_mnb, **classification_metrics(y_te, p_mnb.argmax(1))})

    # 2. Logistic Regression (TF-IDF)
    t0 = time.time()
    lr = LogisticRegression(C=2.0, max_iter=300, random_state=RANDOM_SEED)
    lr.fit(X_tr_tfidf, y_tr)
    p_lr = lr.predict_proba(X_te_tfidf)
    rt_lr = round(time.time() - t0, 2)
    rows.append({"model": "TF-IDF + Logistic Regression", "runtime_sec": rt_lr, **classification_metrics(y_te, p_lr.argmax(1))})

    # 3. Calibrated LinearSVC (TF-IDF)
    t0 = time.time()
    svc = CalibratedClassifierCV(LinearSVC(C=0.6, random_state=RANDOM_SEED), cv=3)
    svc.fit(X_tr_tfidf, y_tr)
    p_svc = svc.predict_proba(X_te_tfidf)
    rt_svc = round(time.time() - t0, 2)
    rows.append({"model": "TF-IDF + LinearSVC (Calibrated SVM)", "runtime_sec": rt_svc, **classification_metrics(y_te, p_svc.argmax(1))})

    # 4. PyTorch Deep Learning (EmbeddingBag + Residual MLP)
    p_dl, dl_hist, rt_dl = train_pytorch_nlp(X_tr_txt, y_tr, X_te_txt, y_te, epochs=8)
    pd.DataFrame(dl_hist).to_csv(METRICS_DIR / "pytorch_training_history.csv", index=False)
    rows.append({"model": "PyTorch DeepNet (Word-Embedding Neural Net)", "runtime_sec": rt_dl, **classification_metrics(y_te, p_dl.argmax(1))})

    # 5. SentiLens Hybrid Ensemble (LinearSVC 45% + LogisticRegression 35% + PyTorch DeepNet 20%)
    p_hybrid = 0.45 * p_svc + 0.35 * p_lr + 0.20 * p_dl
    y_hyb = p_hybrid.argmax(1)
    rows.append({
        "model": "SentiLens Hybrid Ensemble (SVM+LogReg+PyTorch)",
        "runtime_sec": round(rt_svc + rt_lr + rt_dl, 2),
        **classification_metrics(y_te, y_hyb),
    })
    confusions["SentiLens Hybrid Ensemble"] = compute_confusion_dict(y_te, y_hyb)

    # Merge Apache Spark MLlib Distributed NLP Results
    spark_json = METRICS_DIR / "spark_mllib_results.json"
    if spark_json.exists():
        with open(spark_json, "r", encoding="utf-8") as f:
            for item in json.load(f):
                rows.append({k: v for k, v in item.items() if k != "confusion_matrix"})

    comp_df = pd.DataFrame(rows).sort_values("accuracy_pct", ascending=False)
    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    # Export Top Positive & Negative Discriminative Phrases from LogisticRegression
    feature_names = np.array(vectorizer.get_feature_names_out())
    coef_pos = lr.coef_[2]
    coef_neg = lr.coef_[0]
    top_pos_idx = np.argsort(coef_pos)[-15:][::-1]
    top_neg_idx = np.argsort(coef_neg)[-15:][::-1]
    phrase_df = pd.DataFrame({
        "phrase": list(feature_names[top_pos_idx]) + list(feature_names[top_neg_idx]),
        "weight": [round(float(coef_pos[i]), 3) for i in top_pos_idx] + [round(float(coef_neg[i]), 3) for i in top_neg_idx],
        "sentiment": ["Positif"] * 15 + ["Negatif"] * 15,
    })
    phrase_df.to_csv(METRICS_DIR / "top_predictive_phrases.csv", index=False)

    with open(METRICS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "train_rows": int(len(tr_df)),
            "test_rows": int(len(te_df)),
            "confusion_matrix_hybrid": confusions["SentiLens Hybrid Ensemble"],
            "models": comp_df.to_dict(orient="records"),
        }, f, indent=2)

    # Save compact Live Inference Bundle (TF-IDF + Calibrated LinearSVC + LogisticRegression) for Streamlit!
    # Also commit a compact version or keep in models_artifacts/ so dashboard predicts ANY live review in <5ms
    joblib.dump({"vectorizer": vectorizer, "lr": lr, "svc": svc}, LIVE_MODEL_PATH, compress=3)
    size_mb = LIVE_MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"[LIVE MODEL] Saved real-time inference pipeline -> {LIVE_MODEL_PATH.name} ({size_mb:.2f} MB)")

    print("\n================ INDONESIAN SENTIMENT AI BENCHMARK ================")
    print(comp_df[["model", "accuracy_pct", "weighted_f1_pct", "macro_f1_pct", "runtime_sec"]].to_string(index=False))


if __name__ == "__main__":
    run_nlp_benchmark()
