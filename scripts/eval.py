# scripts/eval.py
import pandas as pd
import numpy as np
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.append(str(BASE))

from models.nmf_recommender import NMFRecommender  # noqa: E402

DATA = BASE / "data" / "processed"

def hit_rate_at_k(model, train_df, test_df, k=10):
    hits = 0
    total = 0
    for _, row in test_df.iterrows():
        u = row["user_id"]
        target = row["game_id"]
        recs = model.recommend(u, top_k=k)
        if target in recs:
            hits += 1
        total += 1
    return hits / max(total, 1)

def precision_recall_at_k(model, train_df, test_df, k=10):
    # test has exactly 1 item per user (leave-one-out), so:
    # Precision@K = Hit@K / K (averaged over users)
    # Recall@K = Hit@K / 1 == Hit@K
    users = test_df["user_id"].values
    precisions, recalls = [], []
    for _, row in test_df.iterrows():
        u = row["user_id"]
        target = row["game_id"]
        recs = model.recommend(u, top_k=k)
        hit = 1 if target in recs else 0
        precisions.append(hit / k)
        recalls.append(hit)  # single relevant item per user
    return float(np.mean(precisions)), float(np.mean(recalls))

def apk(actual_item, predicted_list, k=10):
    """Average Precision for a single user with 1 relevant item."""
    if k == 0:
        return 0.0
    pred = predicted_list[:k]
    if actual_item in pred:
        idx = pred.index(actual_item)
        # precision at the rank position (1-based)
        return 1.0 / (idx + 1)
    return 0.0

def map_at_k(model, test_df, k=10):
    ap = []
    for _, row in test_df.iterrows():
        u = row["user_id"]
        target = row["game_id"]
        recs = model.recommend(u, top_k=k)
        ap.append(apk(target, recs, k))
    return float(np.mean(ap))

def main(k=10):
    train = pd.read_csv(DATA / "interactions_train.csv")
    test = pd.read_csv(DATA / "interactions_test.csv")

    model = NMFRecommender(n_factors=40)
    model.fit(train)

    hr = hit_rate_at_k(model, train, test, k=k)
    prec, rec = precision_recall_at_k(model, train, test, k=k)
    m = map_at_k(model, test, k=k)

    print(f"HitRate@{k}: {hr:.4f}")
    print(f"Precision@{k}: {prec:.4f}")
    print(f"Recall@{k}: {rec:.4f}")
    print(f"MAP@{k}: {m:.4f}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()
    main(k=args.k)