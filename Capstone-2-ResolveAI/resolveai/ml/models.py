"""Customer ML models used as agent tools (Module 2: classification + clustering).

- Churn model: GradientBoostingClassifier on behavioural features -> churn probability.
- Segmentation: KMeans (k=4) on RFM-style features -> loyalty tier (Platinum/Gold/Silver/Bronze).

Training data is a synthetic history of 3,000 customers whose churn label follows a known
logistic rule plus noise, so the model's behaviour is explainable and reproducible.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CHURN_FEATURES = [
    "tenure_months",
    "orders_90d",
    "avg_order_value",
    "complaints_90d",
    "days_since_last_order",
    "late_deliveries",
    "refunds_count",
]
SEGMENT_FEATURES = ["total_spend", "orders_90d", "days_since_last_order"]
TIERS = ["Bronze", "Silver", "Gold", "Platinum"]  # ascending value
MODEL_FILE = "customer_models.joblib"


def _churn_logit(f: dict) -> float:
    return (
        -2.2
        + 0.7 * f["complaints_90d"]
        + 0.6 * f["late_deliveries"]
        + 0.025 * f["days_since_last_order"]
        - 0.25 * f["orders_90d"]
        - 0.02 * f["tenure_months"]
        + 0.3 * f["refunds_count"]
    )


def synthetic_history(n: int = 3000, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    X, X_seg, y = [], [], []
    for _ in range(n):
        f = {
            "tenure_months": rng.randint(1, 72),
            "orders_90d": rng.randint(0, 12),
            "avg_order_value": rng.choice([600, 1000, 1500, 2200, 3500, 5000, 8000]),
            "complaints_90d": rng.choices([0, 1, 2, 3, 4, 5], weights=[55, 20, 10, 7, 5, 3])[0],
            "days_since_last_order": rng.randint(0, 150),
            "late_deliveries": rng.choices([0, 1, 2, 3, 4], [60, 20, 10, 6, 4])[0],
            "refunds_count": rng.randint(0, 4),
        }
        spend = f["avg_order_value"] * (f["orders_90d"] * 3 + f["tenure_months"] * 0.8 + 1)
        p = 1 / (1 + math.exp(-(_churn_logit(f) + rng.gauss(0, 0.6))))
        X.append([f[k] for k in CHURN_FEATURES])
        X_seg.append([math.log1p(spend), f["orders_90d"], f["days_since_last_order"]])
        y.append(1 if rng.random() < p else 0)
    return np.array(X, dtype=float), np.array(X_seg, dtype=float), np.array(y)


def train(models_dir: Path) -> dict:
    """Train the customer models and save them with joblib.

    1. X, X_seg, y = synthetic_history(); split 80/20 (stratified, random_state=42).
    2. Churn: GradientBoostingClassifier(random_state=42) -> report ROC-AUC on the test split.
    3. Segmentation: StandardScaler + KMeans(n_clusters=4, n_init=10, random_state=42) on X_seg.
    4. Map cluster ids to TIERS (Bronze..Platinum) by RFM VALUE in standardised space:
       value = monetary + frequency - recency  (centers[:, 0] + centers[:, 1] - centers[:, 2]).
       Ranking by spend alone wrongly labels lapsed big spenders "Platinum" (see the tests).
    5. joblib.dump({"churn", "scaler", "kmeans", "tier_map", "auc"}, models_dir / MODEL_FILE); call _load.cache_clear().
    Return {"churn_auc": ..., "positive_rate": ..., "tiers": tier_map}.
    """
    X, X_seg, y = synthetic_history()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    churn = GradientBoostingClassifier(random_state=42)
    churn.fit(X_train, y_train)
    auc = float(roc_auc_score(y_test, churn.predict_proba(X_test)[:, 1]))

    scaler = StandardScaler()
    X_seg_scaled = scaler.fit_transform(X_seg)
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
    cluster_ids = kmeans.fit_predict(X_seg_scaled)
    centers = kmeans.cluster_centers_
    cluster_values = centers[:, 0] + centers[:, 1] - centers[:, 2]
    tier_map = {
        int(cluster_id): tier
        for tier, cluster_id in zip(TIERS, np.argsort(cluster_values))
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"churn": churn, "scaler": scaler, "kmeans": kmeans, "tier_map": tier_map, "auc": auc},
        models_dir / MODEL_FILE,
    )
    _load.cache_clear()
    return {"churn_auc": auc, "positive_rate": float(y.mean()), "tiers": tier_map}


@lru_cache(maxsize=4)
def _load(models_dir: str) -> dict:
    path = Path(models_dir) / MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m resolveai setup` first")
    return joblib.load(path)


def churn_probability(customer: dict, models_dir: Path) -> float:
    model = _load(str(models_dir))["churn"]
    x = np.array([[float(customer[k]) for k in CHURN_FEATURES]])
    return round(float(model.predict_proba(x)[0, 1]), 3)


def loyalty_tier(customer: dict, models_dir: Path) -> str:
    b = _load(str(models_dir))
    x = np.array([[math.log1p(customer["total_spend"]), customer["orders_90d"], customer["days_since_last_order"]]])
    return b["tier_map"][int(b["kmeans"].predict(b["scaler"].transform(x))[0])]
