import json, numpy as np
from pathlib import Path
import lightgbm as lgb
from typing import List
from .config import MODEL_DIR, DEFAULT_THRESHOLD, NUM_MODELS, UNDERSAMPLE_RATIO

# ----------------------------------------------------------------
def train_ensemble(X, y, ratio=UNDERSAMPLE_RATIO, n_models=NUM_MODELS) -> List[lgb.Booster]:
    from imblearn.under_sampling import RandomUnderSampler  # training only
    boosters = []
    for k in range(n_models):
        rus = RandomUnderSampler(sampling_strategy=ratio, random_state=200+k)
        X_r, y_r = rus.fit_resample(X, y)
        lgbm = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.07,
            num_leaves=63, random_state=200+k, verbose=-1)
        lgbm.fit(X_r, y_r)
        boosters.append(lgbm.booster_)
    return boosters

# ----------------------------------------------------------------
def choose_threshold(boosters, X_val, y_val, min_precision=0.90):
    from sklearn.metrics import precision_recall_curve  # training only
    proba = np.mean([b.predict(X_val) for b in boosters], axis=0)
    prec, rec, thr = precision_recall_curve(y_val, proba)
    idx  = np.where(prec[:-1] >= min_precision)[0]   # last PR point has no threshold
    if len(idx) == 0:
        raise ValueError(f"no threshold reaches precision {min_precision} on validation")
    best = idx[np.argmax(rec[idx])]        # highest recall among those points
    return float(thr[best])


# ----------------------------------------------------------------
def time_split(df, val_quantile=0.70, test_quantile=0.80):
    """Split by step: train <= q70, validation (q70, q80], test > q80.
    Same cut points as tools/model_comparison.py."""
    val_cut, test_cut = df["step"].quantile(val_quantile), df["step"].quantile(test_quantile)
    train = df["step"] <= val_cut
    val = (df["step"] > val_cut) & (df["step"] <= test_cut)
    test = df["step"] > test_cut
    return train, val, test, float(val_cut), float(test_cut)


def evaluate(y, proba, threshold) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score  # training only
    flag = proba >= threshold
    tp = int((flag & (y == 1)).sum())
    return {
        "auprc": round(float(average_precision_score(y, proba)), 4),
        "auroc": round(float(roc_auc_score(y, proba)), 4),
        "flagged": int(flag.sum()), "true_positives": tp,
        "false_positives": int(flag.sum()) - tp, "missed": int((y == 1).sum()) - tp,
        "precision": round(tp / max(int(flag.sum()), 1), 4),
        "recall": round(tp / int((y == 1).sum()), 4),
    }


# ----------------------------------------------------------------
def save(boosters: List[lgb.Booster], threshold: float, features=None, metrics=None):
    MODEL_DIR.mkdir(exist_ok=True)
    for old in MODEL_DIR.glob("booster_*.txt"):
        old.unlink()
    if features is not None:
        (MODEL_DIR / "features.json").write_text(json.dumps(list(features)))
    if metrics is not None:
        (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for i, b in enumerate(boosters):
        b.save_model(MODEL_DIR / f"booster_{i}.txt")
    (MODEL_DIR / "threshold.json").write_text(json.dumps({"threshold": threshold}))

# ----------------------------------------------------------------
def load():
    boosters = [lgb.Booster(model_file=str(p))
                for p in sorted(MODEL_DIR.glob("booster_*.txt"))]
    if (MODEL_DIR / "threshold.json").exists():
        thr = json.loads((MODEL_DIR / "threshold.json").read_text())["threshold"]
    else:
        thr = DEFAULT_THRESHOLD
    return boosters, thr

# ----------------------------------------------------------------
def predict_proba(boosters: List[lgb.Booster], row_vec: np.ndarray) -> float:
    return float(np.mean([b.predict(row_vec.reshape(1, -1)) for b in boosters]))

def classify(boosters: List[lgb.Booster], threshold: float, row_vec: np.ndarray):
    p = predict_proba(boosters, row_vec)
    return int(p >= threshold), p

# ----------------------------------------------------------------
def predict_batch(boosters: List[lgb.Booster], X: np.ndarray) -> np.ndarray:
    preds = np.stack([b.predict(X) for b in boosters])
    return np.mean(preds, axis=0)

