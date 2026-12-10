"""
Training/serving skew check.

Scores the out-of-time test set (step > 80th percentile) three ways and
reports AUPRC / AUROC for each:

  offline  : features built by features.engineer() on the full CSV (as in training)
  api_empty : API feature code with no snapshot (ID maps and counters empty)
  api_seeded: API feature code, state loaded from a snapshot built with
              tools/build_serving_state.py --until-step <cut>
              (what a freshly started container sees in production)

Usage:  python tools/serving_skew_check.py [path/to/bs140513_032310.csv]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from banksim_fraud import api
from banksim_fraud.features import engineer
sys.path.insert(0, "tools")
from build_serving_state import build
from banksim_fraud.model import predict_batch

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/bs140513_032310.csv"


def to_txn(r) -> api.Txn:
    return api.Txn(
        step=int(r.step), customer=r.customer, merchant=r.merchant,
        age=r.age, gender=r.gender, category=r.category, amount=float(r.amount),
        zipcodeOri=int(r.zipcodeOri), zipMerchant=int(r.zipMerchant),
    )


def api_features(rows: pd.DataFrame, snapshot) -> np.ndarray:
    state = api.FeatureState(snapshot)
    return np.vstack([state.vector(to_txn(r)) for r in rows.itertuples(index=False)])


def report(name, y, p):
    res = {"auprc": round(float(average_precision_score(y, p)), 4),
           "auroc": round(float(roc_auc_score(y, p)), 4),
           "flagged": int((p >= api.THRESHOLD).sum()),
           "recall_at_thr": round(float(((p >= api.THRESHOLD) & (y == 1)).sum() / y.sum()), 4)}
    print(f"{name:10s} {res}")
    return res


def main():
    raw = pd.read_csv(CSV)
    for c in ["customer", "merchant", "age", "gender", "category", "zipcodeOri", "zipMerchant"]:
        raw[c] = raw[c].astype(str).str.strip("'")
    raw["zipcodeOri"] = raw["zipcodeOri"].astype(int)
    raw["zipMerchant"] = raw["zipMerchant"].astype(int)
    cut = raw["step"].quantile(0.80)
    raw = raw.sort_values("step", kind="stable").reset_index(drop=True)
    test = raw["step"] > cut
    y = raw.loc[test, "fraud"].to_numpy()
    print(f"rows={len(raw)} test_rows={test.sum()} test_fraud={y.sum()} threshold={api.THRESHOLD:.4f}")

    results = {}
    t = time.time()
    off = engineer(raw)
    off = off[off["step"] > cut]
    # engineer() reorders rows, so align labels from its own output
    results["offline"] = report("offline", off["fraud"].to_numpy(),
                                predict_batch(api.boosters, off[api.FEATURES].to_numpy(dtype=float)))

    Xe = api_features(raw[test], None)
    results["api_empty"] = report("api_empty", y, predict_batch(api.boosters, Xe))

    snap = build(CSV, int(cut))
    Xs = api_features(raw[test], snap)
    results["api_seeded"] = report("api_seeded", y, predict_batch(api.boosters, Xs))
    print(f"elapsed {time.time() - t:.0f}s")
    json.dump(results, open("assets/serving_skew.json", "w"), indent=2)


if __name__ == "__main__":
    main()
