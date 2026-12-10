"""
Retrain the served LightGBM ensemble with a proper time split and save it.

  train       step <= 70th percentile
  validation  70th to 80th percentile   (threshold and variant choice)
  test        step > 80th percentile    (reported once, never used for choices)

Two feature variants are trained:
  all_features  the original 39 columns
  no_step       drops `step` (the hour index keeps growing in production, so a
                live service only ever sees values beyond the training range)

Selection rule, fixed before looking at test: keep no_step unless dropping
`step` costs more than 0.01 AUPRC on validation.

Usage:  PYTHONPATH=src python tools/train_time_split.py [data/bs140513_032310.csv]
Writes models/booster_*.txt, threshold.json, features.json, metrics.json.
"""
import json
import sys
import time

import pandas as pd

from banksim_fraud.features import engineer, feature_list
from banksim_fraud.model import (choose_threshold, evaluate, predict_batch, save,
                                 time_split, train_ensemble)

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/bs140513_032310.csv"


def main():
    df = engineer(pd.read_csv(CSV))
    y = df["fraud"].astype(int).to_numpy()
    tr, va, te, val_cut, test_cut = time_split(df)
    print(f"train {tr.sum()} rows ({y[tr].sum()} fraud), val {va.sum()} ({y[va].sum()}), "
          f"test {te.sum()} ({y[te].sum()}); cuts step<={val_cut:.0f}, <={test_cut:.0f}")

    all_feats = feature_list(df)
    variants = {"all_features": all_feats, "no_step": [c for c in all_feats if c != "step"]}
    results, models = {}, {}
    for name, feats in variants.items():
        t = time.time()
        X = df[feats].to_numpy(dtype=float)
        boosters = train_ensemble(X[tr], y[tr])
        thr = choose_threshold(boosters, X[va], y[va])
        results[name] = {
            "n_features": len(feats), "threshold": round(thr, 4),
            "validation": evaluate(y[va], predict_batch(boosters, X[va]), thr),
            "test": evaluate(y[te], predict_batch(boosters, X[te]), thr),
            "train_seconds": round(time.time() - t, 1),
        }
        models[name] = (boosters, thr, feats)
        print(name, json.dumps(results[name], indent=1))

    gap = results["all_features"]["validation"]["auprc"] - results["no_step"]["validation"]["auprc"]
    chosen = "no_step" if gap <= 0.01 else "all_features"
    print(f"validation AUPRC cost of dropping step: {gap:+.4f} -> chosen: {chosen}")

    boosters, thr, feats = models[chosen]
    metrics = {"chosen": chosen, "selection_rule": "drop step unless it costs > 0.01 validation AUPRC",
               "split": {"val_cut_step": val_cut, "test_cut_step": test_cut,
                         "train_rows": int(tr.sum()), "val_rows": int(va.sum()), "test_rows": int(te.sum())},
               "variants": results}
    save(boosters, thr, features=feats, metrics=metrics)
    print("saved", chosen, "threshold", round(thr, 4))


if __name__ == "__main__":
    main()
