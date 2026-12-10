"""
Feature-engineering functions for BankSim
----------------------------------------
Temporal and lightweight relational features.

All "so far" counters and rolling windows are computed in time order
(by step, ties kept in file order), which is the only order a live scoring
service can reproduce. An earlier version sorted by customer first, so
merch_txn_count_sofar counted in customer ID order, and amount_zscore_24h
was 0 on every row; both are fixed here.
"""
import pandas as pd, numpy as np
from typing import List

# ------------------------------------------------------------------
# main "engineer" function
# ------------------------------------------------------------------
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ---- basic cleanup expected on fresh CSV ----------------------
    obj_cols = ["customer", "merchant", "age", "gender", "category"]
    for c in obj_cols + ["zipcodeOri", "zipMerchant"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip("'")

    df["zipcodeOri"]  = df["zipcodeOri"].astype(int)
    df["zipMerchant"] = df["zipMerchant"].astype(int)

    for col in ["customer", "merchant"]:
        df[col] = df[col].astype("category").cat.codes

    df = pd.get_dummies(df, columns=["age", "gender", "category"], drop_first=True)

    # ---- chronological order -------------------------------------
    df["_order"] = np.arange(len(df))
    df = df.sort_values(["step", "_order"]).reset_index(drop=True)
    df["timestamp"] = pd.to_datetime("2025-01-01") + pd.to_timedelta(df["step"], unit="h")

    df["time_since_last_txn"] = (
        df.groupby("customer")["timestamp"].diff().dt.total_seconds().fillna(0)
    )
    df["is_night_txn"] = df["timestamp"].dt.hour.between(0, 5).astype(int)

    # rolling windows per customer, right closed: (t - w, t].
    # groupby().rolling() returns rows grouped by customer, in the order of
    # `by_cust`, so values are mapped back to df through by_cust.index.
    by_cust = df.sort_values(["customer", "step", "_order"])

    def roll(window: str):
        return by_cust.groupby("customer").rolling(window, on="timestamp")["amount"]

    def back(s: pd.Series) -> pd.Series:
        return pd.Series(s.to_numpy(), index=by_cust.index)

    df["txn_count_1h"]       = back(roll("1h").count()).astype(int)
    df["txn_amount_sum_24h"] = back(roll("24h").sum())

    mu = back(roll("24h").mean())
    sd = back(roll("24h").std())          # sample std (ddof=1), NaN for one row
    z = (df["amount"] - mu) / sd
    df["amount_zscore_24h"] = z.where(sd > 0, 0.0).fillna(0.0)

    # relational counts, in time order
    df["pair_txn_count_sofar"]  = df.groupby(["customer", "merchant"]).cumcount()
    df["is_first_interaction"]  = (df["pair_txn_count_sofar"] == 0).astype(int)
    df["cust_txn_count_sofar"]  = df.groupby("customer").cumcount() + 1
    df["merch_txn_count_sofar"] = df.groupby("merchant").cumcount() + 1

    return df.drop(columns=["timestamp", "_order"])

# list of numeric/boolean columns after engineering (filled at runtime)
def feature_list(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in ("fraud",)]
