"""
Build models/serving_state.json: everything the API needs to reproduce the
training features for a live transaction.

  * customer / merchant ID -> integer code, exactly as features.engineer()
    assigns them (pandas category codes over the training CSV)
  * running counters (per customer, per merchant, per customer-merchant pair),
    last transaction time and 24 h amount buffer per customer, as of --until-step

Without this, a freshly started container scores every merchant as brand new,
which is far outside what the model saw in training.

Usage:
  python tools/build_serving_state.py data/bs140513_032310.csv            # full history
  python tools/build_serving_state.py data/bs140513_032310.csv --until-step 143
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def build(csv: str, until_step: int | None) -> dict:
    df = pd.read_csv(csv)
    for c in ["customer", "merchant"]:
        df[c] = df[c].astype(str).str.strip("'")

    cust_codes = {v: i for i, v in enumerate(df["customer"].astype("category").cat.categories)}
    merch_codes = {v: i for i, v in enumerate(df["merchant"].astype("category").cat.categories)}

    hist = df if until_step is None else df[df["step"] <= until_step]
    c = hist["customer"].map(cust_codes)
    m = hist["merchant"].map(merch_codes)
    last_step = int(hist["step"].max())

    recent = hist[hist["step"] > last_step - 24]
    buf = (recent.assign(code=recent["customer"].map(cust_codes))
           .groupby("code")[["step", "amount"]]
           .apply(lambda g: g.values.tolist()))

    return {
        "as_of_step": last_step,
        "customer_codes": cust_codes,
        "merchant_codes": merch_codes,
        "cust_cnt": {int(k): int(v) for k, v in c.value_counts().items()},
        "merch_cnt": {int(k): int(v) for k, v in m.value_counts().items()},
        "pair_cnt": {f"{a}|{b}": int(n) for (a, b), n in
                     pd.DataFrame({"c": c, "m": m}).value_counts().items()},
        "last_step": {int(k): int(v) for k, v in
                      hist.assign(code=c).groupby("code")["step"].max().items()},
        "cust_buf": {int(k): [[int(s), float(a)] for s, a in v] for k, v in buf.items()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--until-step", type=int, default=None)
    ap.add_argument("--out", default="models/serving_state.json")
    a = ap.parse_args()
    state = build(a.csv, a.until_step)
    Path(a.out).write_text(json.dumps(state, separators=(",", ":")))
    print(f"wrote {a.out}: as_of_step={state['as_of_step']} customers={len(state['customer_codes'])} "
          f"merchants={len(state['merchant_codes'])} pairs={len(state['pair_cnt'])}")
