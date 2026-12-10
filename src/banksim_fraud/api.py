"""
FastAPI service for real time BankSim fraud scoring.

  POST /score   -> {"fraud_flag": bool, "probability": float}
  GET  /health  -> model and state metadata (GET /alive kept for the dashboard)

The request carries the raw BankSim fields. The service rebuilds the 39 training
features with the same definitions as features.engineer():

  * customer / merchant are mapped to the integer codes used in training
    (from models/serving_state.json); unseen IDs get code -1
  * per customer, per merchant and per pair counters start from the snapshot
    in serving_state.json, not from zero, so a cold container sees the same
    feature ranges the model was trained on
  * rolling windows are right closed, (t - 1h, t] and (t - 24h, t], and the
    24 h z-score uses the sample std (ddof=1), matching pandas .rolling()

State lives in process memory: it is per replica and is rebuilt from the
snapshot on every cold start. See README "Limitations".
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Literal, Optional, Tuple, Union

import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from .config import MODEL_DIR
from .model import classify, load

__version__ = "0.2.0"

STATE_PATH = Path(os.getenv("SERVING_STATE", MODEL_DIR / "serving_state.json"))

boosters, THRESHOLD = load()
FEATURES: list[str] = json.loads((MODEL_DIR / "features.json").read_text())

Age = Literal["0", "1", "2", "3", "4", "5", "6", "U"]
Gender = Literal["E", "F", "M", "U"]
Category = Literal[
    "es_barsandrestaurants", "es_contents", "es_fashion", "es_food", "es_health",
    "es_home", "es_hotelservices", "es_hyper", "es_leisure", "es_otherservices",
    "es_sportsandtoys", "es_tech", "es_transportation", "es_travel",
    "es_wellnessandbeauty",
]


class Txn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0, description="Hours since the simulation start")
    customer: Union[str, int]
    merchant: Union[str, int]
    age: Age
    gender: Gender
    category: Category
    amount: float = Field(ge=0, le=1_000_000)
    zipcodeOri: int = 28007
    zipMerchant: int = 28007
    fraud: Optional[int] = None  # accepted for replay files, ignored


class ScoreOut(BaseModel):
    fraud_flag: bool
    probability: float


# ------------------------------------------------------------------
class FeatureState:
    """Rolling per customer / merchant state used to build features."""

    def __init__(self, snapshot: Optional[dict] = None):
        self.lock = threading.Lock()
        self.reset(snapshot)

    def reset(self, snapshot: Optional[dict] = None):
        s = snapshot or {}
        self.as_of_step = s.get("as_of_step")
        self.cust_codes: Dict[str, int] = s.get("customer_codes", {})
        self.merch_codes: Dict[str, int] = s.get("merchant_codes", {})
        self.cust_cnt: Dict[int, int] = defaultdict(int, {int(k): v for k, v in s.get("cust_cnt", {}).items()})
        self.merch_cnt: Dict[int, int] = defaultdict(int, {int(k): v for k, v in s.get("merch_cnt", {}).items()})
        self.pair_cnt: Dict[Tuple[int, int], int] = defaultdict(int)
        for k, v in s.get("pair_cnt", {}).items():
            a, b = k.split("|")
            self.pair_cnt[(int(a), int(b))] = v
        self.last_step: Dict[int, int] = {int(k): v for k, v in s.get("last_step", {}).items()}
        self.buf: Dict[int, Deque[Tuple[int, float]]] = defaultdict(lambda: deque(maxlen=500))
        for k, rows in s.get("cust_buf", {}).items():
            self.buf[int(k)].extend((int(st), float(a)) for st, a in rows)

    @staticmethod
    def _key(x: Union[str, int]) -> str:
        return str(x).strip().strip("'")

    def features(self, tx: Txn) -> Dict[str, float]:
        cust = self.cust_codes.get(self._key(tx.customer), -1)
        merch = self.merch_codes.get(self._key(tx.merchant), -1)
        step = tx.step

        with self.lock:
            buf = self.buf[cust]
            buf.append((step, tx.amount))
            while buf and buf[0][0] <= step - 24:
                buf.popleft()
            amounts = np.array([a for _, a in buf])
            sd = amounts.std(ddof=1) if len(amounts) > 1 else 0.0
            z24 = float((tx.amount - amounts.mean()) / sd) if sd > 0 else 0.0
            cnt_1h = sum(1 for s, _ in buf if s > step - 1)

            prev = self.last_step.get(cust)
            tslast = float((step - prev) * 3600) if prev is not None else 0.0
            self.last_step[cust] = step

            pair = self.pair_cnt[(cust, merch)]
            self.pair_cnt[(cust, merch)] += 1
            self.cust_cnt[cust] += 1
            self.merch_cnt[merch] += 1
            cust_n, merch_n = self.cust_cnt[cust], self.merch_cnt[merch]

        row = {
            "step": step, "customer": cust, "merchant": merch, "amount": tx.amount,
            "zipcodeOri": tx.zipcodeOri, "zipMerchant": tx.zipMerchant,
            "time_since_last_txn": tslast,
            "is_night_txn": int(step % 24 < 6),
            "txn_count_1h": cnt_1h,
            "txn_amount_sum_24h": float(amounts.sum()),
            "amount_zscore_24h": z24,
            "pair_txn_count_sofar": pair,
            "is_first_interaction": int(pair == 0),
            "cust_txn_count_sofar": cust_n,
            "merch_txn_count_sofar": merch_n,
            f"age_{tx.age}": 1, f"gender_{tx.gender}": 1, f"category_{tx.category}": 1,
        }
        return row

    def vector(self, tx: Txn) -> np.ndarray:
        row = self.features(tx)
        return np.array([row.get(c, 0.0) for c in FEATURES], dtype=float)


def _load_snapshot() -> Optional[dict]:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else None


STATE = FeatureState(_load_snapshot())

# ------------------------------------------------------------------
app = FastAPI(title="BankSim Fraud API", version=__version__)


@app.middleware("http")
async def server_timing(request: Request, call_next):
    """Expose in-container processing time so latency can be split into
    network time and model time when measured from outside."""
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": __version__,
        "models_loaded": len(boosters),
        "threshold": round(THRESHOLD, 4),
        "state_as_of_step": STATE.as_of_step,
        "known_customers": len(STATE.cust_codes),
        "known_merchants": len(STATE.merch_codes),
    }


@app.get("/alive")
def alive():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreOut)
def score(txn: Txn):
    label, prob = classify(boosters, THRESHOLD, STATE.vector(txn))
    return {"fraud_flag": bool(label), "probability": round(prob, 6)}
