import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from banksim_fraud import api
from banksim_fraud.features import engineer

client = TestClient(api.app)

NORMAL = {"step": 180, "customer": "C1093826151", "merchant": "M348934600", "age": "4",
          "gender": "M", "category": "es_transportation", "amount": 4.55}
# Pattern taken from a labelled fraud at step 179 in BankSim
FRAUD = {"step": 180, "customer": "C2113737065", "merchant": "M480139044", "age": "2",
         "gender": "F", "category": "es_health", "amount": 466.35}


@pytest.fixture(autouse=True)
def fresh_state():
    """Every test starts from the shipped snapshot, so tests do not leak state."""
    api.STATE.reset(api._load_snapshot())
    yield


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] == 5
    assert body["known_merchants"] == 50


def test_score_valid_normal_transaction():
    r = client.post("/score", json=NORMAL)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"fraud_flag", "probability"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["fraud_flag"] is False


def test_score_flags_known_fraud_pattern():
    r = client.post("/score", json=FRAUD)
    assert r.status_code == 200
    assert r.json()["fraud_flag"] is True


@pytest.mark.parametrize("patch", [
    {"category": "es_crypto"},          # unknown category
    {"age": "9"},                        # unknown age band
    {"amount": -5},                      # negative amount
    {"step": -1},                        # negative step
    {"unexpected": 1},                   # extra field
])
def test_score_rejects_invalid_input(patch):
    r = client.post("/score", json={**NORMAL, **patch})
    assert r.status_code == 422


def test_score_rejects_missing_field():
    payload = {k: v for k, v in NORMAL.items() if k != "amount"}
    assert client.post("/score", json=payload).status_code == 422


def test_features_match_training_definitions():
    """Serving features must equal features.engineer() for one customer's history.

    A second customer with its own merchant is included so the rolling code
    runs over more than one group; only C1's rows are compared.
    """
    steps = [0, 0, 1, 5, 23, 24, 25, 48, 48, 60]
    amounts = [10.0, 30.0, 5.0, 100.0, 7.5, 12.0, 12.0, 300.0, 1.0, 40.0]
    merchants = ["M1", "M2", "M1", "M1", "M3", "M1", "M2", "M3", "M3", "M1"]
    df = pd.DataFrame({"step": steps, "customer": "C1", "age": "3", "gender": "F",
                       "zipcodeOri": "28007", "merchant": merchants, "zipMerchant": "28007",
                       "category": "es_food", "amount": amounts, "fraud": 0})
    other = df.head(3).assign(customer="C2", merchant="M9")
    full = engineer(pd.concat([df, other], ignore_index=True))
    expected = full[full["customer"] == 0].sort_values("step", kind="stable")

    snap = {"customer_codes": {"C1": 0}, "merchant_codes": {"M1": 0, "M2": 1, "M3": 2}}
    state = api.FeatureState(snap)
    cols = ["time_since_last_txn", "is_night_txn", "txn_count_1h", "txn_amount_sum_24h",
            "amount_zscore_24h", "pair_txn_count_sofar", "is_first_interaction",
            "cust_txn_count_sofar", "merch_txn_count_sofar"]
    got = pd.DataFrame([state.features(api.Txn(**r)) for r in df.drop(columns="fraud").to_dict("records")])
    np.testing.assert_allclose(got[cols].to_numpy(float), expected[cols].to_numpy(float), rtol=1e-9, atol=1e-9)



def test_merchant_counter_is_chronological():
    """merch_txn_count_sofar must count in time order across customers, the
    only order a live service can reproduce (an earlier engineer() counted
    in customer ID order)."""
    df = pd.DataFrame({"step": [0, 1, 2, 3], "customer": ["C9", "C1", "C9", "C1"],
                       "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1",
                       "zipMerchant": "28007", "category": "es_food",
                       "amount": [1.0, 2.0, 3.0, 4.0], "fraud": 0})
    out = engineer(df).sort_values("step")
    assert out["merch_txn_count_sofar"].tolist() == [1, 2, 3, 4]


def test_served_feature_list_matches_model():
    assert all(b.num_feature() == len(api.FEATURES) for b in api.boosters)
    assert "step" not in api.FEATURES   # dropped: live steps are always beyond training range
