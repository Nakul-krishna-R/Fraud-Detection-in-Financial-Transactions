import click, pandas as pd, json, numpy as np
from .features import engineer, feature_list
from .model import train_ensemble, choose_threshold, save, load, classify
from .config import DEFAULT_THRESHOLD

@click.group()
def cli(): ...

# ----------------------------------------------------------------
@cli.command(help="Train ensemble with a time split and save to models/")
@click.argument("csv", type=click.Path(exists=True))
def train(csv):
    # Same procedure as tools/train_time_split.py (no_step variant):
    # train on step <= q70, pick the threshold on (q70, q80], report test > q80.
    from .model import time_split, evaluate, predict_batch
    df = engineer(pd.read_csv(csv))
    feats = [c for c in feature_list(df) if c != "step"]
    X, y = df[feats].to_numpy(dtype=float), df["fraud"].astype(int).to_numpy()
    tr, va, te, _, _ = time_split(df)
    boosters = train_ensemble(X[tr], y[tr])
    thr = choose_threshold(boosters, X[va], y[va])
    test = evaluate(y[te], predict_batch(boosters, X[te]), thr)
    save(boosters, thr, features=feats, metrics={"test": test})
    click.echo(f"ensemble saved. threshold = {thr:.3f}, test AUPRC = {test['auprc']}")

# ----------------------------------------------------------------
@cli.command(help="Score a single JSON row on stdin or --file")
@click.option("--file", "json_file", type=click.Path(), help="JSON lines file")
def score(json_file):
    boosters, thr = load()
    def handle(d):
        row = engineer(pd.DataFrame([d])).iloc[0]
        vec = row[feature_list(row.to_frame().T)].to_numpy(dtype=float)
        lbl, p = classify(boosters, thr, vec)
        out = {"prob": p, "fraud_flag": int(lbl)}
        click.echo(json.dumps(out))
    if json_file:
        with open(json_file) as f:
            for line in f:
                handle(json.loads(line))
    else:
        handle(json.loads(click.get_text_stream("stdin").read().strip()))
