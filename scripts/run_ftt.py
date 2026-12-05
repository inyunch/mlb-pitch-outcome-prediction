"""Train the FT-Transformer on the same split as run_experiments.py and add it
to results/model_comparison.csv + results/test_probas.npz.

usage: python scripts/run_ftt.py --data data/ml_dataset.csv
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from src import data as D
from src.ftt import FTTClassifier
from src.metrics import summarize, hierarchical

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ml_dataset.csv")
ap.add_argument("--out", default="results")
ap.add_argument("--epochs", type=int, default=12)
args = ap.parse_args()

df = D.engineer(D.clean(D.load_raw(args.data)))
train, test = D.split_by_game(df)
tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=1).split(train, groups=train["game_pk"]))
tr, va = train.iloc[tr_i], train.iloc[va_i]
prep = D.Preprocessor(mode="tree").fit(tr)
t = time.time()
m = FTTClassifier(epochs=args.epochs, patience=3, batch=1024, lr=1e-3, d=32, n_heads=4, n_layers=3, d_ff=64)
m.fit(prep.transform(tr), tr["y"].values, prep.transform(va), va["y"].values, log=lambda s: print(s, flush=True))
proba = m.predict_proba(prep.transform(test))
s = summarize(test["y"].values, proba); s.update(hierarchical(test["y"].values, proba))
s.update(model="FT-Transformer", fit_s=time.time() - t, n_trees=len(m.history))
print({k: round(v, 4) for k, v in s.items() if isinstance(v, float)})
cmp_ = pd.read_csv(f"{args.out}/model_comparison.csv")
cmp_ = pd.concat([cmp_[cmp_.model != "FT-Transformer"], pd.DataFrame([s])])
cmp_.to_csv(f"{args.out}/model_comparison.csv", index=False)
P = dict(np.load(f"{args.out}/test_probas.npz")); P["FT-Transformer"] = proba
np.savez_compressed(f"{args.out}/test_probas.npz", **P)
pd.Series(m.history, name="val_logloss").to_csv(f"{args.out}/ftt_history.csv")
