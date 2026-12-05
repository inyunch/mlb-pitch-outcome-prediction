"""Train every model, save test-set probabilities + metric tables.

usage: python scripts/run_experiments.py --data data/ml_dataset.csv
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src import data as D, models as M
from src.metrics import summarize, hierarchical

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ml_dataset.csv")
ap.add_argument("--out", default="results")
ap.add_argument("--skip", nargs="*", default=[])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

df = D.engineer(D.clean(D.load_raw(args.data)))
train, test = D.split_by_game(df)               # same split as the original notebook
# inner validation split (by game) for early stopping / model selection
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=1)
tr_i, va_i = next(gss.split(train, groups=train["game_pk"]))
tr, va = train.iloc[tr_i], train.iloc[va_i]
print(f"train {len(tr)}  val {len(va)}  test {len(test)}  games {df.game_pk.nunique()}")

rows, probas = [], {}

def record(name, proba, extra=None):
    m = summarize(test["y"].values, proba); m.update(hierarchical(test["y"].values, proba))
    m["model"] = name; m.update(extra or {}); rows.append(m)
    probas[name] = proba
    print(f"{name:28s} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} logloss={m['log_loss']:.4f}")

# ---------------- main model comparison (all features) ----------------------
lin = D.Preprocessor(mode="linear").fit(tr)
Xtr_l, Xva_l, Xte_l = lin.transform(tr), lin.transform(va), lin.transform(test)
tree = D.Preprocessor(mode="tree").fit(tr)
Xtr_t, Xva_t, Xte_t = tree.transform(tr), tree.transform(va), tree.transform(test)
ytr, yva = tr["y"].values, va["y"].values

record("Majority class", M.fit_majority(Xtr_l, ytr).predict_proba(Xte_l))
# "count-only" logistic regression: what does the ball-strike count alone buy?
cnt = D.Preprocessor(features=["balls", "strikes"], mode="linear").fit(tr)
record("LogReg (count only)", M.fit_logreg(cnt.transform(tr), ytr).predict_proba(cnt.transform(test)))
t = time.time(); lr = M.fit_logreg(Xtr_l, ytr); record("Logistic regression", lr.predict_proba(Xte_l), {"fit_s": time.time() - t})
if "mlp" not in args.skip:
    t = time.time(); mlp = M.fit_mlp(np.vstack([Xtr_l, Xva_l]), np.r_[ytr, yva])
    record("MLP (256-128)", mlp.predict_proba(Xte_l), {"fit_s": time.time() - t})
if "xgb" not in args.skip:
    t = time.time(); xg = M.fit_xgb(Xtr_t, ytr, Xva_t, yva)
    record("XGBoost", xg.predict_proba(Xte_t), {"fit_s": time.time() - t, "n_trees": xg.best_iteration})
t = time.time(); lg = M.fit_lgbm(Xtr_t, ytr, Xva_t, yva)
record("LightGBM", lg.predict_proba(Xte_t), {"fit_s": time.time() - t, "n_trees": lg.best_iteration_})
lg.booster_.save_model(f"{args.out}/lightgbm.txt")

pd.DataFrame(rows).to_csv(f"{args.out}/model_comparison.csv", index=False)
np.savez_compressed(f"{args.out}/test_probas.npz", **{k.replace(" ", "_"): v for k, v in probas.items()})
tree.zone.transform(test)[["game_pk", "pitcher", "outcome", "y", "balls", "strikes", "pitch_type", "plate_x",
      "plate_z", "plate_x_batter", "plate_z_norm", "edge_dist", "in_zone", "stand",
      "is_first_pitch", "game_year"]].to_csv(f"{args.out}/test_meta.csv.gz", index=False)

# ---------------- feature-group ablation (LightGBM) -------------------------
abl = []
groups = [("Context (count, game state)", D.CONTEXT),
          ("+ Pitch physics", D.CONTEXT + D.PITCH),
          ("+ Location", D.CONTEXT + D.PITCH + D.LOCATION),
          ("+ Sequence (all)", D.ALL_FEATURES),
          ("Location only", D.LOCATION + ["balls", "strikes"]),
          ]
for name, feats in groups:
    p = D.Preprocessor(features=feats).fit(tr)
    m = M.fit_lgbm(p.transform(tr), ytr, p.transform(va), yva)
    s = summarize(test["y"].values, m.predict_proba(p.transform(test)))
    s.update(hierarchical(test["y"].values, m.predict_proba(p.transform(test))))
    s["features"] = name; abl.append(s); print("ablation", name, round(s["accuracy"], 4), round(s["macro_f1"], 4))

# pitcher identity: one-hot in LR vs native categorical in LightGBM
def with_pitcher(d):
    d = d.copy(); d["pitcher_id"] = d["pitcher"].astype(str); return d
D.CATEGORICAL.append("pitcher_id")
feats = D.ALL_FEATURES + ["pitcher_id"]
p = D.Preprocessor(features=feats).fit(with_pitcher(tr))
m = M.fit_lgbm(p.transform(with_pitcher(tr)), ytr, p.transform(with_pitcher(va)), yva)
s = summarize(test["y"].values, m.predict_proba(p.transform(with_pitcher(test)))); s["features"] = "All + pitcher ID (LightGBM cat.)"; abl.append(s)
pl = D.Preprocessor(features=feats, mode="linear").fit(with_pitcher(tr))
m = M.fit_logreg(pl.transform(with_pitcher(tr)), ytr)
s = summarize(test["y"].values, m.predict_proba(pl.transform(with_pitcher(test)))); s["features"] = "All + pitcher one-hot (LogReg)"; abl.append(s)
D.CATEGORICAL.remove("pitcher_id")
pd.DataFrame(abl).to_csv(f"{args.out}/ablation.csv", index=False)

# ---------------- generalisation: unseen pitchers & future season ----------
gen = []
gkf = GroupKFold(n_splits=5)
for k, (a, b) in enumerate(gkf.split(df, groups=df["pitcher"])):
    dtr, dte = df.iloc[a], df.iloc[b]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=k)
    i, j = next(g2.split(dtr, groups=dtr["game_pk"]))
    p = D.Preprocessor().fit(dtr.iloc[i])
    m = M.fit_lgbm(p.transform(dtr.iloc[i]), dtr["y"].values[i], p.transform(dtr.iloc[j]), dtr["y"].values[j])
    s = summarize(dte["y"].values, m.predict_proba(p.transform(dte))); s.update(split="Unseen pitchers (5-fold)", fold=k); gen.append(s)
dtr, dte = df[df.game_year < 2026], df[df.game_year == 2026]
g2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
i, j = next(g2.split(dtr, groups=dtr["game_pk"]))
p = D.Preprocessor().fit(dtr.iloc[i])
m = M.fit_lgbm(p.transform(dtr.iloc[i]), dtr["y"].values[i], p.transform(dtr.iloc[j]), dtr["y"].values[j])
s = summarize(dte["y"].values, m.predict_proba(p.transform(dte))); s.update(split="Future season (train 24-25, test 26)", fold=0); gen.append(s)
gen_df = pd.DataFrame(gen)
gen_df = pd.concat([pd.DataFrame([{**{k: v for k, v in rows[-1].items() if k in gen_df.columns}, "split": "Random games (main)", "fold": 0}]), gen_df])
gen_df.to_csv(f"{args.out}/generalization.csv", index=False)
print(gen_df.groupby("split")[["accuracy", "macro_f1", "log_loss"]].mean())
