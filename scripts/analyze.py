"""Model analysis + slide-ready figures. Run after run_experiments.py.

usage: python scripts/analyze.py --data data/ml_dataset.csv
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

from src import data as D

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ml_dataset.csv")
ap.add_argument("--res", default="results")
ap.add_argument("--fig", default="figures")
args = ap.parse_args()
os.makedirs(args.fig, exist_ok=True)

# ---- style ------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
CLS_COLOR = dict(zip(D.CLASSES, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seqblue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
def save(fig, name):
    fig.savefig(f"{args.fig}/{name}.png"); plt.close(fig); print("saved", name)

LABEL = {"ball": "Ball", "called_strike": "Called strike", "foul": "Foul",
         "in_play": "In play", "swinging_strike": "Swinging strike"}

# ---- load -------------------------------------------------------------------
cmp_ = pd.read_csv(f"{args.res}/model_comparison.csv")
abl = pd.read_csv(f"{args.res}/ablation.csv")
gen = pd.read_csv(f"{args.res}/generalization.csv")
P = dict(np.load(f"{args.res}/test_probas.npz"))
HAS_FTT = "FT-Transformer" in P
meta = pd.read_csv(f"{args.res}/test_meta.csv.gz")
y = meta["y"].values
best = P["LightGBM"]; pred = best.argmax(1)

# ---- 1. model comparison -------------------------------------------------------
order = ["Majority class", "LogReg (count only)", "Logistic regression", "MLP (256-128)", "FT-Transformer", "XGBoost", "LightGBM"]
c = cmp_.set_index("model").loc[[m for m in order if m in cmp_.model.values]]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for ax, (col, title) in zip(axs, [("accuracy", "Accuracy ↑"), ("macro_f1", "Macro-F1 ↑"), ("log_loss", "Log loss ↓")]):
    vals = c[col].values
    best_i = vals.argmin() if col == "log_loss" else vals.argmax()
    cols = [BLUE if i == best_i else "#9dc8f7" for i in range(len(vals))]
    ax.barh(range(len(vals)), vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=12, color=INK)
    ax.set_title(title); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.22)
axs[0].set_yticks(range(len(c))); axs[0].set_yticklabels(c.index); axs[0].invert_yaxis()
fig.suptitle("Test set = 20% of games never seen in training (42k pitches)",
             x=0.01, ha="left", fontsize=15, color=INK2)
fig.tight_layout(); save(fig, "fig1_model_comparison")

# ---- 2. confusion matrix -----------------------------------------------------
cm = confusion_matrix(y, pred, labels=range(5), normalize="true")
fig, ax = plt.subplots(figsize=(7.6, 6.4))
im = ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > 0.55 else INK)
ticks = [LABEL[k] for k in D.CLASSES]
ax.set_xticks(range(5)); ax.set_xticklabels(ticks, rotation=25, ha="right")
ax.set_yticks(range(5)); ax.set_yticklabels(ticks); ax.grid(False)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("LightGBM confusion matrix (row-normalised = recall)")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); save(fig, "fig2_confusion_matrix")

# ---- 3. hierarchical decomposition: where is the error? -------------------------
def hier(p):
    take = np.isin(y, [0, 1])
    return [((p[:, :2].sum(1) > .5) == take).mean(),
            (p[take, :2].argmax(1) == y[take]).mean(),
            (p[~take, 2:].argmax(1) + 2 == y[~take]).mean()]
labels = ["Swing vs take", "Ball vs called strike\n(given take)", "Foul / in play / whiff\n(given swing)"]
chance = [max(np.isin(y, [0, 1]).mean(), 1 - np.isin(y, [0, 1]).mean()),
          max(np.bincount(y[np.isin(y, [0, 1])]) / np.isin(y, [0, 1]).sum()),
          max(np.bincount(y[~np.isin(y, [0, 1])])[2:] / (~np.isin(y, [0, 1])).sum())]
fig, ax = plt.subplots(figsize=(11, 4.8))
x = np.arange(3); w = 0.26
series = [("Majority within branch", "#c9c9c9"), ("Logistic regression", "#9dc8f7")]
if HAS_FTT: series.append(("FT-Transformer", ORANGE))
series.append(("LightGBM", BLUE))
w = 0.8 / len(series)
for k, (name, col) in enumerate(series):
    vals = chance if k == 0 else hier(P[name.replace(" ", "_")])
    off = (k - (len(series) - 1) / 2) * w
    b = ax.bar(x + off, vals, w * 0.92, color=col, label=name)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + .01, f"{v:.2f}", ha="center", fontsize=11)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy")
ax.legend(loc="upper right", ncol=len(series), bbox_to_anchor=(1, 1.13), fontsize=11)
ax.set_title("Ball vs called strike is nearly solved; what happens after a swing is not", pad=28)
ax.grid(axis="x", visible=False); save(fig, "fig3_error_decomposition")

# ---- 4. feature-group ablation --------------------------------------------------
cum = abl[abl.features.isin(["Context (count, game state)", "+ Pitch physics", "+ Location", "+ Sequence (all)"])]
fig, ax = plt.subplots(figsize=(11, 5.2))
xs = np.arange(len(cum))
for cls in D.CLASSES:
    ax.plot(xs, cum[f"f1_{cls}"], marker="o", lw=2, ms=8, color=CLS_COLOR[cls], label=LABEL[cls])
    ax.text(xs[-1] + .08, cum[f"f1_{cls}"].iloc[-1], LABEL[cls], va="center", fontsize=12)
ax.plot(xs, cum["macro_f1"], marker="s", lw=2.5, ms=8, color=INK, ls="--", label="Macro-F1")
ax.text(xs[-1] + .08, cum["macro_f1"].iloc[-1], "Macro-F1", va="center", fontsize=12, weight="bold")
ax.set_xticks(xs); ax.set_xticklabels(cum.features); ax.set_xlim(-.2, len(cum) - .2)
ax.set_ylabel("Test F1"); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=3, fontsize=11)
ax.set_title("Adding pitch location is the single biggest jump (LightGBM, cumulative feature groups)")
save(fig, "fig4_feature_ablation")

# ---- 5. SHAP (LightGBM native TreeSHAP) -------------------------------------------
df = D.engineer(D.clean(D.load_raw(args.data)))
train, test = D.split_by_game(df)
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=1)
tr_i, _ = next(gss.split(train, groups=train["game_pk"]))
prep = D.Preprocessor().fit(train.iloc[tr_i])
Xte = prep.transform(test)
booster = lgb.Booster(model_file=f"{args.res}/lightgbm.txt")
rng = np.random.default_rng(0); idx = rng.choice(len(Xte), 6000, replace=False)
contrib = booster.predict(Xte.iloc[idx], pred_contrib=True)      # (n, 5*(F+1))
F = Xte.shape[1]; contrib = contrib.reshape(len(idx), 5, F + 1)[:, :, :F]
mean_abs = pd.DataFrame(np.abs(contrib).mean(0).T, index=Xte.columns, columns=D.CLASSES)
mean_abs.to_csv(f"{args.res}/shap_mean_abs.csv")
grp_of = {f: g for g, fs in D.FEATURE_GROUPS.items() for f in fs}
grp_imp = mean_abs.groupby(grp_of).sum(); grp_imp.to_csv(f"{args.res}/shap_by_group.csv")

fig, axs = plt.subplots(1, 5, figsize=(20, 5.6))
for ax, cls in zip(axs, D.CLASSES):
    s = mean_abs[cls].sort_values().tail(8)
    ax.barh(range(len(s)), s.values, color=CLS_COLOR[cls], height=0.65)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=11)
    ax.set_title(LABEL[cls], fontsize=14); ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean |SHAP| (log-odds)", fontsize=11)
fig.suptitle("Top features per class: location dominates, except swinging strike where pitch type leads",
             x=0.01, ha="left", fontsize=16, weight="bold")
fig.tight_layout(); save(fig, "fig5_shap_per_class")

# dependence: edge distance -> called_strike log-odds, colour by strikes
j = list(Xte.columns).index("edge_dist")
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
ed = Xte["edge_dist"].values[idx] * 12
for ax, cls in zip(axs, ["called_strike", "swinging_strike"]):
    k = D.CLASSES.index(cls)
    ax.scatter(ed, contrib[:, k, j], s=6, alpha=.35, color=CLS_COLOR[cls], edgecolors="none")
    ax.axvline(0, color=INK2, lw=1, ls="--"); ax.set_xlim(-10, 20)
    ax.set_xlabel("Distance to strike-zone edge (in)   ← inside | outside →")
    ax.set_ylabel(f"SHAP for {LABEL[cls]}")
    ax.set_title(f"edge_dist → {LABEL[cls]}")
fig.tight_layout(); save(fig, "fig6_shap_edge_dependence")

# ---- 6. zone-edge failure: called strike vs ball ---------------------------------
take = np.isin(y, [0, 1])
bins = np.arange(-8, 10.1, 1.0)
e = meta["edge_dist"].values * 12
b = pd.cut(e, bins)
t = pd.DataFrame({"bin": b, "cs": (y == 1), "err": best[:, :2].argmax(1) != y, "take": take})[take]
g = t.groupby("bin", observed=True).agg(n=("cs", "size"), cs_rate=("cs", "mean"), err=("err", "mean"))
g["bayes"] = np.minimum(g.cs_rate, 1 - g.cs_rate)   # irreducible error if only location is known
mid = [iv.mid for iv in g.index]
fig, ax = plt.subplots(figsize=(11, 5))
ax.axvspan(-2, 2, color="#fdeee6", zorder=0)
ax.plot(mid, g["err"], marker="o", lw=2, ms=8, color=BLUE, label="LightGBM error (ball vs called strike)")
ax.plot(mid, g["bayes"], marker="s", lw=2, ms=7, color=ORANGE, ls="--", label="Location-only floor  min(p, 1−p)")
ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("Distance to rulebook strike-zone edge (inches)   ← inside | outside →")
ax.set_ylabel("Error rate on taken pitches"); ax.set_ylim(0, .55)
ax.text(-1.9, .5, "±2 in band", color=ORANGE, fontsize=12)
ax.legend(loc="upper right")
ax.set_title("Ball vs called-strike errors pile up at the zone edge, where the umpire call itself is ~50/50")
save(fig, "fig7_zone_edge_errors")
g.to_csv(f"{args.res}/zone_edge_errors.csv")

# ---- 7. slices: count ------------------------------------------------------------
meta["correct"] = pred == y
acc_c = meta.pivot_table(index="balls", columns="strikes", values="correct", aggfunc="mean")
n_c = meta.pivot_table(index="balls", columns="strikes", values="correct", aggfunc="size")
f1_c = meta.assign(pred=pred).groupby(["balls", "strikes"]).apply(
    lambda d: f1_score(d.y, d.pred, average="macro", labels=sorted(d.y.unique())), include_groups=False).unstack()
fig, ax = plt.subplots(figsize=(7.5, 6.2))
M = acc_c
im = ax.imshow(M.values, cmap=SEQ, vmin=0.3, vmax=0.9)
for i in range(M.shape[0]):
    for jj in range(M.shape[1]):
        v = M.values[i, jj]
        ax.text(jj, i, f"{v:.2f}\n(n={n_c.values[i, jj]:,})", ha="center", va="center", fontsize=14,
                color="white" if v > 0.7 else INK)
ax.set_xticks(range(3)); ax.set_yticks(range(4)); ax.grid(False)
ax.set_xlabel("Strikes"); ax.set_ylabel("Balls"); ax.set_title("LightGBM accuracy by count")
fig.colorbar(im, ax=ax, fraction=0.04)
f1_c.to_csv(f"{args.res}/macro_f1_by_count.csv")
save(fig, "fig8_count_slices")
(meta.groupby(["balls", "strikes"]).outcome.value_counts(normalize=True).unstack().round(3)
     .to_csv(f"{args.res}/class_mix_by_count.csv"))

# ---- 8. slices: pitch type ----------------------------------------------------------
pt = meta.assign(pred=pred).groupby("pitch_type").apply(lambda d: pd.Series({
    "n": len(d), "accuracy": (d.pred == d.y).mean(),
    "macro_f1": f1_score(d.y, d.pred, average="macro", labels=sorted(d.y.unique()))}), include_groups=False)
pt = pt[pt.n >= 200].sort_values("accuracy")
pt.to_csv(f"{args.res}/pitch_type_slices.csv")
NAMES = {"FF": "4-seam", "SI": "Sinker", "CH": "Changeup", "SL": "Slider", "ST": "Sweeper", "CU": "Curve",
         "FC": "Cutter", "FS": "Splitter", "KC": "Knuckle-curve", "SV": "Slurve", "CS": "Slow curve"}
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.barh(range(len(pt)), pt.accuracy, color=BLUE, height=.62)
for i, (a, n) in enumerate(zip(pt.accuracy, pt.n)):
    ax.text(a, i, f" {a:.2f}  (n={int(n):,})", va="center", fontsize=11)
ax.set_yticks(range(len(pt))); ax.set_yticklabels([f"{NAMES.get(k, k)} ({k})" for k in pt.index])
ax.set_xlim(0, 1); ax.grid(axis="y", visible=False); ax.set_xlabel("Accuracy")
ax.set_title("Accuracy by pitch type (LightGBM)"); save(fig, "fig9_pitch_type_slices")

# ---- 9. location map of accuracy ------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(13, 6.2))
xx, zz = meta.plate_x_batter.values, meta.plate_z_norm.values
for ax, (cmask, title) in zip(axs, [(np.ones_like(y, bool), "All pitches: accuracy"),
                                     (take, "Taken pitches: ball vs CS accuracy")]):
    ok = (pred == y) if title.startswith("All") else (best[:, :2].argmax(1) == y)
    hb = ax.hexbin(xx[cmask], zz[cmask], C=ok[cmask].astype(float), gridsize=28, cmap=SEQ,
                   vmin=0.3, vmax=1, mincnt=25, extent=(-2, 2, -0.8, 1.8), linewidths=0.2)
    zone_w = D.HALF_PLATE_FT
    ax.add_patch(patches.Rectangle((-zone_w, 0), 2 * zone_w, 1, fill=False, ec=INK, lw=2))
    ax.set_xlim(-2, 2); ax.set_ylim(-0.8, 1.8); ax.grid(False)
    ax.set_xlabel("Horizontal (ft, + = away from batter)"); ax.set_ylabel("Height (0 = zone bottom, 1 = top)")
    ax.set_title(title)
fig.colorbar(hb, ax=axs, fraction=0.025, label="accuracy")
save(fig, "fig10_location_accuracy")

# ---- 10. generalisation -------------------------------------------------------------
gm = gen.groupby("split", sort=False)[["accuracy", "macro_f1", "log_loss"]].agg(["mean", "std"])
gm.to_csv(f"{args.res}/generalization_summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
names = list(gm.index)
for ax, col, title in [(axs[0], "macro_f1", "Macro-F1 ↑"), (axs[1], "log_loss", "Log loss ↓")]:
    v, s = gm[(col, "mean")].values, gm[(col, "std")].fillna(0).values
    ax.barh(range(len(v)), v, xerr=s, color=[BLUE, "#84b9f3", "#84b9f3"][:len(v)], height=.6,
            error_kw=dict(ecolor=INK2, lw=1.2, capsize=4))
    for i, x in enumerate(v):
        ax.text(x + s[i], i, f"  {x:.3f}", va="center")
    ax.set_title(title); ax.grid(axis="y", visible=False); ax.set_xlim(0, max(v) * 1.3)
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names); axs[0].invert_yaxis()
fig.suptitle("Generalisation of LightGBM to unseen pitchers and a future season", x=.01, ha="left",
             fontsize=15, weight="bold")
fig.tight_layout(); save(fig, "fig11_generalization")

# ---- 11. FT-Transformer vs LightGBM -------------------------------------------------
if HAS_FTT:
    ft = P["FT-Transformer"]; fpred = ft.argmax(1)
    from sklearn.metrics import f1_score as _f1
    f_l = _f1(y, pred, average=None); f_f = _f1(y, fpred, average=None)
    sl = meta.assign(lg=(pred == y), ft=(fpred == y))
    sl["count"] = sl.balls.astype(str) + "-" + sl.strikes.astype(str)
    sl["edge_bin"] = pd.cut(sl.edge_dist * 12, [-99, -3, -1, 1, 3, 99],
                            labels=["deep in", "inside edge", "edge ±1in", "outside edge", "far out"])
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4, 1]))
    xs = np.arange(5); w = .38
    axs[0].bar(xs - w / 2, f_l, w * .95, color=BLUE, label="LightGBM")
    axs[0].bar(xs + w / 2, f_f, w * .95, color=ORANGE, label="FT-Transformer")
    axs[0].set_xticks(xs); axs[0].set_xticklabels([LABEL[c] for c in D.CLASSES], rotation=25, ha="right")
    axs[0].set_ylabel("F1"); axs[0].set_title("Per-class F1"); axs[0].legend(fontsize=11); axs[0].grid(axis="x", visible=False)
    for ax, col, title in [(axs[1], "count", "Accuracy gap by count"), (axs[2], "edge_bin", "Accuracy gap by zone location")]:
        g2 = sl.groupby(col, observed=True).agg(lg=("lg", "mean"), ft=("ft", "mean"), n=("lg", "size"))
        d = (g2.ft - g2.lg) * 100
        ax.bar(range(len(d)), d, color=[ORANGE if v > 0 else BLUE for v in d], width=.65)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(d.index, rotation=25, ha="right")
        ax.set_ylabel("FT-T minus LightGBM (pp)"); ax.set_title(title); ax.grid(axis="x", visible=False)
        g2.to_csv(f"{args.res}/ftt_vs_lgbm_{col}.csv")
    fig.suptitle("FT-Transformer vs LightGBM: where does the attention model win or lose?", x=.01, ha="left", fontsize=16, weight="bold")
    fig.tight_layout(); save(fig, "fig12_ftt_vs_lgbm")
    agree = (pred == fpred).mean()
    both_wrong = ((pred != y) & (fpred != y)).mean()
    ens = (best + ft) / 2
    from src.metrics import summarize as _sum
    e = _sum(y, ens)
    pd.Series({"agreement": agree, "both_wrong": both_wrong, "ens_acc": e["accuracy"], "ens_macro_f1": e["macro_f1"],
               "ens_log_loss": e["log_loss"]}).to_csv(f"{args.res}/ftt_lgbm_agreement.csv")

# ---- 12. the sz_top / sz_bot leak --------------------------------------------------
dfl = df.copy(); dfl["swing"] = ~dfl.outcome.isin(["ball", "called_strike"])
trl, tel = D.split_by_game(dfl)
zone = D.BatterZone().fit(trl); trz, tez = zone.transform(trl), zone.transform(tel)
rows_l = []
for name, feats in [("Raw sz_top + sz_bot only", ["sz_top", "sz_bot"]),
                    ("Location + count (no sz)", ["plate_x", "plate_z", "balls", "strikes"]),
                    ("Location + count + batter-median zone", ["plate_x", "plate_z", "balls", "strikes", "zone_top", "zone_bot"])]:
    m_ = lgb.LGBMClassifier(n_estimators=300, verbose=-1).fit(trz[feats], trz.swing)
    for yr in [2024, 2025, 2026]:
        t_ = tez[tez.game_year == yr]
        rows_l.append({"features": name, "year": yr, "acc": (m_.predict(t_[feats]) == t_.swing).mean()})
leak = pd.DataFrame(rows_l).pivot(index="features", columns="year", values="acc")
leak.to_csv(f"{args.res}/leak_swing_take.csv")
fig, ax = plt.subplots(figsize=(11, 4.8))
yrs = [2024, 2025, 2026]; w = .26
for k, (name, col) in enumerate(zip(leak.index[[2, 0, 1]] if False else ["Raw sz_top + sz_bot only", "Location + count (no sz)", "Location + count + batter-median zone"],
                                     [MAGENTA, "#9dc8f7", BLUE])):
    v = leak.loc[name, yrs].values
    ax.bar(np.arange(3) + (k - 1) * w, v, w * .92, color=col, label=name)
    for xi, vv in zip(np.arange(3) + (k - 1) * w, v):
        ax.text(xi, vv + .01, f"{vv:.2f}", ha="center", fontsize=11)
ax.axhline(.5, color=INK2, ls="--", lw=1); ax.text(2.45, .51, "chance", color=INK2, fontsize=11)
ax.set_xticks(range(3)); ax.set_xticklabels(["2024 test games", "2025 test games", "2026 test games"])
ax.set_ylim(0, 1.1); ax.set_ylabel("Swing vs take accuracy"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=3, fontsize=10.5, bbox_to_anchor=(1, 1.12))
ax.set_title("Label leak: per-pitch sz_top/sz_bot reveal the swing (until 2026's fixed zone)", pad=26)
save(fig, "fig13_sz_leak")

# ---- text summary -------------------------------------------------------------------
with open(f"{args.res}/summary.md", "w") as fh:
    fh.write("## Model comparison (test)\n\n")
    fh.write(c[["accuracy", "macro_f1", "log_loss"] + [f"f1_{k}" for k in D.CLASSES]].round(4).to_markdown() + "\n\n")
    fh.write("## Error decomposition (accuracy)\n\n")
    fh.write(c[["swing_vs_take_acc", "ball_vs_cs_acc_given_take", "contact_acc_given_swing"]].round(4).to_markdown() + "\n\n")
    fh.write("## Feature-group ablation (LightGBM unless noted)\n\n")
    fh.write(abl.set_index("features")[["accuracy", "macro_f1", "log_loss"]].round(4).to_markdown() + "\n\n")
    fh.write("## SHAP importance by feature group (sum of mean |SHAP|)\n\n" + grp_imp.round(3).to_markdown() + "\n\n")
    fh.write("## Generalisation\n\n" + gm.round(4).to_markdown() + "\n\n")
    fh.write("## Zone-edge errors (taken pitches)\n\n" + g.round(3).to_markdown() + "\n\n")
    fh.write("## Pitch type slices\n\n" + pt.round(3).to_markdown() + "\n\n")
    fh.write("## sz_top/sz_bot leak: swing-vs-take accuracy by test year\n\n" + leak.round(3).to_markdown() + "\n\n")
    if HAS_FTT:
        fh.write("## FT-T vs LightGBM agreement / ensemble\n\n" + pd.read_csv(f"{args.res}/ftt_lgbm_agreement.csv").round(4).to_markdown() + "\n")
print(open(f"{args.res}/summary.md").read())
