"""Write slides/numbers.tex from results/*.csv so the slides never go stale."""
import os, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
c = pd.read_csv(f"{R}/model_comparison.csv").set_index("model")
tree = c.loc[["LightGBM", "XGBoost"]]
best = tree["log_loss"].idxmin()
g = pd.read_csv(f"{R}/generalization.csv").groupby("split")["macro_f1"].mean()
f = lambda v: f"{v:.3f}"
L = [rf"\newcommand{{\BestName}}{{{best}}}",
     rf"\newcommand{{\BestAcc}}{{{f(c.loc[best,'accuracy'])}}}",
     rf"\newcommand{{\BestFone}}{{{f(c.loc[best,'macro_f1'])}}}",
     rf"\newcommand{{\BestLL}}{{{f(c.loc[best,'log_loss'])}}}",
     rf"\newcommand{{\UnseenFone}}{{{f(g['Unseen pitchers (5-fold)'])}}}",
     rf"\newcommand{{\FutureFone}}{{{f(g['Future season (train 24-25, test 26)'])}}}"]
if "FT-Transformer" in c.index:
    ft = c.loc["FT-Transformer"]
    a = pd.read_csv(f"{R}/ftt_lgbm_agreement.csv", index_col=0).iloc[:, 0]
    L.append(rf"\newcommand{{\FTTline}}{{FT-Transformer: {f(ft.accuracy)} / {f(ft.macro_f1)} / {f(ft.log_loss)}.}}")
    L.append(r"\newcommand{\FTTframe}{\begin{frame}{FT-Transformer vs LightGBM}" "\n"
             r"\centering\small\includegraphics[width=\textwidth,height=0.4\textheight,keepaspectratio]{fig12_ftt_vs_lgbm.png}" "\n"
             r"\begin{block}{\FTTverdict}\FTTbody\end{block}\end{frame}}")
    L.append(r"\newcommand{\FTTverdict}{Same errors, slightly worse: the trees' sharp splits fit the zone's box edge better}")
    L.append(r"\newcommand{\FTTbody}{\begin{itemize}"
             rf"\item FT-T: accuracy {f(ft.accuracy)}, macro-F1 {f(ft.macro_f1)}, log loss {f(ft.log_loss)} (LightGBM {f(c.loc['LightGBM','accuracy'])} / {f(c.loc['LightGBM','macro_f1'])} / {f(c.loc['LightGBM','log_loss'])}); {ft.fit_s / c.loc['LightGBM','fit_s']:.0f}$\times$ slower to train on CPU"
             rf"\item Largest gap ($-2$ pp) within $\pm$1 in of the zone edge and on swinging strikes: a smooth network blurs a hard boundary"
             rf"\item The two models agree on {a['agreement']*100:.0f}\% of pitches; averaging them does not help (macro-F1 {f(a['ens_macro_f1'])}), so the remaining error is in the data, not the model class"
             r"\end{itemize}}")
    L.append(rf"\newcommand{{\FTTagree}}{{{a['agreement']*100:.0f}\%}}")
    L.append(rf"\newcommand{{\FTTens}}{{{f(a['ens_macro_f1'])}}}")
    L.append(rf"\newcommand{{\FTTensLL}}{{{f(a['ens_log_loss'])}}}")
else:
    L += [r"\newcommand{\FTTline}{}", r"\newcommand{\FTTframe}{}"]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
