"""Aggregate result JSONs into LaTeX tables, macros and figures for the manuscript.

usage: python make_report.py --results results --figdir paper/figures --out paper/generated
Writes one .tex snippet per table into --out and PNG figures into --figdir.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

DS_NAME = {"creditcard": "Credit Card (ULB)", "paysim": "PaySim", "synthetic": "Synthetic non-IID", "ieee": "IEEE-CIS"}
DS_ORDER = ["creditcard", "paysim", "synthetic", "ieee"]
M_NAME = {"central": "Centralised CNN-LSTM$^\\dagger$", "fedavg": "FedAvg", "fedprox": "FedProx", "fedadam": "FedAdam (FedOpt)",
          "scaffold": "SCAFFOLD", "proposed": "Proposed"}
M_ORDER = ["central", "fedavg", "fedprox", "fedadam", "scaffold", "proposed"]
# validated categorical slots (dataviz reference palette, light mode), fixed order; proposed = slot 1
COL = {"proposed": "#257de0", "fedavg": "#f47230", "fedprox": "#00b894", "fedadam": "#f2a600", "scaffold": "#ee7fac", "central": "#8a8a8a"}
POS, NEG = "#f47230", "#257de0"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
                     "axes.edgecolor": "#c2c2c2", "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "axes.axisbelow": True})
from cycler import cycler
plt.rcParams["axes.prop_cycle"] = cycler(color=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"])


def load(results):
    R = defaultdict(lambda: defaultdict(dict))  # R[group][(dataset, tag)][seed] = json
    for p in glob.glob(os.path.join(results, "*", "*.json")):
        g = os.path.basename(os.path.dirname(p))
        if g == "shap":
            continue
        ds, tag, s = os.path.basename(p)[:-5].split("__")
        R[g][(ds, tag)][int(s[1:])] = json.load(open(p))
    return R


def ms(vals, pct=True, nd=1):
    v = np.array(vals, float) * (100 if pct else 1)
    if len(v) == 0:
        return "--"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{v.mean():.{nd}f}$\\pm${v.std(ddof=1):.{nd}f}"


def get(R, g, ds, tag, key):
    return [r["metrics"][key] for s, r in sorted(R[g].get((ds, tag), {}).items())]


def table_main(R, dsets):
    keys = [("acc", True, 2), ("prec", True, 1), ("rec", True, 1), ("f1", True, 1), ("auc", False, 3), ("prauc", False, 3), ("mse", False, 4)]
    L = ["\\begin{table*}[!ht]", "\\centering",
         "\\caption{Test-set performance of all methods (mean $\\pm$ standard deviation over five seeds; each seed re-draws the train/validation/test split, the Dirichlet client partition and the model initialisation). Test sets keep the natural fraud prevalence and were never resampled. The decision threshold of every model is chosen on validation data only. MSE is the Brier score of the predicted fraud probability. $^\\dagger$Centralised training pools all raw data and is shown only as a non-private reference.}",
         "\\label{tab:main_results}", "\\begin{tabular}{llccccccc}", "\\toprule",
         "Dataset & Method & Acc (\\%) & Prec (\\%) & Rec (\\%) & F1 (\\%) & ROC-AUC & PR-AUC & MSE \\\\", "\\midrule"]
    for ds in dsets:
        fed = [m for m in M_ORDER if m != "central" and get(R, "main", ds, m, "f1")]
        best = {k: max(fed, key=lambda m: np.mean(get(R, "main", ds, m, k)) * (-1 if k == "mse" else 1)) for k, _, _ in keys}
        first = True
        for m in M_ORDER:
            if not get(R, "main", ds, m, "f1"):
                continue
            row = [DS_NAME[ds] if first else "", M_NAME[m]]
            first = False
            for k, pct, nd in keys:
                cell = ms(get(R, "main", ds, m, k), pct, nd)
                if m == best[k]:
                    cell = "\\textbf{" + cell + "}"
                row.append(cell)
            L.append(" & ".join(row) + " \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def table_stats(R, dsets):
    L = ["\\begin{table}[!ht]", "\\centering",
         "\\caption{Paired comparison of the proposed method against each federated baseline over the five seeds (paired $t$-test on PR-AUC and F1; $p$-values Holm-corrected within each dataset). $\\Delta$ = mean(proposed) $-$ mean(baseline). With five seeds the test has low power, so non-significant differences should be read as ``no evidence of a difference''.}",
         "\\label{tab:ttest_results}", "\\begin{tabular}{llcccc}", "\\toprule",
         "Dataset & Baseline & $\\Delta$PR-AUC & $p$ & $\\Delta$F1 (pp) & $p$ \\\\", "\\midrule"]
    out = {}
    for ds in dsets:
        rows, ps = [], []
        for b in ["fedavg", "fedprox", "fedadam", "scaffold"]:
            r = []
            for k in ["prauc", "f1"]:
                a = np.array(get(R, "main", ds, "proposed", k)); c = np.array(get(R, "main", ds, b, k))
                n = min(len(a), len(c))
                if n < 2:
                    r += [np.nan, np.nan]; continue
                t, p = stats.ttest_rel(a[:n], c[:n])
                r += [a[:n].mean() - c[:n].mean(), p]
            rows.append([b] + r)
            ps += [r[1], r[3]]
        # Holm correction
        ps = np.array(ps); order = np.argsort(ps); adj = np.empty_like(ps); m = len(ps); run = 0
        for i, j in enumerate(order):
            run = max(run, min(1, (m - i) * ps[j])); adj[j] = run
        for i, row in enumerate(rows):
            pa, pf = adj[2 * i], adj[2 * i + 1]
            fmt = lambda p: ("$<$0.001" if p < 0.001 else f"{p:.3f}") if np.isfinite(p) else "--"
            L.append(f"{DS_NAME[ds] if i == 0 else ''} & {M_NAME[row[0]]} & {row[1]:+.3f} & {fmt(pa)} & {100*row[3]:+.1f} & {fmt(pf)} \\\\")
            out[(ds, row[0])] = dict(dprauc=row[1], p_prauc=pa, df1=row[3], p_f1=pf)
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}", "\\end{table}"]
    return "\n".join(L), out


def table_ablation(R, dsets):
    cfgs = [("Base FL (FedAvg weights $n_k/N$)", "main", "fedavg"),
            ("+ weights from self-reported $\\Delta_k^t$", "ablation", "adaptive_self"),
            ("+ weights from self-reported $\\Delta_k^t$ + ledger$^\\ast$", "ablation", "adaptive_ledger"),
            ("+ weights from peer-validated $\\Delta_k^t$ + ledger", "ablation", "adaptive_peer"),
            ("Screening + trust only (FedAvg weights)", "ablation", "screen_only"),
            ("Full proposed (peer $\\Delta$ + ledger + screening + trust)", "main", "proposed"),
            ("Full + client learning-rate adaptation", "ablation", "full_lr_adapt")]
    L = ["\\begin{table*}[!ht]", "\\centering",
         "\\caption{Ablation study (mean $\\pm$ s.d. over three seeds, seeds 0--2, benign clients). Adding SHAP is not listed as a separate row because it is computed post hoc on the trained model: predictions before and after SHAP computation were verified to be bit-identical (Section~\\ref{sec:shap_results}). $^\\ast$Run for seed 0 only; on every dataset it produced exactly the same model and metrics as the configuration without the ledger on seed 0.}",
         "\\label{tab:ablation_results}", "\\begin{tabular}{llccc}", "\\toprule",
         "Dataset & Configuration & F1 (\\%) & ROC-AUC & PR-AUC \\\\", "\\midrule"]
    for ds in dsets:
        for i, (name, g, tag) in enumerate(cfgs):
            d = R[g].get((ds, tag), {})
            d = {s: v for s, v in d.items() if s in (0, 1, 2)}
            if not d:
                continue
            f = lambda k: [v["metrics"][k] for v in d.values()]
            L.append(f"{DS_NAME[ds] if i == 0 else ''} & {name} & {ms(f('f1'))} & {ms(f('auc'), False, 3)} & {ms(f('prauc'), False, 3)} \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def table_attack(R, ds="creditcard"):
    L = ["\\begin{table*}[!ht]", "\\centering",
         "\\caption{Robustness to two correctly signed malicious clients (clients 1 and 3, i.e.\\ 40\\% of institutions) on the Credit Card data; three seeds. As evaluators, the attackers rate each other's updates with $r=+1$ and honest updates with $r=-1$; under self-reporting they claim $\\Delta_k^t=1$. ``Mal.\\ aggr.'' = share of the malicious clients' rounds in which their update entered the aggregate (after rejection by validators or exclusion by low trust); ``Hon.\\ rej.'' = share of honest submissions rejected.}",
         "\\label{tab:attack}", "\\begin{tabular}{llcccc}", "\\toprule",
         "Attack & Aggregation & F1 (\\%) & PR-AUC & Mal. aggr. & Hon. rej. \\\\", "\\midrule"]
    names = {"fedavg": "FedAvg", "adaptive_noscreen": "Self-reported $\\Delta$, signatures only", "proposed": "Proposed (peer $\\Delta$ + screening)"}
    out = {}
    for atk, an in [("labelflip", "Label flipping"), ("signflip", "Scaled sign flipping")]:
        for i, tag in enumerate(["fedavg", "adaptive_noscreen", "proposed"]):
            d = R["attack"].get((ds, f"{atk}_{tag}"), {})
            if not d:
                continue
            mal, hon = [], []
            for v in d.values():
                rej = v.get("rejected", []); W = v.get("weights", [])
                T = len(W)
                acc_m = sum(1 for w in W for k in w if int(k) in (1, 3))
                acc_h = sum(1 for w in W for k in w if int(k) not in (1, 3))
                rej_h = sum(1 for r_ in rej for k in r_ if k not in (1, 3))
                mal.append(acc_m / max(2 * T, 1)); hon.append(rej_h / max(acc_h + rej_h, 1))
            f1 = [v["metrics"]["f1"] for v in d.values()]; pr = [v["metrics"]["prauc"] for v in d.values()]
            out[(atk, tag)] = dict(f1=np.mean(f1), prauc=np.mean(pr), mal=np.mean(mal), hon=np.mean(hon))
            L.append(f"{an if i == 0 else ''} & {names[tag]} & {ms(f1)} & {ms(pr, False, 3)} & {100*np.mean(mal):.0f}\\% & {100*np.mean(hon):.0f}\\% \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}", "\\end{table*}"]
    return "\n".join(L), out


def table_dropout(R, ds="creditcard"):
    L = ["\\begin{table}[!ht]", "\\centering",
         "\\caption{Effect of random client unavailability per round on the Credit Card data (three seeds; 0\\% from the main experiment, seeds 0--2).}",
         "\\label{tab:dropout_impact}", "\\begin{tabular}{ccccc}", "\\toprule",
         "Dropout & FedAvg F1 (\\%) & Proposed F1 (\\%) & FedAvg PR-AUC & Proposed PR-AUC \\\\", "\\midrule"]
    out = {}
    for dr in [0, 10, 20, 30, 40]:
        cells = []
        vals = {}
        for tag in ["fedavg", "proposed"]:
            if dr == 0:
                d = {s: v for s, v in R["main"].get((ds, tag), {}).items() if s < 3}
            else:
                d = R["dropout"].get((ds, f"{tag}_d{dr}"), {})
            vals[tag] = d
        if not all(vals.values()):
            continue
        f = lambda tag, k: [v["metrics"][k] for v in vals[tag].values()]
        out[dr] = {t: (np.mean(f(t, "f1")), np.mean(f(t, "prauc"))) for t in vals}
        L.append(f"{dr}\\% & {ms(f('fedavg','f1'))} & {ms(f('proposed','f1'))} & {ms(f('fedavg','prauc'),False,3)} & {ms(f('proposed','prauc'),False,3)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L), out


def table_ledger(R, dsets, shapj):
    L = ["\\begin{table*}[!ht]", "\\centering",
         "\\caption{Measured cost of the PoA audit layer per communication round (five clients, three validators, Ed25519 signatures, SHA-256 hashing; mean over five seeds of the proposed method). ``Ledger'' is the time spent hashing, signing, verifying and sealing (cryptography and bookkeeping); ``Peer val.'' is the time for the peer evaluations of Eq.~\\ref{eq:rjk} and screening. Both are given as a share of the simulated round time (client training in parallel plus server-side work). Network propagation delay is not modelled.}",
         "\\label{tab:blockchain_metrics}", "\\begin{tabular}{lcccccc}", "\\toprule",
         "Dataset & Hash+sign (ms) & Validate (ms) & Seal (ms) & Ledger (\\% of round) & Peer val.\\ (\\% of round) & Bytes/block \\\\", "\\midrule"]
    out = {}
    for ds in dsets:
        d = R["main"].get((ds, "proposed"), {})
        if not d:
            continue
        hs, va, bl, ov, pv, by = [], [], [], [], [], []
        for v in d.values():
            T = v["metrics"]["rounds_run"]; t = v["ledger"]["timing"]
            hs.append(1000 * (t["hash"] + t["sign"]) / T); va.append(1000 * t["verify"] / T); bl.append(1000 * t["block"] / T)
            crypto = (t["hash"] + t["sign"] + t["verify"] + t["block"]) / T
            rt = v["metrics"]["mean_train_s"] + v["metrics"]["mean_ledger_s"]
            ov.append(100 * crypto / rt); pv.append(100 * (v["metrics"]["mean_ledger_s"] - crypto) / rt)
            by.append(v["ledger"]["size_bytes"] / v["ledger"]["blocks"])
        out[ds] = dict(hs=np.mean(hs), va=np.mean(va), bl=np.mean(bl), ov=np.mean(ov), pv=np.mean(pv), by=np.mean(by),
                       valid=all(v["ledger"]["chain_valid"] for v in d.values()))
        L.append(f"{DS_NAME[ds]} & {np.mean(hs):.2f} & {np.mean(va):.2f} & {np.mean(bl):.2f} & {np.mean(ov):.2f} & {np.mean(pv):.1f} & {np.mean(by):.0f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L), out


def table_ledger_tests(shapj):
    t = None
    for s in shapj.values():
        if "ledger_tests" in s:
            t = s["ledger_tests"]
    if t is None:
        return ""
    names = [("valid_accepted", "Authentic, fresh update", "accepted"),
             ("tampered_rejected", "Payload altered after signing", "rejected"),
             ("replay_rejected", "Round-$t$ update replayed in round $t{+}1$", "rejected"),
             ("forged_rejected", "Signed with an unregistered key", "rejected"),
             ("signed_but_screened_rejected", "Correctly signed, fails screening", "rejected"),
             ("chain_valid", "Audit of the untouched chain", "valid"),
             ("retro_tamper_detected", "Stored record edited afterwards", "detected")]
    L = ["\\begin{table}[!ht]", "\\centering", "\\caption{Functional tests of the audit ledger (all executed by \\texttt{run\\_shap\\_security.py}).}",
         "\\label{tab:ledger_tests}", "\\begin{tabular}{lcc}", "\\toprule", "Scenario & Expected & Observed \\\\", "\\midrule"]
    for k, n, e in names:
        L.append(f"{n} & {e} & {'pass' if t[k] else 'FAIL'} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def table_shap(shapj, dsets, topn=6):
    L = ["\\begin{table*}[!ht]", "\\centering",
         "\\caption{Top-" + str(topn) + " features by federated SHAP importance $\\bar I_i$ (Eq.~\\ref{eq15}), computed separately for each dataset in its own feature space. Values are normalised mean $|\\phi_i|$ shares (they sum to one over all features of the dataset). $\\bar\\kappa$ is the mean pairwise Kendall rank correlation of the clients' local importance vectors. Credit Card features V1--V28 are anonymised PCA components and carry no semantic label.}",
         "\\label{tab:shap_features}", "\\begin{tabular}{" + "l" * 0 + "c" + "lc" * len(dsets) + "}", "\\toprule",
         "Rank & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DS_NAME[d]}}}" for d in dsets) + " \\\\", "\\midrule"]
    for r in range(topn):
        row = [str(r + 1)]
        for d in dsets:
            s = shapj[d]; g = np.array(s["global_importance"]); o = np.argsort(-g)
            row += [s["features"][o[r]].replace("_", "\\_"), f"{g[o[r]]:.3f}"]
        L.append(" & ".join(row) + " \\\\")
    L.append("\\midrule")
    L.append("$\\bar\\kappa$ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{shapj[d]['kendall_tau_mean']:.2f}}}" for d in dsets) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


def table_case(shapj, ds):
    s = shapj[ds]; sv = np.array(s["case"]["shap"]); o = np.argsort(-np.abs(sv))[:6]
    L = ["\\begin{table}[!ht]", "\\centering",
         f"\\caption{{SHAP explanation of the highest-scoring true fraud in the {DS_NAME[ds]} test set (predicted fraud probability {s['case']['score']:.3f}). Values are contributions to the predicted probability relative to the background expectation.}}",
         "\\label{tab:case_interpretation}", "\\begin{tabular}{lcc}", "\\toprule",
         "Feature & SHAP value & Direction \\\\", "\\midrule"]
    for i in o:
        L.append(f"{s['features'][i].replace('_', chr(92)+'_')} & {sv[i]:+.3f} & {'raises' if sv[i] > 0 else 'lowers'} fraud score \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def table_confusion(R, dsets):
    L = ["\\begin{table}[!ht]", "\\centering",
         "\\caption{Confusion counts of the proposed model on the test sets (mean over five seeds, rounded) and the corresponding row-normalised rates. Rows sum to the number of legitimate and fraudulent test transactions, respectively.}",
         "\\label{tab:error_metrics}", "\\begin{tabular}{lcccccc}", "\\toprule",
         "Dataset & TN & FP & FN & TP & FPR (\\%) & TPR (\\%) \\\\", "\\midrule"]
    for ds in dsets:
        d = R["main"].get((ds, "proposed"), {})
        if not d:
            continue
        g = lambda k: np.mean([v["metrics"][k] for v in d.values()])
        L.append(f"{DS_NAME[ds]} & {g('tn'):.0f} & {g('fp'):.0f} & {g('fn'):.0f} & {g('tp'):.0f} & {100*g('fpr'):.3f} & {100*g('tpr'):.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def table_data(R, dsets):
    L = ["\\begin{table*}[!ht]", "\\centering",
         "\\caption{Datasets as used in the experiments (seed 0 partition shown). The test split keeps the natural class ratio.}",
         "\\label{tab:dataset_split}", "\\begin{tabular}{lcccccl}", "\\toprule",
         "Dataset & Rows used & Frauds & Fraud rate & Features & Train/Val/Test & Client training sizes (before SMOTE) \\\\", "\\midrule"]
    for ds in dsets:
        d = R["main"].get((ds, "proposed"), {}).get(0)
        if not d:
            continue
        i = d["dataset_info"]
        L.append(f"{DS_NAME[ds]} & {i['n_total']:,} & {i['n_fraud']:,} & {100*i['n_fraud']/i['n_total']:.2f}\\% & {i['n_features']} & 70/10/20 & {', '.join(f'{c:,}' for c in i['client_sizes'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)


# ---------------------------------------------------------------- figures
def fig_convergence(R, dsets, path):
    fig, axs = plt.subplots(1, len(dsets), figsize=(3.3 * len(dsets), 2.6))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dsets):
        for m in M_ORDER[1:]:
            d = R["main"].get((ds, m), {})
            if not d:
                continue
            rounds = [c["round"] for c in list(d.values())[0]["curve"]]
            Y = np.array([[c["test_auc"] for c in v["curve"]] for v in d.values() if len(v["curve"]) == len(rounds)])
            ax.plot(rounds, Y.mean(0), "-o", ms=4, color=COL[m], label=M_NAME[m].replace("$^\\dagger$", ""))
            ax.fill_between(rounds, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), color=COL[m], alpha=0.12)
        ax.set_title(DS_NAME[ds]); ax.set_xlabel("Communication round"); ax.set_xticks([1, 5, 10, 15, 20])
    axs[0].set_ylabel("Test ROC-AUC"); axs[-1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_box(R, dsets, path):
    fig, axs = plt.subplots(1, len(dsets), figsize=(3.3 * len(dsets), 2.6))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dsets):
        ms_ = [m for m in M_ORDER[1:] if get(R, "main", ds, m, "prauc")]
        data = [get(R, "main", ds, m, "prauc") for m in ms_]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        for b, m in zip(bp["boxes"], ms_):
            b.set_facecolor(COL[m]); b.set_alpha(0.5)
        ax.set_xticks(range(1, len(ms_) + 1)); ax.set_xticklabels([M_NAME[m].split(" ")[0] for m in ms_], rotation=30, fontsize=7)
        ax.set_title(DS_NAME[ds])
    axs[0].set_ylabel("Test PR-AUC (5 seeds)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_confusion(R, dsets, path):
    fig, axs = plt.subplots(1, len(dsets), figsize=(2.8 * len(dsets), 2.6))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dsets):
        v = R["main"][(ds, "proposed")][0]["metrics"]
        C = np.array([[v["tn"], v["fp"]], [v["fn"], v["tp"]]], float)
        Rn = C / C.sum(1, keepdims=True)
        ax.imshow(Rn, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(C[i,j]):,}\n({100*Rn[i,j]:.2f}%)", ha="center", va="center",
                        color="white" if Rn[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Fraud"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_title(DS_NAME[ds])
    axs[0].set_ylabel("True")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_shap(shapj, dsets, path, topn=10):
    fig, axs = plt.subplots(1, len(dsets), figsize=(3.4 * len(dsets), 3.0))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dsets):
        s = shapj[ds]; I = np.array(s["local_importance"]); g = np.array(s["global_importance"]); o = np.argsort(-g)[:topn][::-1]
        ax.barh(range(len(o)), g[o], color=COL["proposed"], alpha=0.85, label="Federated $\\bar I_i$")
        for k in range(len(I)):
            ax.scatter(I[k, o], range(len(o)), s=8, color="k", alpha=0.5, label="Client $I_i^{(k)}$" if k == 0 else None)
        ax.set_yticks(range(len(o))); ax.set_yticklabels([s["features"][i] for i in o], fontsize=7)
        ax.set_title(DS_NAME[ds]); ax.set_xlabel("Normalised mean |SHAP|")
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_case(shapj, ds, path):
    s = shapj[ds]; sv = np.array(s["case"]["shap"]); o = np.argsort(np.abs(sv))[-10:]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.barh(range(len(o)), sv[o], color=[POS if x > 0 else NEG for x in sv[o]])
    ax.set_yticks(range(len(o))); ax.set_yticklabels([s["features"][i] for i in o], fontsize=7)
    ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("SHAP contribution to fraud probability")
    ax.set_title(f"{DS_NAME[ds]}: case with score {s['case']['score']:.3f}")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_attack(att, path):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    tags = ["fedavg", "adaptive_noscreen", "proposed"]; lab = ["FedAvg", "Self-reported\n(signatures only)", "Proposed"]
    for ax, atk, t in zip(axs, ["labelflip", "signflip"], ["Label flipping", "Scaled sign flipping"]):
        vals = [att.get((atk, g), {}).get("prauc", np.nan) for g in tags]
        ax.bar(lab, vals, color=[COL["fedavg"], COL["fedprox"], COL["proposed"]])
        ax.set_title(t); ax.set_ylim(0, 1); ax.tick_params(axis="x", labelsize=7)
    axs[0].set_ylabel("Test PR-AUC")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_dropout(dro, path):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x = sorted(dro)
    ax.plot(x, [dro[d]["fedavg"][1] for d in x], "-o", color=COL["fedavg"], label="FedAvg")
    ax.plot(x, [dro[d]["proposed"][1] for d in x], "-o", color=COL["proposed"], label="Proposed")
    ax.set_xlabel("Clients unavailable per round (%)"); ax.set_ylabel("Test PR-AUC"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_weights(R, ds, path):
    v = R["main"][(ds, "proposed")][0]; W = v["weights"]; K = 5
    M = np.array([[w.get(str(k), w.get(k, 0.0)) for k in range(K)] for w in W])
    fa = np.array(v["dataset_info"]["client_sizes"], float); fa = fa / fa.sum()
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for k in range(K):
        l, = ax.plot(range(1, len(M) + 1), M[:, k], "-", label=f"client {k}")
        ax.axhline(fa[k], color=l.get_color(), ls=":", lw=0.8)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("Round"); ax.set_ylabel("Aggregation weight $\\lambda_k^t$"); ax.legend(fontsize=6, frameon=False, ncol=2)
    ax.set_title(f"{DS_NAME[ds]} (dotted: FedAvg $n_k/N$)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figdir", default="paper/figures")
    ap.add_argument("--out", default="paper/generated")
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    R = load(a.results)
    dsets = [d for d in DS_ORDER if R["main"].get((d, "proposed"))]
    shapj = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(a.results, "shap", "*.json"))}
    sd = [d for d in dsets if d in shapj]
    T = {}
    T["tab_main"] = table_main(R, dsets)
    T["tab_stats"], st = table_stats(R, dsets)
    T["tab_ablation"] = table_ablation(R, dsets)
    T["tab_data"] = table_data(R, dsets)
    T["tab_confusion"] = table_confusion(R, dsets)
    T["tab_attack"], att = table_attack(R)
    T["tab_dropout"], dro = table_dropout(R)
    T["tab_ledger"], led = table_ledger(R, dsets, shapj)
    T["tab_ledger_tests"] = table_ledger_tests(shapj)
    if sd:
        T["tab_shap"] = table_shap(shapj, sd)
        case_ds = "paysim" if "paysim" in sd else sd[0]
        T["tab_case"] = table_case(shapj, case_ds)
        fig_shap(shapj, sd, os.path.join(a.figdir, "shap_federated.png"))
        fig_case(shapj, case_ds, os.path.join(a.figdir, "shap_case.png"))
    for k, v in T.items():
        open(os.path.join(a.out, k + ".tex"), "w").write(v + "\n")
    fig_convergence(R, dsets, os.path.join(a.figdir, "convergence.png"))
    fig_box(R, dsets, os.path.join(a.figdir, "seed_boxplot.png"))
    fig_confusion(R, dsets, os.path.join(a.figdir, "confusion.png"))
    if att:
        fig_attack(att, os.path.join(a.figdir, "attack.png"))
    if dro:
        fig_dropout(dro, os.path.join(a.figdir, "dropout.png"))
    fig_weights(R, dsets[0], os.path.join(a.figdir, "weights.png"))
    # machine-readable summary for the text
    summ = dict(main={f"{d}|{m}": {k: float(np.mean(get(R, "main", d, m, k))) for k in ["acc", "prec", "rec", "f1", "auc", "prauc", "mse", "fpr", "tpr"]}
                      for d in dsets for m in M_ORDER if get(R, "main", d, m, "f1")},
                std={f"{d}|{m}": {k: float(np.std(get(R, "main", d, m, k), ddof=1)) for k in ["f1", "auc", "prauc", "acc"]}
                     for d in dsets for m in M_ORDER if len(get(R, "main", d, m, "f1")) > 1},
                stats={f"{k[0]}|{k[1]}": v for k, v in st.items()}, attack={f"{k[0]}|{k[1]}": v for k, v in att.items()},
                abl={f"{d}|{t}": {k: float(np.mean([v["metrics"][k] for s_, v in R["ablation"][(d, t)].items() if s_ < 3])) for k in ["f1", "prauc", "auc"]}
                     for (d, t) in R["ablation"]},
                dropout=dro, ledger=led,
                shap={d: dict(rank=shapj[d]["ranking"][:6], tau=shapj[d]["kendall_tau_mean"], tau_min=shapj[d]["kendall_tau_min"],
                              mia=shapj[d]["mia_auc"], mia_fraud=shapj[d]["mia_auc_fraud"], posthoc=shapj[d]["posthoc_identical"],
                              shap_s=shapj[d]["shap_seconds_per_client"]) for d in sd},
                n_runs={g: sum(len(v) for v in R[g].values()) for g in R})
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
