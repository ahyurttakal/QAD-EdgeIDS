#!/usr/bin/env python3
"""Reproduce the tables, figures and quoted numbers of the manuscript
"Active QoS Probes Help Edge Intrusion Detectors Recognize Network Faults:
A Labeled Fault-Attack Corpus and Held-Out-Run Evaluation" from the
supplementary files.

Usage (from the package root):
    python code/reproduce.py            # writes everything to ./output
    python code/reproduce.py --out DIR

Requires Python >= 3.9 with numpy, pandas, pyarrow, scipy and matplotlib.
Run time is about a minute on a laptop. Nothing is downloaded and no model is
retrained: every number is computed from the stored out-of-fold predictions,
the flow-window records and the stored measurement tables.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

CLASSES = ["Normal", "NetworkFault", "CyberAttack"]
N, F, A = 0, 1, 2
NAME = {
    "CATBOOST": "CatBoost", "QAD_EDGEIDS": "QAD-EdgeIDS", "LIGHTGBM": "LightGBM",
    "RANDOM_FOREST": "Random forest", "SOFT_VOTING_TREE": "Soft vote", "XGBOOST": "XGBoost",
    "LOGISTIC_REGRESSION": "Logistic regression", "FT_TRANSFORMER": "FT-Transformer", "TABM": "TabM",
}
QADC, CBC = "#D55E00", "#0072B2"
SCEN = {
    "NORMAL_IDLE": "Idle", "NORMAL_WEB_TRAFFIC": "Web traffic", "NORMAL_FILE_TRANSFER": "File transfer",
    "FAULT_LATENCY_DEGRADATION": "Latency degradation", "FAULT_PACKET_LOSS": "Packet loss",
    "FAULT_CONNECTION_DROP": "Connection drop",
    "ATTACK_BRUTE_FORCE": "Brute force", "ATTACK_DENIAL_OF_SERVICE": "Denial of service",
    "ATTACK_MALWARE_LIKE": "Malware-like", "ATTACK_RECONNAISSANCE": "Reconnaissance",
    "ATTACK_SPOOFING": "Spoofing",
}
FAULTS = ["FAULT_LATENCY_DEGRADATION", "FAULT_PACKET_LOSS", "FAULT_CONNECTION_DROP"]


# ----------------------------------------------------------------- metrics
def fold_metrics(df, y="y_pred"):
    """Per-fold run-balanced macro-F1 (Eq. 4) and record-count rates (Eq. 5)."""
    rows = []
    for k, g in df.groupby("fold_id"):
        w = 1.0 / g["ExperimentRunId"].map(g["ExperimentRunId"].value_counts())
        B = np.array([[w[(g.MainLabel == u) & (g[y] == v)].sum() for v in CLASSES] for u in CLASSES])
        C = np.array([[((g.MainLabel == u) & (g[y] == v)).sum() for v in CLASSES] for u in CLASSES])
        f1 = np.mean([2 * B[i, i] / (B[i].sum() + B[:, i].sum()) for i in range(3)])
        rows.append(dict(fold=k, F1=f1, NR=C[N, N] / C[N].sum(), FR=C[F, F] / C[F].sum(),
                         AR=C[A, A] / C[A].sum(), FTAR=C[F, A] / C[F].sum(), N2A=C[N, A] / C[N].sum(),
                         F2N=C[F, N] / C[F].sum(), N2F=C[N, F] / C[N].sum()))
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)


def run_table(df, y="y_pred"):
    """Per-run true-class recall and share of records labelled attack."""
    g = df.assign(ok=df.MainLabel == df[y], att=df[y] == "CyberAttack")
    return g.groupby("ExperimentRunId").agg(lab=("MainLabel", "first"), sc=("ScenarioCode", "first"),
                                            n=("ok", "size"), rec=("ok", "mean"), att=("att", "mean"))


def wtest(d):
    """Two-sided Wilcoxon signed-rank test on nonzero differences: exact up to 20 pairs."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0, 1.0
    method = "exact" if len(d) <= 20 else "approx"
    return len(d), float(wilcoxon(d, method=method, correction=False).pvalue)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def r1(x):
    return round(float(x), 1)


# ----------------------------------------------------------------- figures
def style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = args.root
    out = args.out or os.path.join(root, "output")
    for sub in ("tables", "figures"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    P = lambda *p: os.path.join(root, *p)

    rec = pd.read_parquet(P("data", "flow_window_records.parquet"))
    manifest = pd.read_csv(P("data", "run_manifest.csv"))
    folds = pd.read_csv(P("data", "fold_assignment.csv"))
    r2 = pd.read_parquet(P("predictions", "oof_nine_models_full_schema.parquet"))
    qarms = pd.read_parquet(P("predictions", "oof_qad_feature_sets.parquet"))
    cbarms = pd.read_parquet(P("predictions", "oof_catboost_feature_sets.parquet"))
    gate = pd.read_parquet(P("predictions", "qad_adaptive_path_variants.parquet"))
    edge = pd.read_csv(P("results", "edge_inference_measurements.csv"))
    stored_friedman = pd.read_csv(P("results", "friedman.csv"))
    cleaning = json.load(open(P("results", "feature_cleaning_single_split.json")))
    miss = pd.read_csv(P("results", "missingness_before_after.csv"))

    X = {}  # numbers quoted in the text

    # ---- corpus
    X["records"] = int(len(rec)); X["runs"] = int(rec.ExperimentRunId.nunique())
    X["records_by_class"] = rec.MainLabel.value_counts().to_dict()
    X["records_by_window_s"] = {int(k): int(v) for k, v in rec.WindowSeconds.value_counts().sort_index().items()}
    dates = rec.WindowStartUtc.astype(str).str[:10]
    X["collection_dates"] = dict(n=int(dates.nunique()), first=dates.min(), last=dates.max())

    # ---- Table II: nine models, Full schema
    pred = {m: g for m, g in r2.groupby("model_id")}
    FD = {m: fold_metrics(g) for m, g in pred.items()}
    summ = pd.DataFrame({m: dict(F1=o.F1.mean(), SD=o.F1.std(ddof=1), NR=100 * o.NR.mean(), FR=100 * o.FR.mean(),
                                 AR=100 * o.AR.mean(), FTAR=100 * o.FTAR.mean(), N2A=100 * o.N2A.mean(),
                                 F2N=100 * o.F2N.mean(), N2F=100 * o.N2F.mean()) for m, o in FD.items()}).T
    summ = summ.sort_values("F1", ascending=False)
    best = dict(F1=summ.F1.round(3).max(), NR=summ.NR.round(1).max(), FR=summ.FR.round(1).max(),
                AR=summ.AR.round(1).max(), FTAR=summ.FTAR.round(1).min(), N2A=summ.N2A.round(1).min())

    def cell(col, v, nd):
        s = f"{v:.{nd}f}"
        return f"\\textbf{{{s}}}" if col in best and round(v, nd) == best[col] else s

    lines = []
    for m, r in summ.iterrows():
        lines.append(" & ".join([NAME[m], cell("F1", r.F1, 3), f"{r.SD:.3f}", cell("NR", r.NR, 1), cell("FR", r.FR, 1),
                                 cell("AR", r.AR, 1), cell("FTAR", r.FTAR, 1), cell("N2A", r.N2A, 1)]) + " \\\\")
    open(os.path.join(out, "tables", "models.tex"), "w").write("\n".join(lines) + "\n")

    # ---- Table III: feature sets
    base = pred["CATBOOST"][["Id", "ExperimentRunId", "MainLabel", "ScenarioCode", "WindowSeconds", "fold_id"]]
    arm_pred = {("QAD", fs): g for fs, g in qarms.groupby("feature_set")}
    for fs, g in cbarms.groupby("feature_set"):
        arm_pred[("CB", fs)] = base.merge(g[["Id", "y_pred"]], on="Id", how="left")
    arm_pred[("CB", "Full")] = pred["CATBOOST"]
    AM = {k: fold_metrics(v) for k, v in arm_pred.items()}
    nfield = {"Flow": 20, "QoS": 5, "Flow+QoS": 25, "Full": 30}
    lines = []
    for mdl, label, sets in [("QAD", "QAD-EdgeIDS", ["Flow", "QoS", "Flow+QoS", "Full"]), ("CB", "CatBoost", ["Flow", "Flow+QoS", "Full"])]:
        if mdl == "CB":
            lines.append("\\midrule")
        for i, fs in enumerate(sets):
            o = AM[(mdl, fs)]
            lines.append(" & ".join([label if i == 0 else "", fs, str(nfield[fs]), f"{o.F1.mean():.3f}"] +
                                    [f"{100 * o[c].mean():.1f}" for c in ["NR", "FR", "AR", "FTAR", "N2A"]]) + " \\\\")
    open(os.path.join(out, "tables", "arms.tex"), "w").write("\n".join(lines) + "\n")

    q_fl, q_fq, q_full = AM[("QAD", "Flow")], AM[("QAD", "Flow+QoS")], AM[("QAD", "Full")]
    c_fl, c_fq = AM[("CB", "Flow")], AM[("CB", "Flow+QoS")]
    gq = q_fq.F1 - q_fl.F1
    gc = c_fq.F1 - c_fl.F1
    X["qos_effect"] = {
        "QAD_F1_gain_pp": round(100 * gq.mean(), 2), "QAD_fold_gains_pp": (100 * gq).round(2).tolist(),
        "QAD_fold_gain_exact_p": wtest(gq)[1], "QAD_FTAR_change_pp": round(100 * (q_fq.FTAR - q_fl.FTAR).mean(), 2),
        "CB_F1_gain_pp": round(100 * gc.mean(), 2), "CB_fault_recall_gain_pp": round(100 * (c_fq.FR - c_fl.FR).mean(), 2),
        "CB_FTAR_change_pp": round(100 * (c_fq.FTAR - c_fl.FTAR).mean(), 2),
        "difference_of_gains_pp": round(100 * (gq - gc).mean(), 2),
        "QAD_Full_minus_Flow_pp": round(100 * (q_full.F1 - q_fl.F1).mean(), 2),
        "QAD_Full_minus_FlowQoS_pp": round(100 * (q_full.F1 - q_fq.F1).mean(), 2),
        "fault_to_normal_pct": {"QAD_Flow": r1(100 * q_fl.F2N.mean()), "QAD_FlowQoS": r1(100 * q_fq.F2N.mean()),
                                "CB_Flow": r1(100 * c_fl.F2N.mean()), "CB_FlowQoS": r1(100 * c_fq.F2N.mean())},
    }

    # run-level feature-set contrasts (QAD)
    RA = {fs: run_table(arm_pred[("QAD", fs)]) for fs in ["Flow", "QoS", "Flow+QoS", "Full"]}
    pairs6 = [("Flow", "QoS"), ("Flow", "Flow+QoS"), ("Flow", "Full"), ("QoS", "Flow+QoS"), ("QoS", "Full"), ("Flow+QoS", "Full")]
    p6 = [wtest(RA[a].rec - RA[b].rec)[1] for a, b in pairs6]
    prim = [("Flow+QoS", "Flow"), ("Full", "Flow+QoS"), ("Flow+QoS", "QoS"), ("Full", "QoS")]
    p4 = [wtest(RA[a].rec - RA[b].rec)[1] for a, b in prim]
    d1 = RA["Flow+QoS"].rec - RA["Flow"].rec
    d2 = RA["Full"].rec - RA["Flow"].rec
    X["qos_effect_run_level"] = {
        "FlowQoS_vs_Flow": dict(improved=int((d1 > 0).sum()), worsened=int((d1 < 0).sum()), unchanged=int((d1 == 0).sum()),
                                mean_pp=round(100 * d1.mean(), 2), p_holm_4=round(float(holm(p4)[0]), 3)),
        "Full_vs_Flow": dict(improved=int((d2 > 0).sum()), worsened=int((d2 < 0).sum()),
                             mean_pp=round(100 * d2.mean(), 2), p_holm_6=round(float(holm(p6)[2]), 3)),
    }

    # fault scenarios, Flow -> Flow+QoS
    FS = {}
    for s in FAULTS:
        FS[s] = {}
        for mdl, key in [("QAD", "qad"), ("CB", "cb")]:
            for fs, tag in [("Flow", "flow"), ("Flow+QoS", "fq")]:
                rt = run_table(arm_pred[(mdl, fs)])
                rt = rt[rt.sc == s]
                FS[s][f"{key}_{tag}_rec"] = 100 * rt.rec.mean()
                FS[s][f"{key}_{tag}_att"] = 100 * rt.att.mean()
    X["fault_scenarios_pct"] = {SCEN[s]: {k: r1(v) for k, v in d.items()} for s, d in FS.items()}

    # ---- Table IV: capture context, fault records
    ctx = rec[["Id", "DeviceType"]]

    def ctx_change(x0, x1):
        res = {}
        for tag, x in (("0", x0), ("1", x1)):
            d = x[x.MainLabel == "NetworkFault"].merge(ctx, on="Id")
            res[tag] = d.groupby(["DeviceType", "ExperimentRunId"]).apply(
                lambda t: pd.Series({"rec": (t.y_pred == "NetworkFault").mean(), "att": (t.y_pred == "CyberAttack").mean(), "n": len(t)}))
        a = res["0"].groupby("DeviceType").agg(rec=("rec", "mean"), att=("att", "mean"), runs=("n", "size"), n=("n", "sum"))
        b = res["1"].groupby("DeviceType").agg(rec=("rec", "mean"), att=("att", "mean"))
        return pd.DataFrame({"runs": a.runs, "records": a.n, "dRec": 100 * (b.rec - a.rec), "dAtt": 100 * (b.att - a.att)})

    cq = ctx_change(arm_pred[("QAD", "Flow")], arm_pred[("QAD", "Flow+QoS")])
    cc = ctx_change(arm_pred[("CB", "Flow")], arm_pred[("CB", "Flow+QoS")])
    sg = lambda v: f"${v:+.1f}$"
    lines = [f"{c} & {int(cq.loc[c, 'runs'])} & {int(cq.loc[c, 'records']):,} & {sg(cq.loc[c, 'dRec'])} & {sg(cq.loc[c, 'dAtt'])} & "
             f"{sg(cc.loc[c, 'dRec'])} & {sg(cc.loc[c, 'dAtt'])} \\\\" for c in ["PC", "Network", "Gateway"]]
    open(os.path.join(out, "tables", "context.tex"), "w").write("\n".join(lines) + "\n")

    # ---- RQ3: QAD vs CatBoost
    RR = {m: run_table(pred[m]) for m in ["QAD_EDGEIDS", "CATBOOST", "LOGISTIC_REGRESSION"]}
    q, c, lr = RR["QAD_EDGEIDS"], RR["CATBOOST"], RR["LOGISTIC_REGRESSION"]
    cls = []
    for lab in CLASSES:
        d = (q.rec - c.rec)[q.lab == lab]
        cls.append(dict(cls=lab, mean_pp=round(100 * d.mean(), 2), improved=int((d > 0).sum()), worsened=int((d < 0).sum()),
                        tied=int((d == 0).sum()), p=wtest(d)[1]))
    for row, ph in zip(cls, holm([r["p"] for r in cls])):
        row["p_holm_3"] = round(float(ph), 4)
    others = [m for m in pred if m != "QAD_EDGEIDS"]
    fa = {m: run_table(pred[m]) for m in pred}
    pf = [wtest(fa["QAD_EDGEIDS"].att[fa["QAD_EDGEIDS"].lab == "NetworkFault"] - fa[m].att[fa[m].lab == "NetworkFault"])[1] for m in others]
    po = [wtest(fa["QAD_EDGEIDS"].rec - fa[m].rec)[1] for m in others]
    i_cb = others.index("CATBOOST")
    dft = fa["QAD_EDGEIDS"].att[q.lab == "NetworkFault"] - fa["CATBOOST"].att[c.lab == "NetworkFault"]
    X["qad_vs_catboost_run_level"] = {
        "by_class": cls,
        "fault_to_attack": dict(mean_pp=round(100 * dft.mean(), 2), p_holm_8=round(float(holm(pf)[i_cb]), 4)),
        "all_runs_true_class_recall": dict(p=round(po[i_cb], 4), p_holm_8=round(float(holm(po)[i_cb]), 3)),
    }
    sc_means = pd.DataFrame({"q": q.groupby("sc").rec.mean(), "c": c.groupby("sc").rec.mean()})
    sens = {}
    for pref, lab in [("NORMAL", "Normal"), ("FAULT", "NetworkFault"), ("ATTACK", "CyberAttack")]:
        d = (sc_means.q - sc_means.c)[sc_means.index.str.startswith(pref)]
        n, p = wtest(d)
        sens[lab] = dict(scenarios=int(len(d)), favor_QAD=int((d > 0).sum()), favor_CB=int((d < 0).sum()), tied=int((d == 0).sum()), exact_p=round(p, 4))
    X["scenario_level_sensitivity"] = sens

    # adaptive path (gate) decomposition
    ch = gate[gate.y_QAD_EDGEIDS != gate.y_soft_vote]
    moves = ch.groupby(["MainLabel", "y_soft_vote", "y_QAD_EDGEIDS"]).size()
    gm = fold_metrics(gate.rename(columns={"y_soft_vote": "y_pred"}))
    gq_ = fold_metrics(gate.rename(columns={"y_QAD_EDGEIDS": "y_pred"}))
    dg = 100 * (gq_.F1 - gm.F1)
    X["adaptive_path"] = {
        "removed_equals_soft_vote_all_records": bool((gate.y_QAD_without_adaptive_path == gate.y_soft_vote).all()),
        "ARF_alone_labels_every_record_attack": bool((gate.y_ARF_alone == "CyberAttack").all()),
        "attack_records_made_correct": int(ch[(ch.MainLabel == "CyberAttack")].shape[0]),
        "fault_records_moved_to_attack": int(ch[(ch.MainLabel == "NetworkFault")].shape[0]),
        "normal_records_moved_to_attack": int(ch[(ch.MainLabel == "Normal")].shape[0]),
        "unchanged": int(len(gate) - len(ch)),
        "all_changes_are_to_attack": bool((ch.y_QAD_EDGEIDS == "CyberAttack").all()),
        "attack_recall_pct": [r1(100 * gm.AR.mean()), r1(100 * gq_.AR.mean())],
        "fault_to_attack_pct": [r1(100 * gm.FTAR.mean()), r1(100 * gq_.FTAR.mean())],
        "macro_F1_change_pp_by_fold": dg.round(2).tolist(),
        "macro_F1_change_mean_pp": round(dg.mean(), 2), "macro_F1_change_median_pp_five_folds": round(dg.median(), 2),
        "exact_p": round(wtest(dg)[1], 3),
    }
    tr = folds[folds.role != "TEST"].sort_values("ExperimentRunId")
    tails = []
    for k, g in tr.groupby("fold_id"):
        t = 0
        for lab in reversed(g.MainLabel.tolist()):
            if lab != "CyberAttack":
                break
            t += 1
        tails.append(t)
    X["adaptive_path"]["trailing_attack_runs_in_training_stream_by_fold"] = tails

    # cost model (Eq. 6)
    a, b = FD["QAD_EDGEIDS"].mean(), FD["CATBOOST"].mean()
    X["cost_model"] = dict(dA=round(a.AR - b.AR, 4), dF=round(a.FTAR - b.FTAR, 4), dN=round(a.N2A - b.N2A, 4),
                           breakeven=round(((a.FTAR - b.FTAR) + (a.N2A - b.N2A)) / (a.AR - b.AR), 2),
                           fault_to_normal_pct=dict(QAD=r1(100 * a.F2N), CatBoost=r1(100 * b.F2N)),
                           normal_to_fault_pct=dict(QAD=r1(100 * a.N2F), CatBoost=r1(100 * b.N2F)))

    # ---- RQ1 extras: Friedman, cleaning, neural training subset
    M = np.array([FD[m].F1.values for m in FD])
    chi, pas = friedmanchisquare(*M)
    W = chi / (M.shape[1] * (M.shape[0] - 1))
    rng = np.random.default_rng(42)
    hits = 0
    for _ in range(10000):
        Mp = np.array([rng.permutation(M[:, j]) for j in range(M.shape[1])]).T
        hits += friedmanchisquare(*Mp)[0] >= chi - 1e-12
    X["friedman"] = dict(chi2=round(chi, 3), p_asymptotic=round(pas, 4), kendall_W=round(W, 3),
                         p_permutation_this_run=round((hits + 1) / 10001, 4),
                         p_permutation_stored=round(float(stored_friedman.loc[stored_friedman.analysis == "MODELS", "p_value_perm"].iloc[0]), 4))
    cl = {a_["arm"]: {k: round(v["overall_test"]["macro_f1_rb"], 4) for k, v in a_.items() if isinstance(v, dict) and "overall_test" in v} for a_ in cleaning}
    X["feature_cleaning_single_split"] = cl
    mm = miss[(miss.scope == "Train") & (miss.report_stage == "BEFORE_ORIGINAL_CORE37") & (miss.in_drop7)]
    X["missingness_train_pct"] = {r.feature: round(r.missing_pct, 1) for r in mm.itertuples()}
    tr0 = folds[(folds.fold_id == 0) & (folds.role != "TEST")].ExperimentRunId
    sub = rec[rec.ExperimentRunId.isin(tr0)].sort_values("Id").groupby("ExperimentRunId").head(300)
    X["neural_training_subset_fold0"] = dict(rows=int(len(sub)), rows_300s=int((sub.WindowSeconds == 300).sum()),
                                             full_training_rows=int(rec.ExperimentRunId.isin(tr0).sum()),
                                             full_training_rows_300s=int((rec[rec.ExperimentRunId.isin(tr0)].WindowSeconds == 300).sum()))
    X["trailing_attack_runs"] = tails

    # ---- RQ4: run size, pooled rates, folds, scenarios (Table V)
    lines = []
    for grp in (["NORMAL_IDLE", "NORMAL_WEB_TRAFFIC", "NORMAL_FILE_TRANSFER"], FAULTS,
                ["ATTACK_BRUTE_FORCE", "ATTACK_DENIAL_OF_SERVICE", "ATTACK_MALWARE_LIKE", "ATTACK_RECONNAISSANCE", "ATTACK_SPOOFING"]):
        if lines:
            lines.append("\\midrule")
        for s in grp:
            qq, cc_, ll = q[q.sc == s], c[c.sc == s], lr[lr.sc == s]
            lines.append(f"{SCEN[s]} & {int(qq.n.sum()):,} & {100 * ll.rec.mean():.1f} & {100 * cc_.rec.mean():.1f} & "
                         f"{100 * qq.rec.mean():.1f} & {100 * qq.rec.min():.1f}--{100 * qq.rec.max():.1f} \\\\")
    open(os.path.join(out, "tables", "scenarios.tex"), "w").write("\n".join(lines) + "\n")
    dos = q[q.sc == "ATTACK_DENIAL_OF_SERVICE"]
    pooled = {}
    for m in ["QAD_EDGEIDS", "CATBOOST", "LOGISTIC_REGRESSION"]:
        g = pred[m]
        at, fl = g[g.MainLabel == "CyberAttack"], g[g.MainLabel == "NetworkFault"]
        pooled[m] = dict(attack_correct=int((at.y_pred == "CyberAttack").sum()), attack_records=int(len(at)),
                         fault_to_attack=int((fl.y_pred == "CyberAttack").sum()), fault_records=int(len(fl)))
    def by_window(m, rid):
        g = pred[m][pred[m].ExperimentRunId == rid]
        return {int(w): r1(100 * (x.y_pred == x.MainLabel).mean()) for w, x in g.groupby("WindowSeconds")}
    qf = FD["QAD_EDGEIDS"].F1.values
    ss = (qf - qf.mean()) ** 2
    fr = pred["QAD_EDGEIDS"]
    X["run_size_and_folds"] = {
        "run_1088": dict(records=int(q.loc[1088, "n"]), share_of_corpus_pct=r1(100 * q.loc[1088, "n"] / q.n.sum()),
                         share_of_DoS_pct=r1(100 * q.loc[1088, "n"] / dos.n.sum()),
                         recall_pct=dict(QAD=r1(100 * q.loc[1088, "rec"]), CatBoost=r1(100 * c.loc[1088, "rec"]), LR=r1(100 * lr.loc[1088, "rec"])),
                         QAD_median_recall_other_DoS_runs=r1(100 * dos.drop(1088).rec.median()),
                         fold=int(fr[fr.ExperimentRunId == 1088].fold_id.iloc[0])),
        "normal_plus_fault_records": int(q[q.lab != "CyberAttack"].n.sum()),
        "pooled": pooled,
        "attack_run_mean_recall_pct": {k: r1(100 * v[v.lab == "CyberAttack"].rec.mean()) for k, v in [("QAD", q), ("CatBoost", c), ("LR", lr)]},
        "run_1085": dict(records=int(q.loc[1085, "n"]), QAD_by_window=by_window("QAD_EDGEIDS", 1085), CB_by_window=by_window("CATBOOST", 1085)),
        "run_1055": dict(QAD=r1(100 * q.loc[1055, "rec"]), CatBoost=r1(100 * c.loc[1055, "rec"]), QAD_by_window=by_window("QAD_EDGEIDS", 1055)),
        "QAD_fold_F1": [round(v, 4) for v in qf], "QAD_fold_share_of_squared_deviation_pct": (100 * ss / ss.sum()).round(1).tolist(),
        "fault_runs_per_fold": fr[fr.MainLabel == "NetworkFault"].groupby("fold_id").ExperimentRunId.nunique().to_dict(),
        "QAD_fault_recall_by_fold_pct": {int(k): r1(100 * (g.y_pred == "NetworkFault").mean()) for k, g in fr[fr.MainLabel == "NetworkFault"].groupby("fold_id")},
    }

    # ---- probes, contexts and collection calendar (Section VI-B)
    clean = rec.assign(ok=(rec.QosPacketLossAvgPercent.fillna(0) == 0) & (rec.QosUptimeRatioPercent.fillna(100) == 100) &
                       (rec.QosReachabilityTransitionCount.fillna(0) == 0)).groupby(["ScenarioCode", "ExperimentRunId"]).ok.all()
    qos_only = arm_pred[("QAD", "QoS")]
    cd = qos_only[qos_only.ScenarioCode == "FAULT_CONNECTION_DROP"]
    m2 = manifest.copy()
    m2["start"] = pd.to_datetime(m2.StartedAtUtc).dt.date.astype(str)
    run_ctx = rec.groupby("ExperimentRunId").DeviceType.agg(lambda s: set(s))
    m2["ctx"] = m2.ExperimentRunId.map(run_ctx)
    m2 = m2.sort_values("StartedAtUtc")
    first10 = m2.head(10)
    X["probes_and_contexts"] = {
        "probe_clean_runs": {SCEN[s]: f"{int(clean[s].sum())}/{int(clean[s].size)}" for s in FAULTS},
        "latency_fault_median_probe_delay_ms": float(rec[rec.ScenarioCode == "FAULT_LATENCY_DEGRADATION"].QosLatencyAvgMs.median()),
        "QoS_only_connection_drop_attack_pct_run_mean": r1(100 * cd.groupby("ExperimentRunId").apply(lambda g: (g.y_pred == "CyberAttack").mean()).mean()),
        "network_context_share_pct": {k: r1(100 * (g.DeviceType == "Network").mean()) for k, g in rec.groupby("MainLabel")},
        "median_probe_delay_ms": rec.groupby(["DeviceType", "MainLabel"]).QosLatencyAvgMs.median().round(2).unstack().to_dict(orient="index"),
        "first_ten_runs": dict(dates=[first10.start.min(), first10.start.max()], classes=sorted(first10.MainLabel.unique().tolist()),
                               contexts=sorted(set().union(*first10.ctx))),
        "first_network_context_run": m2[m2.ctx.apply(lambda s: "Network" in s)].iloc[0][["ExperimentRunId", "start", "MainLabel"]].astype(str).to_dict(),
        "network_only_from": m2[m2.start >= "2026-08-10"].ctx.apply(lambda s: s == {"Network"}).all(),
        "attack_runs_in_september": int(((m2.MainLabel == "CyberAttack") & (m2.start >= "2026-09-01")).sum()),
        "fault_run_dates": [m2[m2.MainLabel == "NetworkFault"].start.min(), m2[m2.MainLabel == "NetworkFault"].start.max()],
    }

    # ---- Table VI: inference cost (stored measurements)
    e = edge.sort_values("latency_p50_mean")
    lines = [f"{NAME[r.model_id]} & {r.latency_p50_mean:.3f} & {r.latency_p95_mean_of_repeat_p95:.3f} & {r.peak_rss_mib_mean:.1f} & {r.footprint_mib:.3f} \\\\"
             for r in e.itertuples()]
    open(os.path.join(out, "tables", "edge.tex"), "w").write("\n".join(lines) + "\n")

    # ---- figures
    style()
    mean_order = sorted(FD, key=lambda m: FD[m].F1.mean())
    fig, ax = plt.subplots(figsize=(2.92, 2.6))
    for i, m in enumerate(mean_order):
        col = QADC if m == "QAD_EDGEIDS" else CBC if m == "CATBOOST" else "#555555"
        ax.scatter(FD[m].F1.values, [i] * 5, s=14, facecolors="none", edgecolors=col, linewidths=0.8, zorder=3)
        ax.scatter([FD[m].F1.mean()], [i], marker="D", s=22, color=col, zorder=4)
    ax.set_yticks(range(len(mean_order)))
    ax.set_yticklabels([NAME[m] for m in mean_order])
    for t, m in zip(ax.get_yticklabels(), mean_order):
        if m in ("QAD_EDGEIDS", "CATBOOST"):
            t.set_color(QADC if m == "QAD_EDGEIDS" else CBC)
    ax.set_xlabel("Run-balanced macro-F1"); ax.set_xlim(0.40, 0.85); ax.set_ylim(-0.6, len(mean_order) - 0.4)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    ax.scatter([], [], s=14, facecolors="none", edgecolors="#555555", label="one fold")
    ax.scatter([], [], marker="D", s=22, color="#555555", label="mean of five folds")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
    fig.savefig(os.path.join(out, "figures", "models.pdf")); plt.close(fig)

    labs = ["Latency\ndegradation", "Packet\nloss", "Connection\ndrop"]
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 2.3), sharey=True, gridspec_kw=dict(wspace=0.14))
    for ax, (k1, k2, ttl) in zip(axs, [("flow_rec", "fq_rec", "Labelled fault (%)"), ("flow_att", "fq_att", "Labelled attack (%)")]):
        for i, s in enumerate(FAULTS):
            for dy, mdl, col in [(0.17, "qad", QADC), (-0.17, "cb", CBC)]:
                a_, b_ = FS[s][f"{mdl}_{k1}"], FS[s][f"{mdl}_{k2}"]
                ax.annotate("", xy=(b_, i + dy), xytext=(a_, i + dy),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, mutation_scale=7, shrinkA=0, shrinkB=0))
                ax.scatter([a_], [i + dy], s=10, color=col, zorder=3)
        ax.set_xlabel(ttl); ax.set_xlim(0, 75); ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_yticks(range(3)); axs[0].set_yticklabels(labs); axs[0].set_ylim(2.55, -0.55)
    h = [Line2D([0], [0], color=QADC, lw=1.2, marker="o", ms=3), Line2D([0], [0], color=CBC, lw=1.2, marker="o", ms=3)]
    fig.legend(h, ["QAD-EdgeIDS", "CatBoost"], loc="lower center", bbox_to_anchor=(0.55, 0.93), ncol=2, handlelength=1.6, columnspacing=1.2)
    panel_letter(axs[0], "a", dx=-0.42); panel_letter(axs[1], "b", dx=-0.08)
    fig.savefig(os.path.join(out, "figures", "fault_scenarios.pdf")); plt.close(fig)

    d = (100 * (q.rec - c.rec)).to_frame("d").join(q[["lab"]])
    rowsp = [("Normal recall (n = 15)", d[d.lab == "Normal"].d), ("Fault recall (n = 15)", d[d.lab == "NetworkFault"].d),
             ("Attack recall (n = 25)", d[d.lab == "CyberAttack"].d), ("Fault-to-attack (n = 15)", 100 * dft)]
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(2.72, 1.9))
    for i, (lab, vals) in enumerate(rowsp):
        ax.scatter(vals.values, i + rng.uniform(-0.15, 0.15, len(vals)), s=12, facecolors="none", edgecolors="#555555", linewidths=0.7, zorder=3)
        ax.scatter([vals.mean()], [i], marker="D", s=26, color=QADC, zorder=4)
    ax.axvline(0, color="#888888", lw=0.7, zorder=1)
    ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rowsp]); ax.set_ylim(3.5, -0.5)
    ax.set_xlabel("QAD-EdgeIDS minus CatBoost (pp)"); ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True); ax.margins(x=0.04)
    fig.savefig(os.path.join(out, "figures", "paired_runs.pdf")); plt.close(fig)
    X["paired_run_means_pp"] = {lab: round(float(v.mean()), 2) for lab, v in rowsp}

    CC = {"Normal": "#56B4E9", "NetworkFault": "#E69F00", "CyberAttack": "#000000"}
    MK = {"Normal": "o", "NetworkFault": "s", "CyberAttack": "^"}
    LB = {"Normal": "Normal", "NetworkFault": "Fault", "CyberAttack": "Attack"}
    hi = [1088, 1085, 1055]
    txt = {1088: "Run 1088 (DoS)", 1055: "Run 1055 (web)", 1085: "Run 1085 (web)"}
    fig, ax = plt.subplots(figsize=(3.1, 2.1))
    for cl_ in CLASSES:
        g = q[q.lab == cl_]
        ax.scatter(g.n, 100 * g.rec, s=14, marker=MK[cl_], facecolors="none", edgecolors=CC[cl_], linewidths=0.9, label=LB[cl_], zorder=3)
        gh = g[g.index.isin(hi)]
        ax.scatter(gh.n, 100 * gh.rec, s=16, marker=MK[cl_], color=CC[cl_], zorder=4)
    ax.set_xscale("log"); ax.set_xlim(150, 2.5e5); ax.set_xlabel("Records in run"); ax.set_ylabel("True-class recall (%)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v / 1000:.0f}k" if v >= 1000 else f"{v:.0f}"))
    ax.set_ylim(-6, 106)
    pos = {1088: ((110000, 24), "right"), 1055: ((8000, 40), "left"), 1085: ((700, 45), "center")}
    for run in hi:
        x_, y_ = q.loc[run, "n"], 100 * q.loc[run, "rec"]
        (tx, ty), ha = pos[run]
        ax.annotate(txt[run], xy=(x_, y_), xytext=(tx, ty), ha=ha, va="center", fontsize=7,
                    arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=2))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.9, borderaxespad=0.1)
    ax.grid(color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
    fig.savefig(os.path.join(out, "figures", "hard_runs.pdf")); plt.close(fig)

    # ---- write numbers and check them against the manuscript
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, set):
            return sorted(o)
        return o
    X = conv(X)
    json.dump(X, open(os.path.join(out, "numbers.json"), "w"), indent=2)

    S = summ
    checks = [
        ("records", X["records"], 454018), ("runs", X["runs"], 55),
        ("CatBoost macro-F1", round(S.loc["CATBOOST", "F1"], 3), 0.655), ("QAD macro-F1", round(S.loc["QAD_EDGEIDS", "F1"], 3), 0.652),
        ("QAD Flow F1", round(q_fl.F1.mean(), 3), 0.579), ("QAD Flow+QoS F1", round(q_fq.F1.mean(), 3), 0.642),
        ("CB Flow F1", round(c_fl.F1.mean(), 3), 0.616), ("CB Flow+QoS F1", round(c_fq.F1.mean(), 3), 0.642),
        ("QAD FTAR Flow", r1(100 * q_fl.FTAR.mean()), 53.0), ("QAD FTAR Flow+QoS", r1(100 * q_fq.FTAR.mean()), 32.4),
        ("CB FTAR Flow", r1(100 * c_fl.FTAR.mean()), 10.0), ("CB FTAR Flow+QoS", r1(100 * c_fq.FTAR.mean()), 15.0),
        ("QAD attack recall", r1(S.loc["QAD_EDGEIDS", "AR"]), 82.0), ("CB attack recall", r1(S.loc["CATBOOST", "AR"]), 77.4),
        ("QAD FTAR Full", r1(S.loc["QAD_EDGEIDS", "FTAR"]), 32.9), ("CB FTAR Full", r1(S.loc["CATBOOST", "FTAR"]), 14.9),
        ("QAD F1 gain pp", X["qos_effect"]["QAD_F1_gain_pp"], 6.28), ("QAD FTAR change pp", X["qos_effect"]["QAD_FTAR_change_pp"], -20.55),
        ("CB F1 gain pp", X["qos_effect"]["CB_F1_gain_pp"], 2.55), ("CB fault recall gain pp", X["qos_effect"]["CB_fault_recall_gain_pp"], 14.9),
        ("CB FTAR change pp", X["qos_effect"]["CB_FTAR_change_pp"], 5.04), ("difference of gains pp", X["qos_effect"]["difference_of_gains_pp"], 3.72),
        ("normal run diff pp", X["qad_vs_catboost_run_level"]["by_class"][0]["mean_pp"], -8.31),
        ("fault run diff pp", X["qad_vs_catboost_run_level"]["by_class"][1]["mean_pp"], -7.69),
        ("attack run diff pp", X["qad_vs_catboost_run_level"]["by_class"][2]["mean_pp"], 9.37),
        ("FTAR run diff pp", X["qad_vs_catboost_run_level"]["fault_to_attack"]["mean_pp"], 15.89),
        ("p_holm normal", X["qad_vs_catboost_run_level"]["by_class"][0]["p_holm_3"], 0.0011),
        ("p_holm fault", X["qad_vs_catboost_run_level"]["by_class"][1]["p_holm_3"], 0.0039),
        ("p_holm attack", X["qad_vs_catboost_run_level"]["by_class"][2]["p_holm_3"], 0.0039),
        ("p_holm FTAR (8)", round(X["qad_vs_catboost_run_level"]["fault_to_attack"]["p_holm_8"], 3), 0.031),
        ("p_holm all runs (8)", X["qad_vs_catboost_run_level"]["all_runs_true_class_recall"]["p_holm_8"], 0.548),
        ("gate attack correct", X["adaptive_path"]["attack_records_made_correct"], 20251),
        ("gate fault moved", X["adaptive_path"]["fault_records_moved_to_attack"], 7338),
        ("gate normal moved", X["adaptive_path"]["normal_records_moved_to_attack"], 11176),
        ("gate unchanged", X["adaptive_path"]["unchanged"], 415253),
        ("gate median change pp", X["adaptive_path"]["macro_F1_change_median_pp_five_folds"], -1.47),
        ("gate mean change pp", X["adaptive_path"]["macro_F1_change_mean_pp"], 1.05),
        ("cost breakeven", X["cost_model"]["breakeven"], 6.52),
        ("Friedman W", X["friedman"]["kendall_W"], 0.385), ("Friedman p", X["friedman"]["p_asymptotic"], 0.0516),
        ("run 1088 records", X["run_size_and_folds"]["run_1088"]["records"], 136975),
        ("pooled QAD attack correct", pooled["QAD_EDGEIDS"]["attack_correct"], 205324),
        ("pooled CB attack correct", pooled["CATBOOST"]["attack_correct"], 186999),
        ("pooled QAD fault->attack", pooled["QAD_EDGEIDS"]["fault_to_attack"], 13396),
        ("pooled CB fault->attack", pooled["CATBOOST"]["fault_to_attack"], 6063),
        ("latency median ms", X["probes_and_contexts"]["latency_fault_median_probe_delay_ms"], 121.0),
        ("QoS-only CD attack pct", X["probes_and_contexts"]["QoS_only_connection_drop_attack_pct_run_mean"], 75.1),
        ("attack runs in September", X["probes_and_contexts"]["attack_runs_in_september"], 10),
        ("NN subset rows", X["neural_training_subset_fold0"]["rows"], 13200),
        ("NN subset 300 s rows", X["neural_training_subset_fold0"]["rows_300s"], 12),
    ]
    bad = [(n, got, exp) for n, got, exp in checks if not np.isclose(float(got), float(exp), atol=1e-9)]
    report = [f"{'OK ' if (n, g, e) not in bad else 'BAD'} {n}: computed {g}, manuscript {e}" for n, g, e in checks]
    open(os.path.join(out, "check_against_manuscript.txt"), "w").write("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\n{len(checks) - len(bad)} of {len(checks)} quoted values reproduced exactly.")
    print(f"Tables, figures, numbers.json and the check report are in {out}")


if __name__ == "__main__":
    main()
