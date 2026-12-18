"""
export_fairness.py
------------------
Bias and fairness results for the dashboard, computed exactly as in
notebooks/bias_fairness.ipynb (equiboots, sex and age band, out-of-fold
predictions of the best model at its stored threshold) and saved as small
CSV/JSON so the dashboard needs no equiboots at runtime.

Called from export_dashboard.py; writes to the same folder:

fairness.csv           one row per child: sex, age_band, y_val, y_prob, y_pred
fairness_point.json    point metrics per group + chi-square tests (Bonferroni)
fairness_boot.csv      per bootstrap and group: ROC AUC and the differences
                       from the reference group used by the violin plots
fairness_boot_tests.json  bootstrap tests on every difference (Bonferroni),
                       with mean difference and 95% CI
fairness_roc_boot.csv  bootstrapped ROC per group on a fixed FPR grid
                       (mean TPR with 2.5/97.5 percentiles)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import equiboots as eqb

FAIRNESS_VARS = ["sex", "age_band"]
REFERENCE = {"sex": "Boys", "age_band": "<1 yr"}
GROUP_ORDER = {"sex": ["Boys", "Girls"], "age_band": ["<1 yr", "1-5 yr", "\u22655 yr"]}

POINT_METRICS = [
    "ROC AUC", "Average Precision Score", "Precision", "Recall", "Specificity",
    "F1 Score", "FP Rate", "FN Rate", "Prevalence", "Predicted Prevalence",
    "Brier Score", "Calibration AUC", "Accuracy", "TP", "FP", "FN", "TN",
]
BOOT_TEST_METRICS = [
    "Accuracy_diff", "Precision_diff", "Recall_diff", "F1_Score_diff",
    "Specificity_diff", "FP_Rate_diff", "FN_Rate_diff", "Prevalence_diff",
    "Predicted_Prevalence_diff", "ROC_AUC_diff", "Average_Precision_Score_diff",
    "Brier_Score_diff", "Calibration_AUC_diff",
]
# What the violin plots show (same four as the notebook)
VIOLIN_DIFFS = ["ROC_AUC_diff", "Average_Precision_Score_diff", "Recall_diff", "FP_Rate_diff"]
FPR_GRID = np.linspace(0, 1, 101)


def _num(v):
    """JSON-safe float (equiboots returns numpy scalars and sometimes NaN)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else round(f, 6)


def _test_dict(res):
    ci = getattr(res, "confidence_interval", None)
    return {
        "statistic": _num(res.statistic),
        "p_value": _num(res.p_value),
        "significant": bool(res.is_significant),
        "test": res.test_name,
        "ci": [_num(ci[0]), _num(ci[1])] if ci else None,
    }


def fairness_frame(X):
    return pd.DataFrame(
        {
            "sex": X["male"].map({1: "Boys", 0: "Girls"}).astype(str).values,
            "age_band": pd.cut(
                X["age_years"],
                bins=[-np.inf, 1, 5, np.inf],
                right=False,
                labels=GROUP_ORDER["age_band"],
            ).astype(str).values,
        }
    )


def export_fairness(X, y, y_prob, threshold, out, n_boot=2000, echo=print):
    out = Path(out)
    y_true = np.asarray(y).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    fairness_df = fairness_frame(X)

    per_child = fairness_df.copy()
    per_child["y_val"] = y_true
    per_child["y_prob"] = np.round(y_prob, 6)
    per_child["y_pred"] = y_pred
    per_child.to_csv(out / "fairness.csv", index=False)

    # ---- point estimates and chi-square tests ------------------------------
    eq = eqb.EquiBoots(
        y_true=y_true, y_prob=y_prob, y_pred=y_pred,
        fairness_df=fairness_df, fairness_vars=FAIRNESS_VARS,
    )
    eq.grouper(groupings_vars=FAIRNESS_VARS)
    point_config = {
        "test_type": "chi_square",
        "alpha": 0.05,
        "adjust_method": "bonferroni",
        "confidence_level": 0.95,
        "classification_task": "binary_classification",
    }
    point = {"threshold": round(float(threshold), 4), "reference": REFERENCE,
             "groups": GROUP_ORDER, "vars": {}}
    for var in FAIRNESS_VARS:
        metrics = eq.get_metrics(eq.slicer(var))
        tests = eq.analyze_statistical_significance(metrics, var, point_config)
        point["vars"][var] = {
            "metrics": {
                g: {m: _num(metrics[g].get(m)) for m in POINT_METRICS}
                for g in GROUP_ORDER[var] if g in metrics
            },
            "n": {g: int((fairness_df[var] == g).sum()) for g in GROUP_ORDER[var]},
            "n_aki": {g: int(y_true[fairness_df[var] == g].sum()) for g in GROUP_ORDER[var]},
            "tests": {
                k: {m: _test_dict(r) for m, r in v.items()} for k, v in tests.items()
            },
        }
    (out / "fairness_point.json").write_text(
        json.dumps(point, indent=1, ensure_ascii=False) + "\n"
    )

    # ---- bootstrap ---------------------------------------------------------
    seeds = list(range(n_boot))
    eb = eqb.EquiBoots(
        y_true=y_true, y_pred=y_pred, y_prob=y_prob,
        fairness_df=fairness_df, fairness_vars=FAIRNESS_VARS,
        seeds=seeds, reference_groups=[REFERENCE[v] for v in FAIRNESS_VARS],
        task="binary_classification", bootstrap_flag=True,
        num_bootstraps=n_boot, boot_sample_size=len(y_true), group_min_size=1,
        balanced=False, stratify_by_outcome=True,
    )
    eb.set_fix_seeds(seeds)
    eb.grouper(groupings_vars=FAIRNESS_VARS)

    boot_config = {
        "test_type": "bootstrap_test",
        "alpha": 0.05,
        "adjust_method": "bonferroni",
        "confidence_level": 0.95,
        "classification_task": "binary_classification",
        "tail_type": "two_tailed",
        "metrics": BOOT_TEST_METRICS,
    }

    boot_rows, roc_rows, boot_tests = [], [], {}
    for var in FAIRNESS_VARS:
        sliced = eb.slicer(var)
        metrics = eb.get_metrics(sliced)
        diffs = eb.calculate_differences(metrics, var)
        tests = eb.analyze_statistical_significance(
            metric_dict=metrics, var_name=var, test_config=boot_config,
            differences=diffs,
        )
        boot_tests[var] = {
            g: {m: _test_dict(r) for m, r in t.items()} for g, t in tests.items()
        }

        for b, (m_b, d_b) in enumerate(zip(metrics, diffs)):
            for g in GROUP_ORDER[var]:
                if g not in m_b:
                    continue
                row = {"var": var, "group": g, "boot": b,
                       "ROC AUC": _num(m_b[g].get("ROC AUC"))}
                for d in VIOLIN_DIFFS:
                    row[d] = _num(d_b.get(g, {}).get(d))
                boot_rows.append(row)

        # Bootstrapped ROC: interpolate each resample's TPR onto FPR_GRID
        for g in GROUP_ORDER[var]:
            tprs = []
            for s in sliced:
                if g not in s:
                    continue
                yt, yp = np.asarray(s[g]["y_true"]), np.asarray(s[g]["y_prob"])
                if yt.min() == yt.max():
                    continue
                fpr, tpr, _ = roc_curve(yt, yp)
                tprs.append(np.interp(FPR_GRID, fpr, tpr))
            tprs = np.array(tprs)
            mean = tprs.mean(axis=0)
            lo, hi = np.percentile(tprs, [2.5, 97.5], axis=0)
            mean[0], lo[0], hi[0] = 0.0, 0.0, 0.0
            for f, m, l, h in zip(FPR_GRID, mean, lo, hi):
                roc_rows.append((var, g, round(f, 2), round(m, 5), round(l, 5), round(h, 5)))

    pd.DataFrame(boot_rows).round(5).to_csv(out / "fairness_boot.csv", index=False)
    (out / "fairness_boot_tests.json").write_text(
        json.dumps({"n_boot": n_boot, "reference": REFERENCE, "vars": boot_tests},
                   indent=1, ensure_ascii=False) + "\n"
    )
    pd.DataFrame(
        roc_rows, columns=["var", "group", "fpr", "tpr_mean", "tpr_lo", "tpr_hi"]
    ).to_csv(out / "fairness_roc_boot.csv", index=False)
    echo(f"Fairness: {n_boot} bootstraps, files written to {out}/")
