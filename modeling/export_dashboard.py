"""
export_dashboard.py
-------------------
Write the trained models' results to reports/dashboard/ as small CSV/JSON
files for the AKI-fUTI dashboard in lshpaner/flask_apps, which reads them
straight from this repo on GitHub. Nothing heavy is exported: no pickles,
no features beyond the counts and summaries below.

    make export_dashboard

Uses the same models, folds and thresholds as
notebooks/model_performance.ipynb:
  * best run per algorithm by SELECT_METRIC (K-Fold Average Precision)
  * out-of-fold probabilities from evaluate_kfold_oof (10 folds, seed 222)
  * each model's stored threshold, model.threshold["average_precision"]

Files written
-------------
models.csv       one row per child: model_<algo> probabilities, y_val
thresholds.json  {"model_<algo>": threshold}
age_freq.csv     variable, age_group, level, count (bar graphs by age)
table1.csv       label, no_aki, aki, p, indent, bold_p
about.json       cohort counts, best model, bootstrap 95% CIs, settings
fairness*.csv/json  bias and fairness by sex and age band for the best model
                 (see modeling/export_fairness.py)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from core.constants import target_outcome
from core.functions import evaluate_kfold_oof
from core.model_registry import best_per_algo, load_best_per_algo

app = typer.Typer(add_completion=False)

ALGO_ORDER = ["lr", "rf", "xgb", "cat"]
ALGO_LABELS = {
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "cat": "CatBoost",
}

AGE_BINS = [-np.inf, 0.25, 0.5, 1, 2, 5, 10, np.inf]
AGE_LABELS = ["<3 mo", "3-6 mo", "6-12 mo", "1-2 yr", "2-5 yr", "5-10 yr", "\u226510 yr"]

# Bar-graph variables: label -> (column, level when 0, level when > 0)
BINARY_VARS = {
    "AKI": ("aki", "No AKI", "AKI"),
    "Sex": ("male", "Girls", "Boys"),
    "Preexisting CAKUT": ("preexisting_cakut", "No", "Yes"),
    "Previous UTI": ("n_previous_utis", "No", "Yes"),
    "Preterm Birth": ("preterm_birth", "No", "Yes"),
    "Low Birth Weight (<2.5 kg)": ("low_birth_weight", "No", "Yes"),
    "Vomiting": ("vomiting", "No", "Yes"),
    "Dehydration": ("dehydration", "No", "Yes"),
    "Sepsis": ("sepsis", "No", "Yes"),
    "Capillary Refill >2 s": ("cap_refill_gt_2s", "No", "Yes"),
    "Heart Rate >2 SDS": ("hr_gt_2sds", "No", "Yes"),
    "GCS <15": ("gcs_lt_15", "No", "Yes"),
}

TABLE1_CONT = [
    ("Age (years)", "age_years"),
    ("Weight (kg)", "weight_kg"),
    ("Max Body Temperature (\u00b0C)", "max_temp"),
    ("Sodium (mmol/L)", "na"),
    ("Potassium (mmol/L)", "k"),
    ("Chloride (mmol/L)", "cl"),
    ("CRP (mg/dL)", "crp"),
    ("Neutrophils (/\u00b5L)", "neutrophils"),
    ("Hemoglobin (g/dL)", "hemoglobin"),
    ("Platelets (/\u00b5L)", "platelets"),
]
TABLE1_CAT = [
    ("Male", "male"),
    ("Preterm Birth", "preterm_birth"),
    ("Low Birth Weight (<2.5 kg)", "low_birth_weight"),
    ("Preexisting CAKUT", "preexisting_cakut"),
    ("One or More Previous UTIs", "n_previous_utis"),
    ("Vomiting", "vomiting"),
    ("GCS <15", "gcs_lt_15"),
    ("Dehydration", "dehydration"),
    ("Capillary Refill >2 s", "cap_refill_gt_2s"),
    ("Heart Rate >2 SDS", "hr_gt_2sds"),
    ("Sepsis", "sepsis"),
]


def age_freq(df):
    """Counts of each binary variable by age group, two levels per variable."""
    age = pd.cut(df["age_years"], AGE_BINS, right=False, labels=AGE_LABELS)
    rows = []
    for label, (col, lo, hi) in BINARY_VARS.items():
        flag = (df[col] > 0).astype(float).where(df[col].notna())
        for grp in AGE_LABELS:
            sub = flag[age == grp].dropna()
            rows.append((label, grp, lo, int((sub == 0).sum())))
            rows.append((label, grp, hi, int((sub == 1).sum())))
    return pd.DataFrame(rows, columns=["variable", "age_group", "level", "count"])


def _fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


def _median_iqr(s):
    s = s.dropna()
    q1, q2, q3 = np.percentile(s, [25, 50, 75])
    f = (lambda v: f"{v:,.0f}") if q2 >= 1000 else (lambda v: f"{v:.2f}")
    return f"{f(q2)} ({f(q1)}\u2013{f(q3)})"


def _count_pct(s):
    s = s.dropna()
    k = int((s > 0).sum())
    return f"{k} ({100 * k / len(s):.2f}%)"


def _cat_p(df, col):
    t = pd.crosstab(df["aki"], df[col] > 0)
    if t.shape != (2, 2):
        return 1.0
    if (stats.contingency.expected_freq(t) < 5).any():
        return stats.fisher_exact(t).pvalue
    return stats.chi2_contingency(t).pvalue


def table1(df):
    """Admission characteristics, no AKI vs. AKI (median/IQR, n/%)."""
    aki = df["aki"] == 1
    n0, n1 = int((~aki).sum()), int(aki.sum())
    rows = []
    for label, col in TABLE1_CONT:
        if col not in df:
            continue
        p = stats.mannwhitneyu(df.loc[~aki, col].dropna(), df.loc[aki, col].dropna()).pvalue
        rows.append((label, _median_iqr(df.loc[~aki, col]),
                     _median_iqr(df.loc[aki, col]), _fmt_p(p), False, p < 0.001))

    band = pd.cut(df["age_years"], [-np.inf, 1, 5, np.inf], right=False,
                  labels=["Age <1 yr", "Age 1\u20135 yr", "Age \u22655 yr"])
    p_band = stats.chi2_contingency(pd.crosstab(band, df["aki"])).pvalue
    rows.append(("Age Band", "\u2013", "\u2013", _fmt_p(p_band), False, p_band < 0.001))
    for lvl in band.cat.categories:
        k0 = int(((band == lvl) & ~aki).sum())
        k1 = int(((band == lvl) & aki).sum())
        rows.append((lvl, f"{k0} ({100 * k0 / n0:.2f}%)",
                     f"{k1} ({100 * k1 / n1:.2f}%)", "\u2013", True, False))

    for label, col in TABLE1_CAT:
        if col not in df:
            continue
        p = _cat_p(df, col)
        rows.append((label, _count_pct(df.loc[~aki, col]),
                     _count_pct(df.loc[aki, col]), _fmt_p(p), False, p < 0.001))
    return pd.DataFrame(rows, columns=["label", "no_aki", "aki", "p", "indent", "bold_p"])


def bootstrap_metrics(y, p, thr, n_boot=2000, seed=222):
    """Point estimate (95% bootstrap CI) for the About the Model table."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)

    def calc(yy, pp):
        pred = (pp >= thr).astype(int)
        tn = int(((pred == 0) & (yy == 0)).sum())
        fp = int(((pred == 1) & (yy == 0)).sum())
        return {
            "AUC ROC": roc_auc_score(yy, pp),
            "Precision / PPV": precision_score(yy, pred, zero_division=0),
            "Average Precision": average_precision_score(yy, pp),
            "Sensitivity / Recall": recall_score(yy, pred),
            "Specificity": tn / (tn + fp) if tn + fp else 0.0,
            "F1-Score": f1_score(yy, pred),
            "Brier Score": brier_score_loss(yy, pp),
        }

    point = calc(y, p)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for k, v in calc(y[idx], p[idx]).items():
            boots[k].append(v)
    out = []
    for k, v in point.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        out.append([k, f"{v:.3f} ({lo:.3f}\u2013{hi:.3f})"])
    out.append(["Model Threshold (Point Estimate)", f"{thr:.3f}"])
    return out


def _fmt_value(v):
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def model_settings(algo, model):
    """
    The tuned hyperparameters of one model, as "name = value" text.

    Reads the estimator step's parameters for every key in that algorithm's
    search grid (core/config.py), so only what was actually tuned is shown.
    """
    from core.config import model_definitions  # needs the MLflow artifacts

    grid = model_definitions[algo]["tuned_parameters"]
    grid = grid[0] if isinstance(grid, list) else grid
    params = getattr(model, "estimator", model).get_params()
    parts = []
    for key in grid:
        if key in params and not key.endswith("__verbose"):
            name = key.split("__", 1)[1]
            parts.append(f"{name} = {_fmt_value(params[key])}")
    return ", ".join(parts)


@app.command()
def main(
    features_path: str = "./data/processed/X.parquet",
    labels_path: str = f"./data/processed/y_{target_outcome}.parquet",
    select_metric: str = "K-Fold Average Precision",
    output_dir: str = "./reports/dashboard",
    n_boot: int = 2000,
):
    X = pd.read_parquet(features_path)
    y = pd.read_parquet(labels_path).squeeze().astype(int)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    experiment = f"{target_outcome}_model"  # main models, not ablation runs
    winners = best_per_algo(select_metric, experiment=experiment)
    typer.echo(winners[["algo", "winner", select_metric]].to_string(index=False))
    models = load_best_per_algo(select_metric, experiment=experiment)
    algos = [a for a in ALGO_ORDER if a in models] + [
        a for a in models if a not in ALGO_ORDER
    ]

    probs, thresholds, settings = {}, {}, []
    for algo in algos:
        model = models[algo]
        res = evaluate_kfold_oof(model, X, y, n_splits=10, random_state=222)
        probs[f"model_{algo}"] = res["y_prob_oof"].values
        thresholds[f"model_{algo}"] = round(float(model.threshold["average_precision"]), 4)
        try:
            settings.append([ALGO_LABELS.get(algo, algo), model_settings(algo, model)])
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"Could not read settings for {algo}: {exc}")
        typer.echo(
            f"{algo}: AUC {roc_auc_score(y, probs[f'model_{algo}']):.3f}, "
            f"AP {average_precision_score(y, probs[f'model_{algo}']):.3f}, "
            f"threshold {thresholds[f'model_{algo}']:.3f}"
        )

    df_models = pd.DataFrame(probs).round(6)
    df_models["y_val"] = y.values
    df_models.to_csv(out / "models.csv", index=False)
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")

    df = X.copy()
    df["aki"] = y.values
    age_freq(df).to_csv(out / "age_freq.csv", index=False)
    table1(df).to_csv(out / "table1.csv", index=False)

    best = max(probs, key=lambda m: average_precision_score(y, probs[m]))
    about = {
        "best_model": best,
        "n": int(len(y)),
        "n_aki": int(y.sum()),
        "n_no_aki": int((y == 0).sum()),
        "age_only_auc": round(float(roc_auc_score(y, X["age_years"])), 3),
        "threshold_note": (
            "Decision threshold per model: the one stored on the model during "
            "evaluation (model.threshold[\"average_precision\"])"
        ),
        "metrics": bootstrap_metrics(y, probs[best], thresholds[best], n_boot=n_boot),
        "settings": settings,
    }
    (out / "about.json").write_text(json.dumps(about, indent=2, ensure_ascii=False) + "\n")
    typer.echo(f"Best model: {best}. Wrote dashboard files to {out}/")

    # Bias and fairness for the best model, as in notebooks/bias_fairness.ipynb
    from modeling.export_fairness import export_fairness

    export_fairness(X, y, probs[best], thresholds[best], out, n_boot=n_boot,
                    echo=typer.echo)


if __name__ == "__main__":
    app()
