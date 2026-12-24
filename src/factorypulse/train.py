"""Train and evaluate the 24-hour failure model.

Leakage controls:
  1. Features use only past data (built in dbt, checked by a dbt test).
  2. Time-based split: train Jan-Aug, validate Sep, test Oct-Dec 2015.
  3. A 24 h gap before every split boundary, so no label window crosses into the next split.
  4. Model choice, early stopping, threshold and calibration use VALIDATION only; test is touched once.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import duckdb
import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ARTIFACTS, GAP_HOURS, HORIZON_HOURS, MLFLOW_URI, REPORTS, TRAIN_END, VALID_END, WAREHOUSE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
NON_FEATURES = {"machine_id", "ts", "model", "label_fail_24h", "label_component", "next_failure_ts"}


@dataclass
class Split:
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame


def load_features(db_path: str | None = None) -> pd.DataFrame:
    con = duckdb.connect(str(db_path or WAREHOUSE), read_only=True)
    df = con.sql("SELECT * FROM feature_store ORDER BY ts, machine_id").df()
    con.close()
    df["ts"] = pd.to_datetime(df["ts"])
    for m in ("model1", "model2", "model3", "model4"):
        df[f"is_{m}"] = (df["model"] == m).astype(int)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES]


def time_split(df: pd.DataFrame) -> tuple[Split, Split, Split]:
    train_end, valid_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VALID_END)
    gap = pd.Timedelta(hours=GAP_HOURS)
    feats = feature_columns(df)
    tr = df[df.ts <= train_end - gap]
    va = df[(df.ts > train_end) & (df.ts <= valid_end - gap)]
    te = df[df.ts > valid_end]
    mk = lambda d: Split(d[feats].reset_index(drop=True), d["label_fail_24h"].to_numpy(),  # noqa: E731
                         d[["machine_id", "ts", "label_component", "next_failure_ts"]].reset_index(drop=True))
    return mk(tr), mk(va), mk(te)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def point_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "auprc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": float(f1_score(y, pred)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "threshold": thr,
    }


def threshold_for_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float) -> float:
    """Lowest threshold whose false-positive rate on (validation) data is <= target_fpr."""
    neg = np.sort(p[y == 0])[::-1]
    k = int(np.floor(target_fpr * len(neg)))          # number of negatives allowed above the threshold
    return float(np.nextafter(neg[k], np.inf)) if k < len(neg) else float(neg.min())


def recall_at_fpr(y_val, p_val, y_test, p_test, targets=(0.001, 0.005, 0.01)) -> dict[str, dict]:
    """Operating points: pick the threshold on VALIDATION for a target false-alarm rate, report TEST recall."""
    out = {}
    for t in targets:
        thr = threshold_for_fpr(y_val, p_val, t)
        pred = p_test >= thr
        out[f"fpr_{t:g}"] = {"threshold": thr,
                             "test_recall": float(pred[y_test == 1].mean()),
                             "test_fpr": float(pred[y_test == 0].mean())}
    return out


def event_metrics(meta: pd.DataFrame, p: np.ndarray, thr: float, failures: pd.DataFrame) -> dict[str, float]:
    """Business view: of the real failures in the test period, how many got >=1 alert in the 24 h before?"""
    alerts = meta.assign(p=p)
    alerts = alerts[alerts.p >= thr][["machine_id", "ts"]]
    caught, leads = 0, []
    for f in failures.itertuples():
        w = alerts[(alerts.machine_id == f.machine_id) & (alerts.ts < f.ts) &
                   (alerts.ts >= f.ts - pd.Timedelta(hours=HORIZON_HOURS))]
        if len(w):
            caught += 1
            leads.append((f.ts - w.ts.min()).total_seconds() / 3600)
    months = (meta.ts.max() - meta.ts.min()).days / 30.4
    labelled_pos = meta.assign(p=p)
    false_alarms = int(((labelled_pos.p >= thr) & (labelled_pos.label_component == "none")).sum())
    return {
        "failures_in_test": int(len(failures)),
        "failures_caught_24h": caught,
        "failure_catch_rate": caught / max(len(failures), 1),
        "median_lead_time_h": float(np.median(leads)) if leads else 0.0,
        "false_alarms_per_machine_month": false_alarms / (meta.machine_id.nunique() * max(months, 1e-9)),
    }


def train(db_path: str | None = None, use_mlflow: bool = True) -> dict:
    t0 = time.time()
    df = load_features(db_path)
    tr, va, te = time_split(df)
    feats = list(tr.X.columns)
    print(f"rows train={len(tr.y):,} valid={len(va.y):,} test={len(te.y):,} | "
          f"positive rate train={tr.y.mean():.4f} test={te.y.mean():.4f} | features={len(feats)}")

    pos_w = float((tr.y == 0).sum() / max((tr.y == 1).sum(), 1))
    err_cols = [c for c in feats if c.startswith("error")]
    models: dict[str, object] = {}
    val_scores: dict[str, np.ndarray] = {}

    # Baseline 1: a maintenance engineer's rule of thumb - "recent error codes mean trouble"
    val_scores["rule_error_count"] = va.X[err_cols].sum(axis=1).to_numpy(dtype=float)

    # Baseline 2: logistic regression
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(tr.X, tr.y)
    models["logistic_regression"] = lr
    val_scores["logistic_regression"] = lr.predict_proba(va.X)[:, 1]

    # LightGBM with early stopping on validation
    lgbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, scale_pos_weight=pos_w, random_state=SEED,
                              verbose=-1)
    lgbm.fit(tr.X, tr.y, eval_set=[(va.X, va.y)], eval_metric="average_precision",
             callbacks=[lgb.early_stopping(100, verbose=False)])
    models["lightgbm"] = lgbm
    val_scores["lightgbm"] = lgbm.predict_proba(va.X)[:, 1]

    # XGBoost with early stopping on validation
    xgbm = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="aucpr",
                             early_stopping_rounds=100, random_state=SEED, n_jobs=2)
    xgbm.fit(tr.X, tr.y, eval_set=[(va.X, va.y)], verbose=False)
    models["xgboost"] = xgbm
    val_scores["xgboost"] = xgbm.predict_proba(va.X)[:, 1]

    val_auprc = {k: float(average_precision_score(va.y, s)) for k, s in val_scores.items()}
    best = max((k for k in models), key=lambda k: val_auprc[k])
    print("validation AUPRC:", {k: round(v, 4) for k, v in val_auprc.items()}, "-> best:", best)

    # Calibrate the chosen model on validation (isotonic) so probabilities mean what they say
    cal = IsotonicRegression(out_of_bounds="clip").fit(val_scores[best], va.y)
    thr = best_f1_threshold(va.y, cal.predict(val_scores[best]))

    con = duckdb.connect(str(db_path or WAREHOUSE), read_only=True)
    test_failures = con.sql(f"SELECT machine_id, ts FROM fact_failures WHERE ts > TIMESTAMP '{VALID_END}' "
                            "ORDER BY ts").df()
    con.close()
    test_failures["ts"] = pd.to_datetime(test_failures["ts"])

    # ---- one-time test evaluation, every model scored with its own validation-chosen threshold
    results: dict[str, dict] = {}
    test_scores: dict[str, np.ndarray] = {"rule_error_count": te.X[err_cols].sum(axis=1).to_numpy(float)}
    for k, m in models.items():
        test_scores[k] = m.predict_proba(te.X)[:, 1]
    for k, s in test_scores.items():
        if k == best:
            s_cal = cal.predict(s)
            results[k] = {**point_metrics(te.y, s_cal, thr),
                          **event_metrics(te.meta, s_cal, thr, test_failures), "calibrated": True}
        else:
            k_thr = best_f1_threshold(va.y, val_scores[k])
            results[k] = point_metrics(te.y, s, k_thr)
    results["prior_no_skill"] = {"auprc": float(te.y.mean())}
    results[best]["recall_at_fixed_false_alarm_rate"] = recall_at_fpr(va.y, val_scores[best], te.y, test_scores[best])

    # Which component will fail? (trained on positive rows only; used to pre-fill work orders)
    pos_tr = tr.meta.label_component != "none"
    pos_te = te.meta.label_component != "none"
    comp = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15,
                              random_state=SEED, verbose=-1)
    comp.fit(tr.X[pos_tr.values], tr.meta.label_component[pos_tr])
    comp_pred = comp.predict(te.X[pos_te.values])
    majority = tr.meta.label_component[pos_tr].value_counts().idxmax()
    results["component_model"] = {
        "accuracy": float(accuracy_score(te.meta.label_component[pos_te], comp_pred)),
        "majority_class_accuracy": float((te.meta.label_component[pos_te] == majority).mean()),
        "n_test_positive_rows": int(pos_te.sum()),
    }

    shap_summary = explain_global(models[best], te.X, best)
    if shap_summary:
        from .explain import global_summary
        (REPORTS / "shap_summary.md").write_text(global_summary(shap_summary), encoding="utf-8")

    bundle = {"model": models[best], "model_name": best, "features": feats, "calibrator": cal,
              "threshold": thr, "component_model": comp, "trained_at": pd.Timestamp.now().isoformat()}
    joblib.dump(bundle, ARTIFACTS / "model.joblib")

    write_predictions(te.meta, cal.predict(test_scores[best]), thr, db_path)
    summary = {"best_model": best, "validation_auprc": val_auprc, "test": results,
               "shap_top_features": shap_summary, "n_features": len(feats),
               "rows": {"train": len(tr.y), "valid": len(va.y), "test": len(te.y)},
               "seconds": round(time.time() - t0, 1)}
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))

    if use_mlflow:
        log_mlflow(summary, models, best, tr, feats)
    print(json.dumps({"best": best, "test": results[best]}, indent=2, default=float))
    return summary


def explain_global(model, X: pd.DataFrame, name: str, n: int = 3000) -> list[dict]:
    import shap
    sample = X.sample(min(n, len(X)), random_state=SEED)
    if name == "logistic_regression":
        return []
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=sample.columns).sort_values(ascending=False)
    top = imp.head(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    top[::-1].plot.barh(ax=ax, color="#2f6f4f")
    ax.set_xlabel("mean |SHAP value| (impact on failure risk)")
    ax.set_title("Top drivers of 24 h failure risk")
    fig.tight_layout()
    fig.savefig(REPORTS / "shap_top_features.png", dpi=130)
    plt.close(fig)
    return [{"feature": f, "mean_abs_shap": float(v)} for f, v in top.items()]


def write_predictions(meta: pd.DataFrame, p: np.ndarray, thr: float, db_path: str | None) -> None:
    out = meta[["machine_id", "ts", "label_component"]].copy()
    out["failure_prob_24h"] = p
    out["alert"] = (p >= thr).astype(int)
    con = duckdb.connect(str(db_path or WAREHOUSE))
    con.register("preds", out)
    con.execute("CREATE OR REPLACE TABLE predictions AS SELECT machine_id, ts, failure_prob_24h, alert, "
                "label_component AS actual_component FROM preds")
    con.close()


def log_mlflow(summary: dict, models: dict, best: str, tr: Split, feats: list[str]) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("factorypulse-failure-24h")
    for name in models:
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_param("n_features", len(feats))
            mlflow.log_param("horizon_hours", HORIZON_HOURS)
            mlflow.log_metric("valid_auprc", summary["validation_auprc"][name])
            for k, v in summary["test"].get(name, {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    mlflow.log_metric(f"test_{k}", float(v))
            if name == best:
                mlflow.set_tag("selected", "true")
                _register(mlflow, models[name], tr.X.head(200))
                mlflow.log_artifact(str(ARTIFACTS / "model.joblib"))
                mlflow.log_artifact(str(REPORTS / "metrics.json"))
                if (REPORTS / "shap_top_features.png").exists():
                    mlflow.log_artifact(str(REPORTS / "shap_top_features.png"))


REGISTERED_NAME = "factorypulse-failure-24h"


def _register(mlflow, model, example: pd.DataFrame) -> None:
    """Log the model in MLflow format, register a new version and point the 'champion' alias at it."""
    from mlflow.tracking import MlflowClient
    # native flavours: safe, portable formats (MLflow 3 refuses pickled sklearn wrappers by default)
    if isinstance(model, lgb.LGBMClassifier):
        flavour = mlflow.lightgbm
    elif isinstance(model, xgb.XGBClassifier):
        flavour = mlflow.xgboost
    else:
        flavour = mlflow.sklearn
    kwargs = {"input_example": example.astype(float), "registered_model_name": REGISTERED_NAME}
    try:
        info = flavour.log_model(model, name="model", **kwargs)
    except TypeError:                       # MLflow 2.x uses artifact_path instead of name
        info = flavour.log_model(model, artifact_path="model", **kwargs)
    version = getattr(info, "registered_model_version", None)
    client = MlflowClient()
    if version is None:
        version = max(int(v.version) for v in client.search_model_versions(f"name='{REGISTERED_NAME}'"))
    client.set_registered_model_alias(REGISTERED_NAME, "champion", str(version))
    print(f"registered {REGISTERED_NAME} v{version} as @champion")


if __name__ == "__main__":
    train()
