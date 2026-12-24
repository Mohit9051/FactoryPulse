"""Robustness experiments - the questions a sceptical reviewer will ask.

1. Feature-group ablation: is the score driven by one shortcut feature group?
2. Unseen machines: does the model generalise to machines it never trained on?
3. Earlier warning: how much skill is left when we must warn 24-48 h ahead instead of 0-24 h?
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import GAP_HOURS, REPORTS, TRAIN_END, VALID_END
from .train import feature_columns, load_features

SEED = 42


def _fit_score(Xtr, ytr, Xte, yte) -> float:
    pos_w = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           scale_pos_weight=pos_w, random_state=SEED, verbose=-1)
    m.fit(Xtr, ytr)
    return float(average_precision_score(yte, m.predict_proba(Xte)[:, 1]))


def run() -> dict:
    df = load_features()
    feats = feature_columns(df)
    gap = pd.Timedelta(hours=GAP_HOURS)
    tr = df[df.ts <= pd.Timestamp(TRAIN_END) - gap]
    te = df[df.ts > pd.Timestamp(VALID_END)]
    groups = {
        "sensors_only": [c for c in feats if any(c.startswith(s) for s in ("volt", "rotate", "pressure", "vibration"))],
        "error_codes_only": [c for c in feats if c.startswith("error")],
        "component_age_only": [c for c in feats if c.startswith("hours_since")],
        "machine_info_only": ["age_years", "is_model1", "is_model2", "is_model3", "is_model4"],
    }
    groups["all_except_component_age"] = [c for c in feats if c not in groups["component_age_only"]]
    groups["all_features"] = feats
    out: dict[str, dict] = {"prior_no_skill_auprc": float(te.label_fail_24h.mean())}

    out["ablation_auprc"] = {g: _fit_score(tr[c], tr.label_fail_24h, te[c], te.label_fail_24h)
                             for g, c in groups.items()}

    # Unseen machines: train on 80 machines, test on the other 20 (same test months)
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(df.machine_id.unique(), size=20, replace=False).tolist())
    tr_m, te_m = tr[~tr.machine_id.isin(held)], te[te.machine_id.isin(held)]
    out["unseen_machines_auprc"] = _fit_score(tr_m[feats], tr_m.label_fail_24h, te_m[feats], te_m.label_fail_24h)
    out["unseen_machines_prior"] = float(te_m.label_fail_24h.mean())

    # Earlier warning: label = failure 24-48 h ahead (rows already inside 0-24 h are removed)
    def early_label(d: pd.DataFrame) -> pd.DataFrame:
        lead = (pd.to_datetime(d.next_failure_ts) - d.ts).dt.total_seconds() / 3600
        d = d[~(lead <= 24)].copy()
        lead = (pd.to_datetime(d.next_failure_ts) - d.ts).dt.total_seconds() / 3600
        d["y_early"] = ((lead > 24) & (lead <= 48)).astype(int)
        return d
    tr_e, te_e = early_label(tr), early_label(te)
    out["early_warning_24_48h_auprc"] = _fit_score(tr_e[feats], tr_e.y_early, te_e[feats], te_e.y_early)
    out["early_warning_24_48h_prior"] = float(te_e.y_early.mean())

    (REPORTS / "experiments.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
