"""Turn SHAP numbers into sentences a maintenance technician or manager can act on."""
from __future__ import annotations

import re

COMPONENT_NAMES = {"comp1": "drive motor (comp1)", "comp2": "spindle bearing (comp2)",
                   "comp3": "hydraulic pump (comp3)", "comp4": "vibration damper (comp4)"}
SENSOR_NAMES = {"volt": "supply voltage", "rotate": "rotation speed", "pressure": "hydraulic pressure",
                "vibration": "vibration"}
ERROR_NAMES = {"error1": "motor over-current", "error2": "rotation-speed deviation",
               "error3": "pressure out of range", "error4": "vibration high (X)", "error5": "vibration high (Y)"}


def humanize(feature: str, value: float, shap: float) -> str:
    """One plain-English sentence for one SHAP driver."""
    effect = "raises" if shap > 0 else "lowers"
    if m := re.fullmatch(r"hours_since_(comp\d)", feature):
        days = value / 24
        return f"The {COMPONENT_NAMES[m.group(1)]} was last replaced {days:.0f} days ago, which {effect} the risk."
    if m := re.fullmatch(r"(error\d)_count_24h", feature):
        n = int(value)
        what = f"{n} '{ERROR_NAMES[m.group(1)]}' alarm{'s' if n != 1 else ''}" if n else \
            f"no '{ERROR_NAMES[m.group(1)]}' alarms"
        verb = "was" if n == 1 else "were"
        return f"There {verb} {what} in the last 24 hours, which {effect} the risk."
    if m := re.fullmatch(r"(volt|rotate|pressure|vibration)_(mean|std)_(3h|24h)", feature):
        sensor, stat, win = m.groups()
        kind = "average" if stat == "mean" else "variability of"
        return f"The {kind} {SENSOR_NAMES[sensor]} over the last {win} is {value:.1f}, which {effect} the risk."
    if feature == "age_years":
        return f"The machine is {value:.0f} years old, which {effect} the risk."
    if feature.startswith("is_model"):
        return f"Machine model {feature[3:]} ({'yes' if value else 'no'}) {effect} the risk."
    return f"{feature} = {value:.2f} {effect} the risk."


def explain_alert(pred: dict) -> str:
    """Short paragraph for one machine prediction (output of service.predict_machine)."""
    level = ("HIGH - act before the next shift" if pred["alert"]
             else "moderate - watch closely" if pred["failure_prob_24h"] >= 0.2 else "low")
    lines = [f"Machine {pred['machine_id']} at {pred['as_of']}: risk of failure within 24 h is "
             f"{pred['failure_prob_24h']:.0%} ({level}). Most likely part: "
             f"{COMPONENT_NAMES.get(pred['likely_component'], pred['likely_component'])}."]
    lines += [f"- {humanize(d['feature'], d['value'], d['shap'])}" for d in pred["top_drivers"][:3]]
    return "\n".join(lines)


def global_summary(top: list[dict]) -> str:
    """Markdown summary of the model's global SHAP importance for non-specialists."""
    groups: dict[str, float] = {"component age (time since last replacement)": 0.0, "recent error alarms": 0.0,
                                "sensor readings": 0.0, "machine model and age": 0.0}
    for t in top:
        f, v = t["feature"], t["mean_abs_shap"]
        key = ("component age (time since last replacement)" if f.startswith("hours_since")
               else "recent error alarms" if f.startswith("error")
               else "sensor readings" if f.split("_")[0] in SENSOR_NAMES else "machine model and age")
        groups[key] += v
    total = sum(groups.values()) or 1.0
    ranked = sorted(groups.items(), key=lambda kv: -kv[1])
    out = ["# What drives the failure-risk model (plain-language summary)", "",
           "Share of the model's decision weight among the top 15 features (mean |SHAP|):", ""]
    out += [f"- **{k}**: {v / total:.0%}" for k, v in ranked if v > 0]
    out += ["", "## What this means for the maintenance team",
            "- **Parts that have gone a long time without replacement are the strongest warning sign.** "
            "Keeping the 15-day inspection policy (PM-01) matters.",
            "- **Error alarms in the last 24 hours are an early signal.** Repeated alarms of the same type "
            "should trigger an inspection even before the model alerts.",
            "- **Sensor drift (24 h averages of voltage, rotation, pressure and vibration) adds the rest.** "
            "Single spikes matter far less than sustained shifts.",
            "", "## Top individual drivers"]
    out += [f"{i}. `{t['feature']}`" for i, t in enumerate(top[:8], 1)]
    out += ["", "_SHAP shows association inside the model, not physical cause. Confirm with inspection._"]
    return "\n".join(out)
