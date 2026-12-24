# What drives the failure-risk model (plain-language summary)

Share of the model's decision weight among the top 15 features (mean |SHAP|):

- **component age (time since last replacement)**: 58%
- **recent error alarms**: 23%
- **sensor readings**: 20%

## What this means for the maintenance team
- **Parts that have gone a long time without replacement are the strongest warning sign.** Keeping the 15-day inspection policy (PM-01) matters.
- **Error alarms in the last 24 hours are an early signal.** Repeated alarms of the same type should trigger an inspection even before the model alerts.
- **Sensor drift (24 h averages of voltage, rotation, pressure and vibration) adds the rest.** Single spikes matter far less than sustained shifts.

## Top individual drivers
1. `hours_since_comp4`
2. `hours_since_comp2`
3. `hours_since_comp1`
4. `hours_since_comp3`
5. `volt_mean_24h`
6. `error2_count_24h`
7. `error1_count_24h`
8. `error3_count_24h`

_SHAP shows association inside the model, not physical cause. Confirm with inspection._