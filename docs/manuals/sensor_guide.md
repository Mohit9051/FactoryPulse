# Sensor interpretation guide (SNS-01)

| Sensor | Unit | What a sustained change usually means |
|---|---|---|
| volt | volts | high: motor working harder, check comp1 and supply |
| rotate | rpm | low: friction or bearing wear, check comp2 |
| pressure | bar (scaled) | abnormal: hydraulic issue, check comp3 |
| vibration | mm/s (scaled) | high: mounting or imbalance, check comp4 |

Use the 24-hour mean to judge a trend and the 3-hour standard deviation to judge instability.
A single spike is rarely meaningful; a shift that lasts several hours is. SPC control limits are
computed from each machine's own in-control history, not from fleet averages, because machine
models differ.
