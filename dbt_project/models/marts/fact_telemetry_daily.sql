-- daily aggregate: small enough for the agent's SQL tool and dashboards
select machine_id, cast(ts as date) as date_key,
       avg(volt) as volt_mean, avg(rotate) as rotate_mean,
       avg(pressure) as pressure_mean, avg(vibration) as vibration_mean,
       max(vibration) as vibration_max, stddev_samp(vibration) as vibration_std
from {{ ref('stg_telemetry') }}
group by 1, 2
