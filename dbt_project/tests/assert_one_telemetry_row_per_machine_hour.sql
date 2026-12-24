-- singular test: the hourly grain must be unique (machine_id, ts)
select machine_id, ts, count(*) as n
from {{ ref('stg_telemetry') }}
group by 1, 2
having count(*) > 1
