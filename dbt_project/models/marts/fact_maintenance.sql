-- is_failure_repair = 1 when the replacement happened because the component failed
select m.ts, m.machine_id, m.component, cast(m.ts as date) as date_key,
       case when f.machine_id is not null then 1 else 0 end as is_failure_repair
from {{ ref('stg_maint') }} m
left join {{ ref('stg_failures') }} f
  on m.machine_id = f.machine_id and m.ts = f.ts and m.component = f.component
