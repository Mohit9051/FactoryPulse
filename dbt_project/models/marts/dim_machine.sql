select machine_id, model, age_years,
       case when age_years >= 15 then 'old' when age_years >= 8 then 'mid' else 'new' end as age_band
from {{ ref('stg_machines') }}
