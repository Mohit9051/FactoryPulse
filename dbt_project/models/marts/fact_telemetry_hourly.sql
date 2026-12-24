select t.*, cast(t.ts as date) as date_key
from {{ ref('stg_telemetry') }} t
