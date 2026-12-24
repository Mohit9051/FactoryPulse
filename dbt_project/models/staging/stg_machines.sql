select cast(machineID as integer) as machine_id, model, cast(age as integer) as age_years
from {{ source('raw', 'machines') }}
