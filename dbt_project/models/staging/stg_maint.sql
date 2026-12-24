-- maintenance = component replacements (scheduled or after a failure)
select cast(datetime as timestamp) as ts, cast(machineID as integer) as machine_id, comp as component
from {{ source('raw', 'maint') }}
