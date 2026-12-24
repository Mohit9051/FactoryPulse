select cast(datetime as timestamp) as ts, cast(machineID as integer) as machine_id, failure as component
from {{ source('raw', 'failures') }}
