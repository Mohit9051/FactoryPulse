select cast(datetime as timestamp) as ts, cast(machineID as integer) as machine_id, errorID as error_id
from {{ source('raw', 'errors') }}
