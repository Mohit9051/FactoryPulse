-- one row per machine per hour, typed and renamed
select
    cast(datetime as timestamp)  as ts,
    cast(machineID as integer)   as machine_id,
    cast(volt as double)         as volt,
    cast(rotate as double)       as rotate,
    cast(pressure as double)     as pressure,
    cast(vibration as double)    as vibration
from {{ source('raw', 'telemetry') }}
