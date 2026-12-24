select e.*, cast(e.ts as date) as date_key from {{ ref('stg_errors') }} e
