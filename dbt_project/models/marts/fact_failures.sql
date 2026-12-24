select f.*, cast(f.ts as date) as date_key from {{ ref('stg_failures') }} f
