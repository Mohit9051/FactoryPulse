-- singular test: features may only use the past. hours_since_* must never be negative
select * from {{ ref('feature_store') }}
where least(hours_since_comp1, hours_since_comp2, hours_since_comp3, hours_since_comp4) < 0
