-- One row per machine every 3 hours with ONLY past information as features,
-- and the label = "does this machine fail within the next 24 hours?".
{% set sensors = ['volt', 'rotate', 'pressure', 'vibration'] %}
{% set comps = ['comp1', 'comp2', 'comp3', 'comp4'] %}
{% set errs = ['error1', 'error2', 'error3', 'error4', 'error5'] %}

with tel as (
    select *,
        row_number() over w as hour_idx
        {% for s in sensors %}
        , avg({{ s }}) over (w rows between 2 preceding and current row)          as {{ s }}_mean_3h
        , stddev_samp({{ s }}) over (w rows between 2 preceding and current row)  as {{ s }}_std_3h
        , avg({{ s }}) over (w rows between 23 preceding and current row)         as {{ s }}_mean_24h
        , stddev_samp({{ s }}) over (w rows between 23 preceding and current row) as {{ s }}_std_24h
        {% endfor %}
    from {{ ref('stg_telemetry') }}
    window w as (partition by machine_id order by ts)
),
err_hour as (
    select machine_id, ts
        {% for e in errs %}, count(*) filter (where error_id = '{{ e }}') as {{ e }}_n{% endfor %}
    from {{ ref('stg_errors') }}
    group by 1, 2
),
err_roll as (
    select t.machine_id, t.ts
        {% for e in errs %}
        , sum(coalesce(eh.{{ e }}_n, 0)) over (partition by t.machine_id order by t.ts
              rows between 23 preceding and current row) as {{ e }}_count_24h
        {% endfor %}
    from {{ ref('stg_telemetry') }} t
    left join err_hour eh using (machine_id, ts)
),
{% for c in comps %}
repl_{{ c }} as (
    select machine_id, ts as repl_ts from {{ ref('stg_maint') }} where component = '{{ c }}'
),
{% endfor %}
failures as (
    select machine_id, ts as fail_ts, component as fail_component from {{ ref('stg_failures') }}
),
base as (
    select tel.*
        {% for e in errs %}, er.{{ e }}_count_24h{% endfor %}
    from tel
    join err_roll er using (machine_id, ts)
    where tel.hour_idx >= 24                       -- need a full 24 h history
      and extract(hour from tel.ts) % {{ var('sample_every_hours', 3) }} = 0
),
{% for c in comps %}
with_{{ c }} as (
    select b.*, date_diff('hour', r.repl_ts, b.ts) as hours_since_{{ c }}
    from {% if loop.first %}base{% else %}with_{{ loop.previtem }}{% endif %} b
    asof left join repl_{{ c }} r
      on b.machine_id = r.machine_id and b.ts >= r.repl_ts
),
{% endfor %}
labelled as (
    select w.*, f.fail_ts as next_failure_ts, f.fail_component as next_failure_component
    from with_comp4 w
    asof left join failures f
      on w.machine_id = f.machine_id and w.ts < f.fail_ts
)
select
    l.machine_id, l.ts,
    m.model, m.age_years
    {% for s in sensors %}
    , l.{{ s }}_mean_3h, l.{{ s }}_std_3h, l.{{ s }}_mean_24h, l.{{ s }}_std_24h
    {% endfor %}
    {% for e in errs %}, l.{{ e }}_count_24h{% endfor %}
    {% for c in comps %}, coalesce(l.hours_since_{{ c }}, 24 * 365) as hours_since_{{ c }}{% endfor %}
    , case when l.next_failure_ts <= l.ts + interval {{ var('horizon_hours', 24) }} hour then 1 else 0 end
          as label_fail_24h
    , case when l.next_failure_ts <= l.ts + interval {{ var('horizon_hours', 24) }} hour
           then l.next_failure_component else 'none' end as label_component
    , l.next_failure_ts
from labelled l
join {{ ref('dim_machine') }} m using (machine_id)
