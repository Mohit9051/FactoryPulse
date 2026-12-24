select cast(d as date) as date_key, year(d) as year, month(d) as month,
       dayofweek(d) as day_of_week, quarter(d) as quarter
from range(timestamp '2014-01-01', timestamp '2016-01-01', interval 1 day) t(d)
