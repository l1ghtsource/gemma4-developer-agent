import json
from dbt_checkpoint.check_script_has_no_table_name import has_table_name
queries = ["select * from 'your table' join unnest('your nested field')", "select * from {{ ref('t') }} join unnest(t.nested_field)"]
print(json.dumps({q: [has_table_name(q, 'public.sql')[0], sorted(has_table_name(q, 'public.sql')[1])] for q in queries}))
