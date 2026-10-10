import hashlib,json
from pathlib import Path
p=Path('.runtime/diagnostics/teacher-factory/20261011/probe-inputs')
scripts={
'python-validators__validators-411': '''import json, validators
addresses = ["stephen @example.com", "step;hen@example.com", "é;hen@example.com", "\\u00a0@example.com", "valid@example.com"]
print(json.dumps({value: bool(validators.email(value)) for value in addresses}, ensure_ascii=False))
''',
'dbt-checkpoint__dbt-checkpoint-354': '''import json
from dbt_checkpoint.check_script_has_no_table_name import has_table_name
queries = ["select * from 'your table' join unnest('your nested field')", "select * from {{ ref('t') }} join unnest(t.nested_field)"]
print(json.dumps({q: [has_table_name(q, 'public.sql')[0], sorted(has_table_name(q, 'public.sql')[1])] for q in queries}))
''',
'timvink__mkdocs-git-revision-date-localized-plugin-165': '''import json
from mkdocs_git_revision_date_localized_plugin.dates import get_date_formats
results={}
for fmt in ['Year %Y','%c','%x','%X','%Y-%m-%d']:
 try: results[fmt]=get_date_formats(1704067200, locale='en', custom_format=fmt)['custom']
 except Exception as exc: results[fmt]=type(exc).__name__+': '+str(exc)
print(json.dumps(results))
''',
'stephenhillier__starlette_exporter-89': '''import json, re
from starlette_exporter.middleware import PrometheusMiddleware
middleware=PrometheusMiddleware(None, skip_paths=['/a.b'])
print(json.dumps({path: any(bool(p.fullmatch(path)) if isinstance(p,re.Pattern) else p==path for p in middleware.skip_paths) for path in ['/a.b','/axb']}))
''',
'camelot-dev__camelot-789': '''import json
from camelot.utils import bbox_from_str
print(json.dumps({'issue_region': bbox_from_str('49,217,568,403')}))
'''
}
for iid,script in scripts.items(): (p/(iid+'.py')).write_text(script)
(p/'items.json').write_text(json.dumps(list(scripts)))
