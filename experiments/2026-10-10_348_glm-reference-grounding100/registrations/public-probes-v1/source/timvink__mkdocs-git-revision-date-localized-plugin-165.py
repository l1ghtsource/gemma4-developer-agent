import json
from mkdocs_git_revision_date_localized_plugin.dates import get_date_formats
results={}
for fmt in ['Year %Y','%c','%x','%X','%Y-%m-%d']:
 try: results[fmt]=get_date_formats(1704067200, locale='en', custom_format=fmt)['custom']
 except Exception as exc: results[fmt]=type(exc).__name__+': '+str(exc)
print(json.dumps(results))
