import json, re
from starlette_exporter.middleware import PrometheusMiddleware
middleware=PrometheusMiddleware(None, skip_paths=['/a.b'])
print(json.dumps({path: any(bool(p.fullmatch(path)) if isinstance(p,re.Pattern) else p==path for p in middleware.skip_paths) for path in ['/a.b','/axb']}))
