import json
from camelot.utils import bbox_from_str
print(json.dumps({'issue_region': bbox_from_str('49,217,568,403')}))
