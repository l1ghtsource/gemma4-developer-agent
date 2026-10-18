import ast

UNKNOWN = object()


def static_value(node: ast.expr, values: dict[str, object]) -> object:
    if isinstance(node, ast.Name):
        return values.get(node.id, UNKNOWN)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [static_value(child, values) for child in node.elts]
        return UNKNOWN if any(item is UNKNOWN for item in items) else items
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values, strict=True):
            item = static_value(value, values)
            if key is None:
                if not isinstance(item, dict):
                    return UNKNOWN
                result.update(item)
            else:
                name = static_value(key, values)
                if not isinstance(name, str):
                    return UNKNOWN
                result[name] = item
        return result
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = static_value(node.left, values), static_value(node.right, values)
        if isinstance(left, str) and isinstance(right, str):
            return left + right if len(left) + len(right) <= 1024 * 1024 else UNKNOWN
        if isinstance(left, list) and isinstance(right, list):
            return left + right if len(left) + len(right) <= 10000 else UNKNOWN
    return UNKNOWN


def setup_keywords(text: str) -> list[dict[str, object]]:
    tree = ast.parse(text.lstrip("\ufeff"))
    values: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = static_value(node.value, values)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
                elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    mapping = values.get(target.value.id)
                    key = static_value(target.slice, values)
                    if isinstance(mapping, dict) and isinstance(key, str):
                        mapping[key] = value
    result = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        if name != "setup":
            continue
        keywords = {}
        for keyword in node.keywords:
            value = static_value(keyword.value, values)
            if keyword.arg is None:
                if isinstance(value, dict):
                    keywords.update(value)
            else:
                keywords[keyword.arg] = value
        result.append(keywords)
    return result
