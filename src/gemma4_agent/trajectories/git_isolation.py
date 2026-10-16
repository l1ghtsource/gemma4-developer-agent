import re


def check_git_object_isolation(base: str, inventory: str, reachable: str) -> None:
    """Require a complete base object graph without additional stored Git objects."""
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base) is None:
        raise ValueError("Solver Git object isolation requires a complete base object ID")
    objects: dict[str, str] = {}
    for line in inventory.splitlines():
        fields = line.split()
        if (
            len(fields) != 2
            or fields[0] not in {"blob", "tree", "commit", "tag"}
            or re.fullmatch(r"[0-9a-f]{" + str(len(base)) + r"}", fields[1]) is None
            or fields[1] in objects
        ):
            raise ValueError("Solver Git object isolation received a malformed object inventory")
        objects[fields[1]] = fields[0]
    ids = reachable.splitlines()
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(re.fullmatch(r"[0-9a-f]{" + str(len(base)) + r"}", value) is None for value in ids)
    ):
        raise ValueError("Solver Git object isolation received malformed reachable object IDs")
    if {oid for oid, kind in objects.items() if kind == "commit"} != {base}:
        raise ValueError("Solver Git object isolation found missing or additional commit objects")
    if base not in ids or set(objects) != set(ids):
        raise ValueError(
            "Solver Git object isolation found objects outside the complete base graph"
        )
