"""Read the one canonical, human-readable sweep format."""
import json


def load(path, study=None):
    with open(path, encoding="utf-8") as file:
        result = json.load(file)
    if study is not None and result.get("study") != study:
        raise ValueError(f"expected {study!r} result: {path}")
    if "runs" not in result or "domain" not in result:
        raise ValueError(f"not a canonical sweep result: {path}")
    return result


def value(row, path):
    if path == ["distinct"]:
        return len({tuple(clique) for clique in row["selected"]})
    current = row
    for key in path:
        if key not in current:
            return None
        current = current[key]
    return current


def theta(value):
    return "?" if value is None else value
