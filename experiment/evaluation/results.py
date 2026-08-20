"""Read a sweep file.  JSON only -- no import from `mechanism/`, no jax.

`analyze.py` and `figures.py` both need the rows *and* the list of ordinal axes
with their thetas.  That list used to be a literal here, which could not survive
a second dataset, so `run.py` now records the schema alongside the rows and this
reads it back.

Two shapes are accepted:

    {"schema": {...}, "rows": [...]}    written by run.py
    [ ... ]                             legacy pre-schema sweeps

For the older shape the axes are recovered from whichever keys the rows' `range`
blocks carry, and labelled by index -- enough to plot, without inventing
attribute names or thetas that the file does not record.
"""
import json


def load(path):
    """`(rows, ord_axes)` where ord_axes maps axis key -> (name, theta)."""
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    if isinstance(blob, list):
        return blob, _infer(blob)

    rows, sch = blob["rows"], blob["schema"]
    ordinals = {}
    for i, a in enumerate(sch["attrs"]):
        if a.get("ordinal"):
            ordinals[str(i)] = (a["name"], a.get("theta"))
    return rows, ordinals


def _infer(rows):
    """Axes a pre-schema file mentions, in index order, names unknown."""
    keys = sorted({k for r in rows for k in r.get("range", {})}, key=int)
    return {k: (f"axis {k}", None) for k in keys}


def theta(t):
    """Theta for a label, or a placeholder when the file does not record it."""
    return "?" if t is None else t
