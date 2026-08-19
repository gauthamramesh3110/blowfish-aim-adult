"""Read a sweep file.  JSON only -- no import from `mechanism/`, no jax.

`analyze.py` and `figures.py` both need the rows *and* the list of ordinal axes
with their thetas.  That list used to be a literal here, which could not survive
a second dataset, so `run.py` now records the schema alongside the rows and this
reads it back.

Two shapes are accepted:

    {"schema": {...}, "rows": [...]}    written by run.py
    [ ... ]                             pre-schema sweeps in results/archive/

For the older shape the axes are recovered from whichever keys the rows' `range`
blocks carry, and labelled by index -- enough to plot, without inventing
attribute names or thetas that the file does not record.
"""
import json

import numpy as np

# Bands in units of the axis's own theta.  `(theta, 2*theta]` is the first band
# the transform is expected to win, because an interval wider than theta spans
# more than one protected step.  Living here rather than in `metrics` keeps the
# analysis side free of jax: bucketing is something done to a stored curve, not
# something measured.
REL_BANDS = [("<=t/2", 0.0, 0.5), ("t/2-t", 0.5, 1.0), ("t-2t", 1.0, 2.0),
             ("2t-4t", 2.0, 4.0), (">4t", 4.0, float("inf"))]


def curve(row):
    """A row's stored width -> error mapping, with integer keys."""
    return {int(w): e for w, e in row["width"].items()}


def bucket_relative(c, theta):
    """A width curve -> mean error per theta-relative band."""
    out = {}
    for name, lo, hi in REL_BANDS:
        vals = [e for wd, e in c.items() if lo < wd / theta <= hi]
        if vals:
            out[name] = float(np.mean(vals))
    return out


def bucket_absolute(c, bands):
    """A width curve -> mean error per absolute width band."""
    out = {}
    for name, lo, hi in bands:
        vals = [e for wd, e in c.items() if lo <= wd <= hi]
        if vals:
            out[name] = float(np.mean(vals))
    return out


def load(path):
    """`(rows, ord_axes)` where ord_axes maps axis key -> (name, theta)."""
    blob = json.load(open(path))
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
