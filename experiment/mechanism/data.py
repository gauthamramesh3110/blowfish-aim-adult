"""Declare and load a CSV dataset with its Blowfish policies.

Dataset files use two declarations: ``ordered`` for a fixed-width numeric
domain with a threshold policy, and ``categorical`` for declared values with a
full policy. This module turns those declarations into integer records and a
``Schema``; it never creates the enormous full joint histogram.

Numeric bin boundaries are public dataset choices rather than values learned
from the input data.
"""
import csv
from dataclasses import dataclass

import numpy as np

from schema import Attribute, Full, Schema, Threshold


# ---- encoders --------------------------------------------------------------

def fixed_width_codes(raw, lower, upper, width):
    """Encode public half-open intervals ``[lower, upper)`` of equal width."""
    if width <= 0 or upper <= lower:
        raise ValueError("fixed-width bounds and width must be positive")
    span = (upper - lower) / width
    if not np.isclose(span, round(span)):
        raise ValueError("fixed-width bounds must contain a whole number of bins")
    values = np.asarray([float(x) for x in raw])
    outside = values[(values < lower) | (values >= upper)]
    if outside.size:
        raise ValueError(
            f"values outside public domain [{lower}, {upper}): "
            f"{outside.min():g}..{outside.max():g}")
    return np.floor((values - lower) / width).astype(np.int64), int(round(span))


def nominal_codes(raw, policy):
    """Encode categories in the order declared by their policy graph."""
    order = policy.order()
    assert order, "a categorical column needs declared values"
    at = {v: i for i, v in enumerate(order)}
    missing = sorted(set(raw) - set(at))
    assert not missing, f"values in the data but not in the spec: {missing}"
    return np.array([at[x] for x in raw]), len(order)


# ---- dataset declarations -------------------------------------------------

@dataclass(frozen=True)
class FieldSpec:
    name: str
    source: str
    policy: object
    bounds: tuple = ()


def ordered(name, *, lower, upper, width, theta, source=None):
    """A public fixed-width numeric domain with a threshold policy."""
    if theta < 1:
        raise ValueError("an ordered policy needs theta >= 1")
    return FieldSpec(name, source or name, Threshold(theta),
                     (lower, upper, width))


def categorical(name, values, source=None):
    """Declared categories protected by a complete policy graph."""
    values = tuple(values)
    if not values or len(values) != len(set(values)):
        raise ValueError("categorical values must be non-empty and unique")
    return FieldSpec(name, source or name, Full(values))


# ---- the loader ------------------------------------------------------------

def load(spec):
    """`(records, Schema)` for a dataset module declaring CSV and COLUMNS.

    `records` is an (n, d) array of integer codes, one column per attribute in
    spec order. The schema carries each declared public domain size.
    """
    with open(spec.CSV) as f:
        rows = list(csv.DictReader(f))
    assert rows, f"{spec.CSV} is empty"

    codes, attrs = [], []
    for col in spec.COLUMNS:
        raw = [r[col.source] for r in rows]
        if isinstance(col.policy, Threshold):
            c, size = fixed_width_codes(raw, *col.bounds)
        else:
            c, size = nominal_codes(raw, col.policy)
        codes.append(np.asarray(c, dtype=np.int64))
        attrs.append(Attribute(col.name, int(size), col.policy, col.bounds))

    recs = np.empty((len(rows), len(attrs)), dtype=np.int64)
    for a, c in enumerate(codes):
        recs[:, a] = c

    sch = Schema(getattr(spec, "NAME", spec.__name__.rsplit(".", 1)[-1]),
                 tuple(attrs))
    check(recs, sch)
    return recs, sch


def check(recs, sch):
    """Every encoded value lies inside its declared public domain."""
    for a, at in enumerate(sch.attrs):
        col = recs[:, a]
        assert col.min() >= 0 and col.max() < at.size, (
            f"{at.name}: codes {col.min()}..{col.max()} outside 0..{at.size-1}")


if __name__ == "__main__":
    from policy_comparison.adult import dataset

    toy, size = fixed_width_codes([0, 4.9, 5, 9.9], 0, 10, 5)
    assert size == 2 and toy.tolist() == [0, 0, 1, 1]
    print("fixed-width boundary encoding agrees")

    recs, sch = load(dataset)
    print(sch, "\n")
    print(f"{'attr':<16}{'size':>6}{'policy':>12}{'ordinal':>9}")
    for at in sch.attrs:
        print(f"{at.name:<16}{at.size:>6}"
              f"{at.policy.describe()['kind']:>12}{str(at.ordinal):>9}")
    print(f"\nrecords {recs.shape}")
    print(f"implied joint {np.prod([float(s) for s in sch.sizes]):.3e} cells "
          f"-- never formed")
    print(f"ordinal axes {sch.ordinal_axes}, "
          f"{len(sch.candidates())} 2-way candidates, "
          f"{len(sch.three_way())} 3-way workload")
