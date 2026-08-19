"""Load a declared CSV dataset and encode every value as an integer.

Dataset-specific choices live in ``datasets/``. This module supplies rank,
quantile-bin, zero-aware-bin, and categorical encoders and returns
``(records, Schema)``. It never creates the enormous full joint histogram.

The encoders learn ranks and bin boundaries from the input data. That is
acceptable for this experiment but is a documented disclosure limitation for
a real deployment.
"""
import csv
from dataclasses import dataclass

import numpy as np

from schema import Attribute, Partition, Schema


# ---- encoders --------------------------------------------------------------
# Each returns (codes, size).  The numeric helpers are kept separate from the
# spec objects so they can be tested and reasoned about on their own.

def rank_codes(v):
    """Rank among observed values.  Gap-free by construction."""
    order = {u: i for i, u in enumerate(sorted(set(v.tolist())))}
    return np.array([order[x] for x in v.tolist()]), len(order)


def quantile_codes(v, k):
    """k equal-count bins.  Ties merge, so k is an upper bound."""
    edges = np.unique(np.quantile(v, np.linspace(0.0, 1.0, k + 1)[1:-1]))
    return np.searchsorted(edges, v, side="right"), len(edges) + 1


def zero_inflated_codes(v, k):
    """Bin 0 is the zero mass; the rest are k equal-count bins of the remainder."""
    nz = v > 0
    sub, m = quantile_codes(v[nz], k)
    codes = np.zeros(len(v), dtype=np.int64)
    codes[nz] = 1 + sub
    return codes, 1 + m


@dataclass(frozen=True)
class Rank:
    def encode(self, raw, graph):
        return rank_codes(np.asarray([float(x) for x in raw]))


@dataclass(frozen=True)
class Bins:
    k: int

    def encode(self, raw, graph):
        return quantile_codes(np.asarray([float(x) for x in raw]), self.k)


@dataclass(frozen=True)
class ZeroBins:
    k: int

    def encode(self, raw, graph):
        return zero_inflated_codes(np.asarray([float(x) for x in raw]), self.k)


@dataclass(frozen=True)
class Nominal:
    """Index into the value order the attribute's own graph declares.

    The order comes from the graph rather than from a separate list, so a
    partition's blocks and its encoding can never disagree.
    """

    def encode(self, raw, graph):
        order = graph.order()
        assert order, "a nominal column needs values: full([...]) or partition({...})"
        at = {v: i for i, v in enumerate(order)}
        missing = sorted(set(raw) - set(at))
        assert not missing, f"values in the data but not in the spec: {missing}"
        return np.array([at[x] for x in raw]), len(order)


def rank():
    return Rank()


def bins(k):
    return Bins(k)


def zero_bins(k):
    return ZeroBins(k)


# ---- column specs ----------------------------------------------------------

@dataclass(frozen=True)
class Column:
    name: str
    encode: object
    graph: object
    ordinal: bool
    source: str


def ordinal(name, encode, graph, source=None):
    """An ordered attribute: range queries can be asked of it."""
    return Column(name, encode, graph, True, source or name)


def nominal(name, graph, source=None):
    """An unordered attribute: no interval on it would mean anything."""
    return Column(name, Nominal(), graph, False, source or name)


# ---- the loader ------------------------------------------------------------

def load(spec):
    """`(records, Schema)` for a dataset module declaring CSV and COLUMNS.

    `records` is an (n, d) array of integer codes, one column per attribute in
    spec order.  The schema carries the sizes the encoders actually achieved.
    """
    rows = list(csv.DictReader(open(spec.CSV)))
    assert rows, f"{spec.CSV} is empty"

    codes, attrs = [], []
    for col in spec.COLUMNS:
        raw = [r[col.source] for r in rows]
        c, size = col.encode.encode(raw, col.graph)
        codes.append(np.asarray(c, dtype=np.int64))
        attrs.append(Attribute(col.name, int(size), col.graph, col.ordinal))

    recs = np.empty((len(rows), len(attrs)), dtype=np.int64)
    for a, c in enumerate(codes):
        recs[:, a] = c

    sch = Schema(getattr(spec, "NAME", spec.__name__.rsplit(".", 1)[-1]),
                 tuple(attrs))
    check(recs, sch)
    return recs, sch


def check(recs, sch):
    """Every code inside its domain, and every domain value used.

    An unused value is not cosmetic: it leaves an isolated vertex in the policy
    graph and a structurally empty cell in every marginal that touches the axis.
    For a partition it would also mean a block smaller than declared, which
    moves Delta_2.
    """
    for a, at in enumerate(sch.attrs):
        col = recs[:, a]
        assert col.min() >= 0 and col.max() < at.size, (
            f"{at.name}: codes {col.min()}..{col.max()} outside 0..{at.size-1}")
        obs = len(np.unique(col))
        assert obs == at.size, (
            f"{at.name}: {obs} values observed, {at.size} in the domain")
        if isinstance(at.graph, Partition):
            assert at.graph.blocks()[-1][1] == at.size, (
                f"{at.name}: partition blocks do not cover the domain")


if __name__ == "__main__":
    from datasets import adult

    recs, sch = load(adult)
    print(sch, "\n")
    print(f"{'attr':<16}{'size':>6}{'graph':>12}{'ordinal':>9}")
    for at in sch.attrs:
        print(f"{at.name:<16}{at.size:>6}"
              f"{at.graph.describe()['kind']:>12}{str(at.ordinal):>9}")
    print(f"\nrecords {recs.shape}")
    print(f"implied joint {np.prod([float(s) for s in sch.sizes]):.3e} cells "
          f"-- never formed")
    print(f"ordinal axes {sch.ordinal_axes}, "
          f"{len(sch.candidates())} 2-way candidates, "
          f"{len(sch.three_way())} 3-way workload")
