"""Dataset metadata and the three policy-graph types.

A ``Schema`` stores each attribute's name, domain size, graph, and whether it
is ordered. ``Threshold`` protects nearby ordered values, ``Partition``
protects values inside named groups, and ``Full`` protects every pair.

The dataclasses are immutable because schemas are used as graph-cache keys.
Partition value order and block boundaries come from the same declaration so
they cannot silently disagree.
"""
import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class Threshold:
    """Values within `theta` of each other are indistinguishable."""

    theta: int

    def edges(self, k):
        return [(i, j) for i in range(k)
                for j in range(i + 1, min(i + self.theta + 1, k))]

    def describe(self):
        return {"kind": "threshold", "theta": self.theta}


@dataclass(frozen=True)
class Full:
    """Complete graph: every pair indistinguishable, standard-DP strength.

    `values` fixes the encoding order for a nominal column.  It is cosmetic as
    far as the graph goes -- a complete graph is order-independent -- but the
    loader still needs a deterministic order.
    """

    values: tuple = ()

    def edges(self, k):
        return [(i, j) for i in range(k) for j in range(i + 1, k)]

    def order(self):
        return list(self.values)

    def describe(self):
        return {"kind": "full"}


@dataclass(frozen=True)
class Partition:
    """Complete inside each block, nothing across it.

    `groups` is a tuple of (block name, values) pairs.  The encoding order is
    the concatenation, which is what makes the blocks contiguous index ranges,
    which is what `blocks()` can then derive.  One declaration, two uses, no way
    to desync them.
    """

    groups: tuple

    def order(self):
        return [v for _, vs in self.groups for v in vs]

    def blocks(self):
        """(lo, hi) index range per block, derived from the group lengths."""
        out, lo = [], 0
        for _, vs in self.groups:
            out.append((lo, lo + len(vs)))
            lo += len(vs)
        return out

    def edges(self, k):
        assert k == sum(len(vs) for _, vs in self.groups), "size vs blocks"
        return [(i, j) for lo, hi in self.blocks()
                for i in range(lo, hi) for j in range(i + 1, hi)]

    def describe(self):
        return {"kind": "partition",
                "blocks": [{"name": n, "values": list(vs)}
                           for n, vs in self.groups]}


def threshold(theta):
    return Threshold(theta)


def full(values=()):
    return Full(tuple(values))


def partition(groups):
    """`partition({"Government": [...], "Private": [...]})`, order preserved."""
    return Partition(tuple((n, tuple(vs)) for n, vs in groups.items()))


# ---- the schema ------------------------------------------------------------

@dataclass(frozen=True)
class Attribute:
    name: str
    size: int
    graph: object                  # Threshold | Partition | Full
    ordinal: bool


@dataclass(frozen=True)
class Schema:
    """One dataset's attributes, in the order the records are encoded.

    Hashable, so it can key a cache.  Immutable, so a cached graph can never be
    invalidated behind the mechanism's back.
    """

    name: str
    attrs: tuple

    @property
    def ndim(self):
        return len(self.attrs)

    @property
    def names(self):
        return [a.name for a in self.attrs]

    @property
    def sizes(self):
        return [a.size for a in self.attrs]

    @property
    def ordinal_axes(self):
        """Axes a range query can be asked of -- the threshold-policy ones."""
        return [i for i, a in enumerate(self.attrs) if a.ordinal]

    def axis_edges(self, a):
        """The policy graph on attribute `a`, as an edge list."""
        return self.attrs[a].graph.edges(self.attrs[a].size)

    def cells(self, S):
        n = 1
        for i in S:
            n *= self.attrs[i].size
        return int(n)

    def one_way(self):
        return [(i,) for i in range(self.ndim)]

    def candidates(self):
        """SELECT's candidate set: every 2-way marginal."""
        return [(i, j) for i in range(self.ndim) for j in range(i + 1, self.ndim)]

    def three_way(self):
        """The scoring workload: every 3-way marginal."""
        return list(itertools.combinations(range(self.ndim), 3))

    def describe(self):
        """JSON-safe description, recorded in sweep.json.

        This is what lets `analyze.py` and `figures.py` stay JSON-only across
        more than one dataset: they read the attribute names, the thetas and
        which axes are ordinal from here rather than holding a literal.
        """
        return {"name": self.name,
                "attrs": [{"name": a.name, "size": a.size,
                           "ordinal": a.ordinal, **a.graph.describe()}
                          for a in self.attrs]}

    def __repr__(self):
        return (f"Schema({self.name}, {self.ndim} attrs, "
                f"{len(self.ordinal_axes)} ordinal)")


if __name__ == "__main__":
    # The blocks a partition derives must equal the hand-written (lo, hi) lists
    # this replaces.  These three literals are the ones being deleted from
    # policy.py; if the derivation disagrees, Delta_2 moves and every number in
    # the spec's reference table is wrong.
    wc = partition({"Government": ["Federal-gov", "State-gov", "Local-gov"],
                    "Private": ["Private"],
                    "SelfEmp": ["Self-emp-not-inc", "Self-emp-inc"],
                    "Unclear": ["Without-pay", "Never-worked", "?"]})
    oc = partition({"Professional": ["Prof-specialty", "Exec-managerial",
                                     "Tech-support"],
                    "AdminSales": ["Adm-clerical", "Sales"],
                    "BlueCollar": ["Craft-repair", "Machine-op-inspct",
                                   "Transport-moving", "Handlers-cleaners",
                                   "Farming-fishing"],
                    "Service": ["Other-service", "Priv-house-serv",
                                "Protective-serv"],
                    "Unclear": ["?", "Armed-Forces"]})
    assert wc.blocks() == [(0, 3), (3, 4), (4, 6), (6, 9)], wc.blocks()
    assert oc.blocks() == [(0, 3), (3, 5), (5, 10), (10, 13), (13, 15)], oc.blocks()
    print("partition blocks match the literals they replace")

    # ...and the edge lists must match the old builders exactly.
    assert Threshold(2).edges(5) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
                                     (2, 4), (3, 4)]
    assert Full().edges(3) == [(0, 1), (0, 2), (1, 2)]
    assert wc.edges(9) == [(0, 1), (0, 2), (1, 2), (4, 5), (6, 7), (6, 8), (7, 8)]
    print("edge lists match")

    s = Schema("toy", (Attribute("a", 4, Threshold(1), True),
                       Attribute("b", 3, Full(("x", "y", "z")), False)))
    assert hash(s) == hash(Schema("toy", s.attrs)), "must hash structurally"
    assert s.cells((0, 1)) == 12 and s.ordinal_axes == [0]
    assert s.candidates() == [(0, 1)] and s.one_way() == [(0,), (1,)]
    print(f"{s} hashes structurally; cells/axes/candidates agree")
