"""The schema produced by a dataset declaration.

A ``Schema`` stores each attribute's name, domain size, and policy. A
``Threshold`` protects nearby ordered values and ``Full`` protects every pair.

The dataclasses are immutable because schemas are used as graph-cache keys.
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
        return {"kind": "full", "values": list(self.values)}


def threshold(theta):
    return Threshold(theta)


# ---- the schema ------------------------------------------------------------

@dataclass(frozen=True)
class Attribute:
    name: str
    size: int
    policy: object                  # Threshold | Full
    encoding: tuple = ()            # (lower, upper, width) for ordered fields

    @property
    def ordinal(self):
        """Whether interval queries are meaningful for this attribute."""
        return isinstance(self.policy, Threshold)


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
        return self.attrs[a].policy.edges(self.attrs[a].size)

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
        attrs = []
        for a in self.attrs:
            item = {"name": a.name, "size": a.size, "ordinal": a.ordinal,
                    **a.policy.describe()}
            if a.encoding:
                lower, upper, width = a.encoding
                item["encoding"] = {"kind": "fixed-width", "lower": lower,
                                    "upper": upper, "width": width}
            attrs.append(item)
        return {"name": self.name, "attrs": attrs}

    def __repr__(self):
        return (f"Schema({self.name}, {self.ndim} attrs, "
                f"{len(self.ordinal_axes)} ordinal)")


if __name__ == "__main__":
    assert Threshold(2).edges(5) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
                                     (2, 4), (3, 4)]
    assert Full().edges(3) == [(0, 1), (0, 2), (1, 2)]
    print("threshold and full edge lists match")

    s = Schema("toy", (Attribute("a", 4, Threshold(1)),
                       Attribute("b", 3, Full(("x", "y", "z")))))
    assert hash(s) == hash(Schema("toy", s.attrs)), "must hash structurally"
    assert s.cells((0, 1)) == 12 and s.ordinal_axes == [0]
    assert s.candidates() == [(0, 1)] and s.one_way() == [(0,), (1,)]
    print(f"{s} hashes structurally; cells/axes/candidates agree")
