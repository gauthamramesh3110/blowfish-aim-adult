"""What the mechanism needs to know about a dataset, and nothing else.

A `Schema` is the attribute list -- names, domain sizes, the Blowfish graph on
each axis, and whether the axis is ordered.  It is the only thing `policy`,
`pgm`, `aim` and the scoring need in order to run; none of them knows what a CSV
is, and adding a dataset means writing a spec, not editing them.

Everything here is a **frozen dataclass**, for one concrete reason: `policy` and
`pgm` cache built graphs, and those caches have to be keyed by the schema as
well as the marginal.  Two schemas in one process would otherwise share a cache
entry and silently hand back the wrong graph -- the sort of bug that produces
plausible numbers.  Frozen dataclasses over tuples hash structurally, so
`(schema, S, bounded)` is a safe key.

The three graph kinds are not interchangeable, and which one an attribute gets
is decided by the attribute:

  Threshold   the axis is ordered and "nearby" means something, so protection
              can degrade with distance.  The only kind that relaxes anything,
              and the only one a range query can exploit.
  Partition   unordered, but with a coarsening that is safe to disclose.  The
              block is published exactly (spec 10); the detail inside is not.
  Full        unordered with no safe coarsening, or small enough that any
              coarsening is the whole domain.  Complete graph, standard-DP
              strength: nothing relaxed, nothing given up.

**A partition is declared as named groups, not as index ranges.**  The block
boundaries and the value ordering are both derived from the same groups, so they
cannot disagree.  They used to be two separate literals -- a value list in
`data` and a `(lo, hi)` list in `policy` -- and reordering one would have
changed Delta_2 with nothing to catch it.
"""
import dataclasses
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


def with_theta(sch, axis, theta):
    """A copy of `sch` with one threshold axis re-parameterised.

    For sweeping theta: the encoding does not depend on it -- theta changes the
    graph, not the codes -- so the data is loaded once and the schema varied
    afterwards.  The copy is a distinct `Schema`, so it hashes differently and
    gets its own cache entries, which is exactly what stops one theta's graphs
    being handed to another.
    """
    at = sch.attrs[axis]
    assert isinstance(at.graph, Threshold), (
        f"{at.name} carries {type(at.graph).__name__}, not a threshold graph")
    attrs = list(sch.attrs)
    attrs[axis] = dataclasses.replace(at, graph=Threshold(theta))
    return dataclasses.replace(
        sch, name=f"{sch.name}-{at.name}{theta}", attrs=tuple(attrs))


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
    t = with_theta(s, 0, 3)
    assert t.attrs[0].graph.theta == 3 and s.attrs[0].graph.theta == 1
    assert t.attrs[1] == s.attrs[1] and hash(t) != hash(s)
    assert len(t.axis_edges(0)) > len(s.axis_edges(0))
    print(f"with_theta: {s.name} theta=1 -> {t.name} theta=3, "
          f"{len(s.axis_edges(0))} -> {len(t.axis_edges(0))} edges, "
          f"other axes untouched")
    assert hash(s) == hash(Schema("toy", s.attrs)), "must hash structurally"
    assert s.cells((0, 1)) == 12 and s.ordinal_axes == [0]
    assert s.candidates() == [(0, 1)] and s.one_way() == [(0,), (1,)]
    print(f"{s} hashes structurally; cells/axes/candidates agree")
