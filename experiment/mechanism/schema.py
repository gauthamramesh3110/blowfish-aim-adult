"""The encoded data domain used by AIM and Private-PGM."""
import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    """Names, encoded sizes, and which axes have an interval interpretation."""

    name: str
    names: tuple
    sizes: tuple
    bins: tuple = ()                 # (lower, upper, width), or None per axis

    def __post_init__(self):
        if len(self.names) != len(self.sizes):
            raise ValueError("domain names and sizes must have equal length")
        if len(set(self.names)) != len(self.names):
            raise ValueError("domain attribute names must be unique")
        if not self.bins:
            object.__setattr__(self, "bins", (None,) * len(self.names))
        if len(self.bins) != len(self.names):
            raise ValueError("domain bins must align with attribute names")
        if any(size < 1 for size in self.sizes):
            raise ValueError("every encoded domain must be non-empty")

    @property
    def ndim(self):
        return len(self.names)

    @property
    def ordinal_axes(self):
        return [axis for axis, spec in enumerate(self.bins) if spec is not None]

    def axis(self, name):
        if name in self.names:
            return self.names.index(name)
        matches = [axis for axis, candidate in enumerate(self.names)
                   if candidate.casefold() == name.casefold()]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(
            f"unknown attribute {name!r}; choose from {list(self.names)}")

    def cells(self, S):
        n = 1
        for axis in S:
            n *= self.sizes[axis]
        return int(n)

    def one_way(self):
        return [(axis,) for axis in range(self.ndim)]

    def candidates(self):
        return list(itertools.combinations(range(self.ndim), 2))

    def three_way(self):
        return list(itertools.combinations(range(self.ndim), 3))

    def __repr__(self):
        return (f"Domain({self.name}, {self.ndim} attrs, "
                f"{len(self.ordinal_axes)} ordered)")


if __name__ == "__main__":
    dom = Domain("toy", ("a", "b"), (4, 3), ((0, 8, 2), None))
    assert hash(dom) == hash(Domain("toy", dom.names, dom.sizes, dom.bins))
    assert dom.axis("b") == 1 and dom.ordinal_axes == [0]
    assert dom.cells((0, 1)) == 12
    assert dom.one_way() == [(0,), (1,)] and dom.candidates() == [(0, 1)]
    print(f"{dom} hashes structurally; cells/axes/candidates agree")
