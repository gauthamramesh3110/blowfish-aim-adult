"""Encode a study CSV into integer records and a data-only domain."""
import csv
import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Domain:
    """Names, encoded sizes, and public fixed-width bin declarations."""

    name: str
    names: tuple
    sizes: tuple
    bins: tuple = ()

    def __post_init__(self):
        if len(self.names) != len(self.sizes) or len(set(self.names)) != len(self.names):
            raise ValueError("domain names must be unique and align with sizes")
        if not self.bins:
            object.__setattr__(self, "bins", (None,) * len(self.names))
        if len(self.bins) != len(self.names) or any(size < 1 for size in self.sizes):
            raise ValueError("bins must align and every domain must be non-empty")

    def size(self, attribute):
        try:
            return self.sizes[self.names.index(attribute)]
        except ValueError:
            matches = [i for i, name in enumerate(self.names)
                       if name.casefold() == attribute.casefold()]
            if len(matches) == 1:
                return self.sizes[matches[0]]
            raise ValueError(f"unknown attribute {attribute!r}; choose from {list(self.names)}")

    def canonical(self, attribute):
        """Return the canonical spelling of an attribute name."""
        if attribute in self.names:
            return attribute
        matches = [name for name in self.names if name.casefold() == attribute.casefold()]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"unknown attribute {attribute!r}; choose from {list(self.names)}")

    def bin(self, attribute):
        return self.bins[self.names.index(self.canonical(attribute))]

    def shape(self, clique):
        return tuple(self.size(attribute) for attribute in clique)

    def cells(self, clique):
        return int(np.prod(self.shape(clique)))

    @property
    def ordered(self):
        return tuple(name for name, bins in zip(self.names, self.bins) if bins is not None)

    def one_way(self):
        return [(name,) for name in self.names]

    def two_way(self):
        return list(itertools.combinations(self.names, 2))

    def three_way(self):
        return list(itertools.combinations(self.names, 3))

    def __repr__(self):
        return f"Domain({self.name}, {len(self.names)} attrs, {len(self.ordered)} ordered)"


def fixed_width(raw, lower, upper, width):
    """Encode public half-open intervals ``[lower, upper)`` of equal width."""
    if width <= 0 or upper <= lower or (upper - lower) % width:
        raise ValueError("bin bounds must contain a positive whole number of bins")
    values = np.asarray(raw, dtype=float)
    outside = values[(values < lower) | (values >= upper)]
    if outside.size:
        raise ValueError(
            f"values outside public domain [{lower}, {upper}): "
            f"{outside.min():g}..{outside.max():g}")
    return np.floor((values - lower) / width).astype(np.int64), (
        upper - lower) // width


def categorical(raw):
    """Assign deterministic integer codes; category order has no policy role."""
    values, codes = np.unique(np.asarray(raw, dtype=str), return_inverse=True)
    return codes.astype(np.int64), len(values)


def encode(spec):
    """Return integer records and a ``Domain`` from an encoding declaration."""
    with open(spec.CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        source_names = reader.fieldnames or []
    if not rows:
        raise ValueError(f"{spec.CSV} is empty")

    drop = set(getattr(spec, "DROP", ()))
    bins = dict(getattr(spec, "BINS", {}))
    names = tuple(name for name in source_names if name not in drop)
    unknown = (drop | set(bins)) - set(source_names)
    if unknown:
        raise ValueError(f"unknown CSV columns in encoding: {sorted(unknown)}")

    columns, sizes, bin_specs = [], [], []
    for name in names:
        raw = [row[name] for row in rows]
        if name in bins:
            codes, size = fixed_width(raw, *bins[name])
            bin_spec = tuple(bins[name])
        else:
            codes, size = categorical(raw)
            bin_spec = None
        columns.append(codes)
        sizes.append(int(size))
        bin_specs.append(bin_spec)

    records = np.column_stack(columns).astype(np.int64, copy=False)
    domain = Domain(spec.NAME, names, tuple(sizes), tuple(bin_specs))
    check(records, domain)
    return records, domain


def check(records, domain):
    if records.shape[1] != len(domain.names):
        raise ValueError("record columns do not match the encoded domain")
    for axis, (name, size) in enumerate(zip(domain.names, domain.sizes)):
        values = records[:, axis]
        if values.min() < 0 or values.max() >= size:
            raise ValueError(
                f"{name}: codes {values.min()}..{values.max()} outside 0..{size-1}")
