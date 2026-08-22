"""Encode a study CSV into integer records and a data-only domain.

Categorical values are discovered from these public benchmark files. A real
deployment must supply an equally public category universe.
"""
import csv

import numpy as np

from schema import Domain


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
    if records.shape[1] != domain.ndim:
        raise ValueError("record columns do not match the encoded domain")
    for axis, (name, size) in enumerate(zip(domain.names, domain.sizes)):
        values = records[:, axis]
        if values.min() < 0 or values.max() >= size:
            raise ValueError(
                f"{name}: codes {values.min()}..{values.max()} outside 0..{size-1}")


if __name__ == "__main__":
    from policy_comparison.adult import encoding

    toy, size = fixed_width([0, 4.9, 5, 9.9], 0, 10, 5)
    assert size == 2 and toy.tolist() == [0, 0, 1, 1]
    print("fixed-width boundary encoding agrees")

    records, domain = encode(encoding)
    print(domain)
    for name, size, bins in zip(domain.names, domain.sizes, domain.bins):
        kind = f"width {bins[2]:g}" if bins else "categorical"
        print(f"  {name:<22} {size:>3}  {kind}")
    print(f"records {records.shape}; implied joint "
          f"{np.prod([float(size) for size in domain.sizes]):.3e} cells")
