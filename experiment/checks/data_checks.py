"""Encoding and named-domain regression checks."""
import numpy as np

from experiment.mechanism.data import Domain, encode, fixed_width
from experiment.studies.policy_comparison.adult import encoding


def main():
    toy, size = fixed_width([0, 4.9, 5, 9.9], 0, 10, 5)
    assert size == 2 and toy.tolist() == [0, 0, 1, 1]

    domain = Domain("toy", ("a", "b"), (4, 3), ((0, 8, 2), None))
    assert domain.shape(("a", "b")) == (4, 3)
    assert domain.two_way() == [("a", "b")]
    assert domain.ordered == ("a",)

    records, domain = encode(encoding)
    assert records.shape == (32561, 14)
    assert domain.sizes == (16, 9, 30, 16, 7, 15, 6, 5, 2, 10, 10, 20, 42, 2)
    print(domain)
    print(f"records {records.shape}; implied joint "
          f"{np.prod([float(size) for size in domain.sizes]):.3e} cells")


if __name__ == "__main__":
    main()
