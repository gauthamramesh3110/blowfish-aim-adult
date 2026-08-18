"""Adult, the original five attributes.

The experiment this project ran until the attribute set was widened; kept
because it is the cheapest real test that the mechanism is schema-driven rather
than Adult-driven.  It shares a CSV with `adult` and the first five columns are
character-for-character the same, so any disagreement between the two is a bug
in the threading, not in the spec.

Its numbers are frozen in `docs/archive/five-attribute/` and
`experiment/results/archive/sweep-5attr.json`, which makes it a regression test
against a published artifact rather than against itself.
"""
from data import nominal, ordinal, rank
from schema import full, partition, threshold

NAME = "adult5"
CSV = "dataset/adult.csv"

COLUMNS = [
    ordinal("age", rank(), threshold(7)),
    ordinal("hours.per.week", rank(), threshold(8)),
    ordinal("education.num", rank(), threshold(2)),
    nominal("workclass", partition({
        "Government": ["Federal-gov", "State-gov", "Local-gov"],
        "Private": ["Private"],
        "SelfEmp": ["Self-emp-not-inc", "Self-emp-inc"],
        "Unclear": ["Without-pay", "Never-worked", "?"],
    })),
    nominal("income", full(["<=50K", ">50K"])),
]
