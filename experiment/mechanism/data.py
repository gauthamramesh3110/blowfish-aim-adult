"""Load Adult into integer-encoded records over the five experiment attributes.

  age             73 values  (17..90)   -> rank among observed values
  hours.per.week  94 values  (1..99)    -> rank among observed values
  education.num   16 values  (1..16)    -> index edu - 1
  workclass        9 values             -> index by WORKCLASS below
  income           2 values             -> 0 = <=50K, 1 = >50K

Ordinal attributes are indexed by rank among *observed* values, not by raw
value.  age is missing 89 and hours is missing {69,71,79,83,93}, all single
rare points in the tail.  Ranking keeps the domains gap-free at k = 73 / 94;
the cost is that one index step is one observed value rather than one year,
which differs only next to those gaps.

This module stops at the encoding.  It deliberately does **not** build the
73x94x16x9x2 joint histogram: nothing needs it.  Every count the mechanism and
the scoring asks for is a marginal, and `pgm.marginal` reads those off the
records in O(n + cells) without ever forming the product of the domain.  That
is what keeps the attribute count from being a memory question.
"""
import csv
import numpy as np

CSV = "dataset/adult.csv"

ATTRS = ["age", "hours.per.week", "education.num", "workclass", "income"]
SIZES = [73, 94, 16, 9, 2]

# Ordered so the four partition blocks are contiguous: [0:3] [3:4] [4:6] [6:9]
WORKCLASS = ["Federal-gov", "State-gov", "Local-gov",
             "Private",
             "Self-emp-not-inc", "Self-emp-inc",
             "Without-pay", "Never-worked", "?"]

INCOME = ["<=50K", ">50K"]


def load():
    """Return the records as an (n, 5) array of integer codes into SIZES."""
    rows = list(csv.DictReader(open(CSV)))
    ages = sorted({int(r["age"]) for r in rows})
    hours = sorted({int(r["hours.per.week"]) for r in rows})
    recs = np.empty((len(rows), len(ATTRS)), dtype=np.int64)
    for i, r in enumerate(rows):
        recs[i] = (ages.index(int(r["age"])),
                   hours.index(int(r["hours.per.week"])),
                   int(r["education.num"]) - 1,
                   WORKCLASS.index(r["workclass"]),
                   INCOME.index(r["income"]))
    return recs


if __name__ == "__main__":
    recs = load()
    print("records", recs.shape)
    assert recs.shape == (32561, len(ATTRS))
    for a, s in zip(ATTRS, SIZES):
        assert recs[:, ATTRS.index(a)].max() < s
    print("income split", np.bincount(recs[:, 4], minlength=2))
    print("workclass   ", np.bincount(recs[:, 3], minlength=9))
