"""Load Adult into integer-encoded records over all fourteen attributes.

The CSV has fifteen columns.  One is dropped: `education`, which is exactly
1:1 with `education.num` -- every one of the sixteen labels maps to a single
number and back.  Keeping both would add an axis that is a relabelled copy of
another, so every marginal touching the pair is degenerate and the 3-way
workload fills up with entries that measure nothing.  `education.num` is kept
because it is ordinal, which is what a threshold policy needs.

The first five attributes are the ones the original experiment used, in their
original positions, so the policy in `policy.POLICY` and the axis indices in
`metrics.ORDINAL` extend rather than shift.

  0  age             73  (17..90)          rank among observed values
  1  hours.per.week  94  (1..99)           rank among observed values
  2  education.num   16  (1..16)           edu - 1
  3  workclass        9                    index into WORKCLASS
  4  income           2                    0 = <=50K, 1 = >50K
  5  fnlwgt          20                    20 equal-count bins
  6  capital.gain     9                    zero, then 8 equal-count bins
  7  capital.loss    10                    zero, then 9 equal-count bins
  8  marital.status   7                    index into MARITAL
  9  occupation      15                    index into OCCUPATION
 10  relationship     6                    index into RELATIONSHIP
 11  race             5                    index into RACE
 12  sex              2                    index into SEX
 13  native.country  42                    index into COUNTRY

The implied joint is about 1.05e15 cells.  Nothing forms it: the data is held
as records, the model as a graphical model over the measured cliques, and the
policy transform as a Kronecker factorisation of the product graph's Laplacian.
The attribute count is a scope decision, not a memory one.

**Ordinal attributes are indexed by rank or by bin, not by raw value.**  age is
missing 89 and hours is missing {69,71,79,83,93}, all single rare points in the
tail; ranking keeps those domains gap-free.  The three genuinely continuous
columns are binned by quantile, so one index step is one equal-count bin.  Bins
lean on the same reading as ranks: the axis is ordered and adjacent values are
close, which is all a threshold graph asks of it.

`capital.gain` and `capital.loss` are 91.7% and 95.3% zero, so zero gets its own
bin and the quantiles are taken over the non-zero part only.  Pooling them would
put every non-zero value into two or three bins and throw away the axis.

**The bin edges are read off the private data.**  So are the observed-value
ranks, in the original five.  Both are unaccounted disclosures -- small ones,
since they are quantiles of a 32,561-record table, but not zero.  A deployment
would take the edges from public domain knowledge or pay budget for them.  This
is a limitation of the harness, recorded in the spec, not a property of the
mechanism.

**Categorical orderings are not arbitrary.**  `policy.blocks_graph` takes
`(lo, hi)` index pairs, so any attribute carrying a partition policy must list
its values with the blocks contiguous.  That is why WORKCLASS, OCCUPATION and
COUNTRY are grouped rather than alphabetical.
"""
import csv

import numpy as np

CSV = "dataset/adult.csv"

ATTRS = ["age", "hours.per.week", "education.num", "workclass", "income",
         "fnlwgt", "capital.gain", "capital.loss", "marital.status",
         "occupation", "relationship", "race", "sex", "native.country"]
SIZES = [73, 94, 16, 9, 2, 20, 9, 10, 7, 15, 6, 5, 2, 42]

# ---- categorical value orders ----------------------------------------------
# Blocks are contiguous index ranges; the comment on each group is the block.

# gov [0,3) / private [3,4) / self [4,6) / unclear [6,9)
WORKCLASS = ["Federal-gov", "State-gov", "Local-gov",
             "Private",
             "Self-emp-not-inc", "Self-emp-inc",
             "Without-pay", "Never-worked", "?"]

INCOME = ["<=50K", ">50K"]

# professional [0,3) / admin-sales [3,5) / blue-collar [5,10) /
# service [10,13) / unclear [13,15)
OCCUPATION = ["Prof-specialty", "Exec-managerial", "Tech-support",
              "Adm-clerical", "Sales",
              "Craft-repair", "Machine-op-inspct", "Transport-moving",
              "Handlers-cleaners", "Farming-fishing",
              "Other-service", "Priv-house-serv", "Protective-serv",
              "?", "Armed-Forces"]

# north-america [0,2) / latin-america [2,16) / europe [16,28) /
# asia [28,39) / unclear [39,42)
COUNTRY = ["United-States", "Canada",
           "Mexico", "Puerto-Rico", "El-Salvador", "Cuba", "Jamaica",
           "Dominican-Republic", "Guatemala", "Columbia", "Haiti",
           "Nicaragua", "Peru", "Ecuador", "Trinadad&Tobago", "Honduras",
           "Germany", "England", "Italy", "Poland", "Portugal", "Greece",
           "France", "Ireland", "Yugoslavia", "Hungary", "Scotland",
           "Holand-Netherlands",
           "Philippines", "India", "China", "Vietnam", "Japan", "Taiwan",
           "Iran", "Hong", "Cambodia", "Laos", "Thailand",
           "?", "South", "Outlying-US(Guam-USVI-etc)"]

# no partition on these three -- they carry complete graphs, so the order is
# only cosmetic.  Listed most frequent first.
MARITAL = ["Married-civ-spouse", "Never-married", "Divorced", "Separated",
           "Widowed", "Married-spouse-absent", "Married-AF-spouse"]
RELATIONSHIP = ["Husband", "Not-in-family", "Own-child", "Unmarried", "Wife",
                "Other-relative"]
RACE = ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]
SEX = ["Female", "Male"]


def rank_codes(values):
    """Ordinal column -> rank among observed values.  Gap-free by construction."""
    order = {v: i for i, v in enumerate(sorted(set(values)))}
    return np.array([order[v] for v in values]), len(order)


def quantile_codes(v, k):
    """Ordinal column -> k equal-count bins.  Ties merge, so k is an upper bound."""
    edges = np.unique(np.quantile(v, np.linspace(0.0, 1.0, k + 1)[1:-1]))
    return np.searchsorted(edges, v, side="right"), len(edges) + 1


def zero_inflated_codes(v, k):
    """Bin 0 is the zero mass; the rest are k equal-count bins of the remainder."""
    nz = v > 0
    sub, m = quantile_codes(v[nz], k)
    codes = np.zeros(len(v), dtype=np.int64)
    codes[nz] = 1 + sub
    return codes, 1 + m


def load():
    """Return the records as an (n, 14) array of integer codes into SIZES."""
    rows = list(csv.DictReader(open(CSV)))
    col = {c: [r[c] for r in rows] for c in rows[0]}
    num = {c: np.array([int(x) for x in col[c]])
           for c in ("age", "hours.per.week", "education.num", "fnlwgt",
                     "capital.gain", "capital.loss")}

    def coded(name, order):
        at = {v: i for i, v in enumerate(order)}
        return np.array([at[v] for v in col[name]])

    codes = {
        "age": rank_codes(num["age"])[0],
        "hours.per.week": rank_codes(num["hours.per.week"])[0],
        "education.num": num["education.num"] - 1,
        "workclass": coded("workclass", WORKCLASS),
        "income": coded("income", INCOME),
        "fnlwgt": quantile_codes(num["fnlwgt"], 20)[0],
        "capital.gain": zero_inflated_codes(num["capital.gain"], 8)[0],
        "capital.loss": zero_inflated_codes(num["capital.loss"], 9)[0],
        "marital.status": coded("marital.status", MARITAL),
        "occupation": coded("occupation", OCCUPATION),
        "relationship": coded("relationship", RELATIONSHIP),
        "race": coded("race", RACE),
        "sex": coded("sex", SEX),
        "native.country": coded("native.country", COUNTRY),
    }
    recs = np.empty((len(rows), len(ATTRS)), dtype=np.int64)
    for a, name in enumerate(ATTRS):
        recs[:, a] = codes[name]
    return recs


if __name__ == "__main__":
    recs = load()
    print("records", recs.shape)
    assert recs.shape == (32561, len(ATTRS))

    # Every code must land inside its declared domain, and every value of that
    # domain must be used -- an unused value would leave an isolated vertex in
    # the policy graph and a structurally empty cell in every marginal.
    print(f"\n{'attr':<16}{'declared':>9}{'observed':>9}{'min':>5}{'max':>5}")
    for a, name in enumerate(ATTRS):
        obs = len(np.unique(recs[:, a]))
        lo, hi = recs[:, a].min(), recs[:, a].max()
        print(f"{name:<16}{SIZES[a]:>9}{obs:>9}{lo:>5}{hi:>5}")
        assert hi < SIZES[a], name
        assert obs == SIZES[a], f"{name}: {obs} observed, {SIZES[a]} declared"

    print(f"\nimplied joint {np.prod([float(s) for s in SIZES]):.3e} cells "
          f"-- never formed")
    print("income split", np.bincount(recs[:, 4], minlength=2))
    print("workclass   ", np.bincount(recs[:, 3], minlength=9))
