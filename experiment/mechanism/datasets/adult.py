"""Adult census, all fourteen attributes.

The CSV has fifteen columns.  One is dropped: `education`, which is exactly 1:1
with `education.num` -- each of the sixteen labels maps to a single number and
back.  Keeping both would add an axis that is a relabelled copy of another, so
every marginal touching the pair is degenerate and the 3-way workload fills with
entries that measure nothing.  `education.num` is kept because it is ordinal,
which is what a threshold graph needs.

Which graph an attribute gets is decided by the attribute, not by taste.  The
protected ones -- `sex`, `race`, `marital.status`, `relationship`, `income` --
all take complete graphs: a partition would publish the block, and for these
there is no block that is safe to publish.

`"?"` is a real category here, not a missing value.  In `workclass` the 1,836
people carrying it work fewer hours (31.9 vs 40.9 average) and skew lower-income
(89.6% vs 75.1% at <=50K) -- reduced labour-force attachment, not random
missingness.  It goes in an `Unclear` block rather than a block of its own,
because a singleton block has no edges and so is fully exposed.

theta values lean wide rather than minimal: Blowfish range-query error scales as
log^3(theta), so doubling theta costs about 2.3x error for up to 2x the
protection width.  The three binned axes take theta = 2 because their domains
are short -- theta = 2 on 9 bins already spans half the axis.
"""
from data import bins, nominal, ordinal, rank, zero_bins
from schema import full, partition, threshold

NAME = "adult"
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

    ordinal("fnlwgt", bins(20), threshold(2)),
    ordinal("capital.gain", zero_bins(8), threshold(2)),
    ordinal("capital.loss", zero_bins(9), threshold(2)),
    nominal("marital.status", full([
        "Married-civ-spouse", "Never-married", "Divorced", "Separated",
        "Widowed", "Married-spouse-absent", "Married-AF-spouse"])),
    nominal("occupation", partition({
        "Professional": ["Prof-specialty", "Exec-managerial", "Tech-support"],
        "AdminSales": ["Adm-clerical", "Sales"],
        "BlueCollar": ["Craft-repair", "Machine-op-inspct", "Transport-moving",
                       "Handlers-cleaners", "Farming-fishing"],
        "Service": ["Other-service", "Priv-house-serv", "Protective-serv"],
        "Unclear": ["?", "Armed-Forces"],
    })),
    nominal("relationship", full([
        "Husband", "Not-in-family", "Own-child", "Unmarried", "Wife",
        "Other-relative"])),
    nominal("race", full([
        "White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"])),
    nominal("sex", full(["Female", "Male"])),
    nominal("native.country", partition({
        "NorthAmerica": ["United-States", "Canada"],
        "LatinAmerica": ["Mexico", "Puerto-Rico", "El-Salvador", "Cuba",
                         "Jamaica", "Dominican-Republic", "Guatemala",
                         "Columbia", "Haiti", "Nicaragua", "Peru", "Ecuador",
                         "Trinadad&Tobago", "Honduras"],
        "Europe": ["Germany", "England", "Italy", "Poland", "Portugal",
                   "Greece", "France", "Ireland", "Yugoslavia", "Hungary",
                   "Scotland", "Holand-Netherlands"],
        "Asia": ["Philippines", "India", "China", "Vietnam", "Japan", "Taiwan",
                 "Iran", "Hong", "Cambodia", "Laos", "Thailand"],
        # "South" is conventionally South Korea but ambiguous; "Outlying-US" is
        # a territory rather than a country.  Neither belongs in a region, and
        # neither is large enough to stand alone.
        "Unclear": ["?", "South", "Outlying-US(Guam-USVI-etc)"],
    })),
]
