"""Adult dataset specification: 14 attributes and their policy graphs.

Ordered attributes use threshold graphs, some categorical attributes use named
partitions, and sensitive categorical attributes use full graphs. ``education``
is omitted because it duplicates ``education.num``. The value ``?`` is treated
as an observed category and placed in an ``Unclear`` group where needed.

These are experimental policy choices, not universal recommendations. Their
privacy meaning must be justified when presenting the project.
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
