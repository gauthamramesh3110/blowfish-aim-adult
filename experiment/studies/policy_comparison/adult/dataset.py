"""Adult dataset and policy declaration.

Ordered attributes use public fixed-width domains and threshold graphs. Every
categorical attribute uses a full graph. ``education`` is omitted because it
duplicates ``education.num``; ``?`` remains an ordinary protected category.

These are experimental policy choices, not universal recommendations. Their
privacy meaning must be justified when presenting the project.
"""
from data import categorical, ordered

NAME = "adult"
CSV = "dataset/adult.csv"

COLUMNS = [
    # Five-year age and five-hour work-week reporting bands.
    ordered("age", lower=15, upper=95, width=5, theta=2),
    ordered("hours.per.week", lower=0, upper=100, width=5, theta=2),
    # Education is already a small ordered code, so one level is one bin.
    ordered("education.num", lower=1, upper=17, width=1, theta=2),
    categorical("workclass", [
        "Federal-gov", "State-gov", "Local-gov", "Private",
        "Self-emp-not-inc", "Self-emp-inc", "Without-pay", "Never-worked",
        "?",
    ]),
    categorical("income", ["<=50K", ">50K"]),

    # Public reporting bands: 50k census-weight units, $10k gains, $500 losses.
    ordered("fnlwgt", lower=0, upper=1_500_000, width=50_000, theta=2),
    ordered("capital.gain", lower=0, upper=100_000, width=10_000, theta=1),
    ordered("capital.loss", lower=0, upper=5_000, width=500, theta=2),
    categorical("marital.status", [
        "Married-civ-spouse", "Never-married", "Divorced", "Separated",
        "Widowed", "Married-spouse-absent", "Married-AF-spouse"]),
    categorical("occupation", [
        "Prof-specialty", "Exec-managerial", "Tech-support", "Adm-clerical",
        "Sales", "Craft-repair", "Machine-op-inspct", "Transport-moving",
        "Handlers-cleaners", "Farming-fishing", "Other-service",
        "Priv-house-serv", "Protective-serv", "?", "Armed-Forces",
    ]),
    categorical("relationship", [
        "Husband", "Not-in-family", "Own-child", "Unmarried", "Wife",
        "Other-relative"]),
    categorical("race", [
        "White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]),
    categorical("sex", ["Female", "Male"]),
    categorical("native.country", [
        "United-States", "Canada", "Mexico", "Puerto-Rico", "El-Salvador",
        "Cuba", "Jamaica", "Dominican-Republic", "Guatemala", "Columbia",
        "Haiti", "Nicaragua", "Peru", "Ecuador", "Trinadad&Tobago",
        "Honduras", "Germany", "England", "Italy", "Poland", "Portugal",
        "Greece", "France", "Ireland", "Yugoslavia", "Hungary", "Scotland",
        "Holand-Netherlands", "Philippines", "India", "China", "Vietnam",
        "Japan", "Taiwan", "Iran", "Hong", "Cambodia", "Laos", "Thailand",
        "?", "South", "Outlying-US(Guam-USVI-etc)",
    ]),
]
