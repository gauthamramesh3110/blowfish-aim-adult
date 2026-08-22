"""Adult threshold policy. Every omitted attribute gets a full graph."""

THRESHOLDS = {
    "age": 2,
    "hours.per.week": 2,
    "education.num": 2,
    "fnlwgt": 2,
    "capital.gain": 1,
    "capital.loss": 2,
}
