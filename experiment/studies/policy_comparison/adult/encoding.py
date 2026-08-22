"""Adult CSV encoding: drop one duplicate and bin six numeric attributes."""

NAME = "adult"
CSV = "dataset/adult.csv"
DROP = {"education"}

BINS = {
    "age": (15, 95, 5),
    "hours.per.week": (0, 100, 5),
    "education.num": (1, 17, 1),
    "fnlwgt": (0, 1_500_000, 50_000),
    "capital.gain": (0, 100_000, 10_000),
    "capital.loss": (0, 5_000, 500),
}
