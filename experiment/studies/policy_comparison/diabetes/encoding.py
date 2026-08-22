"""BRFSS diabetes CSV encoding: bin the six naturally ordered attributes."""

NAME = "diabetes"
CSV = "dataset/diabetes.csv"
SOURCE = "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"
LICENSE = "CC0-1.0"

BINS = {
    "BMI": (10, 100, 5),
    "GenHlth": (1, 6, 1),
    "MentHlth": (0, 35, 5),
    "PhysHlth": (0, 35, 5),
    "Age": (1, 14, 1),
    "Education": (1, 7, 1),
}
