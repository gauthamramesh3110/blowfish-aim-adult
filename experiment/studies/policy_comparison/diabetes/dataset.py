"""BRFSS 2015 diabetes dataset and policy declaration.

The source is the unbalanced three-class file from Alex Teboul's cleaned
Diabetes Health Indicators dataset.  ``Diabetes_012`` is deliberately a full
graph: no diabetes/pregnancy-only, prediabetes, and diabetes receive the same
protection as standard DP.  Income and every binary attribute are full for the
same conservative reason.

Thresholds are used only where adjacency has a direct interpretation. BMI uses
public five-point bands, unhealthy-day counts use five-day bands, and the
remaining ordered codes retain the scale supplied by BRFSS. These are
experimental policy choices, not clinical or universal privacy guidance.
"""
from data import categorical, ordered

NAME = "diabetes"
CSV = "dataset/diabetes.csv"
SOURCE = "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"
LICENSE = "CC0-1.0"

NO_YES = ["0.0", "1.0"]


def binary(name, source):
    """A binary indicator with a complete policy graph."""
    return categorical(name, NO_YES, source=source)


COLUMNS = [
    categorical("diabetes_status", ["0.0", "1.0", "2.0"],
                source="Diabetes_012"),
    binary("high_blood_pressure", "HighBP"),
    binary("high_cholesterol", "HighChol"),
    binary("cholesterol_checked", "CholCheck"),
    ordered("bmi", lower=10, upper=100, width=5, theta=1, source="BMI"),
    binary("smoker", "Smoker"),
    binary("stroke", "Stroke"),
    binary("heart_disease_or_attack", "HeartDiseaseorAttack"),
    binary("physical_activity", "PhysActivity"),
    binary("fruit_daily", "Fruits"),
    binary("vegetables_daily", "Veggies"),
    binary("heavy_alcohol_consumption", "HvyAlcoholConsump"),
    binary("has_healthcare", "AnyHealthcare"),
    binary("no_doctor_due_to_cost", "NoDocbcCost"),
    ordered("general_health", lower=1, upper=6, width=1, theta=1,
            source="GenHlth"),
    ordered("mental_health_days", lower=0, upper=35, width=5, theta=1,
            source="MentHlth"),
    ordered("physical_health_days", lower=0, upper=35, width=5, theta=1,
            source="PhysHlth"),
    binary("difficulty_walking", "DiffWalk"),
    binary("sex", "Sex"),
    ordered("age", lower=1, upper=14, width=1, theta=1, source="Age"),
    ordered("education", lower=1, upper=7, width=1, theta=1,
            source="Education"),
    categorical("income", [str(float(i)) for i in range(1, 9)],
                source="Income"),
]
