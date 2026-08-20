"""BRFSS 2015 diabetes indicators: 22 attributes and their policy graphs.

The source is the unbalanced three-class file from Alex Teboul's cleaned
Diabetes Health Indicators dataset.  ``Diabetes_012`` is deliberately a full
graph: no diabetes/pregnancy-only, prediabetes, and diabetes receive the same
protection as standard DP.  Income and every binary attribute are full for the
same conservative reason.

Thresholds are used only where adjacency has a direct interpretation.  BMI is
ordered by its observed integer values; general health, unhealthy-day counts,
age bands, and education retain the order supplied by BRFSS.  These are
experimental policy choices, not clinical or universal privacy guidance.
"""
from data import nominal, ordinal, rank
from schema import full, threshold

NAME = "diabetes"
CSV = "dataset/diabetes.csv"
SOURCE = "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"
LICENSE = "CC0-1.0"

NO_YES = full(["0.0", "1.0"])


def binary(name, source):
    """A binary indicator with a complete policy graph."""
    return nominal(name, NO_YES, source=source)


COLUMNS = [
    nominal("diabetes_status", full(["0.0", "1.0", "2.0"]),
            source="Diabetes_012"),
    binary("high_blood_pressure", "HighBP"),
    binary("high_cholesterol", "HighChol"),
    binary("cholesterol_checked", "CholCheck"),
    ordinal("bmi", rank(), threshold(2), source="BMI"),
    binary("smoker", "Smoker"),
    binary("stroke", "Stroke"),
    binary("heart_disease_or_attack", "HeartDiseaseorAttack"),
    binary("physical_activity", "PhysActivity"),
    binary("fruit_daily", "Fruits"),
    binary("vegetables_daily", "Veggies"),
    binary("heavy_alcohol_consumption", "HvyAlcoholConsump"),
    binary("has_healthcare", "AnyHealthcare"),
    binary("no_doctor_due_to_cost", "NoDocbcCost"),
    ordinal("general_health", rank(), threshold(1), source="GenHlth"),
    ordinal("mental_health_days", rank(), threshold(3), source="MentHlth"),
    ordinal("physical_health_days", rank(), threshold(3), source="PhysHlth"),
    binary("difficulty_walking", "DiffWalk"),
    binary("sex", "Sex"),
    ordinal("age", rank(), threshold(1), source="Age"),
    ordinal("education", rank(), threshold(1), source="Education"),
    nominal("income", full([str(float(i)) for i in range(1, 9)]),
            source="Income"),
]
