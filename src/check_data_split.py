
print("CHECK DATA SPLIT SCRIPT STARTED")

from pathlib import Path
import pandas as pd

# Find dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Zenodo_dataset"
    / "Zenodo_dataset"
)

CSV_PATH = DATA_PATH / "African_planes_database.csv"

# Load CSV
df = pd.read_csv(CSV_PATH)

print("\n1. TRAIN COLUMN DISTRIBUTION")
print(df["Train"].value_counts())

print("\n2. UNIQUE PATIENTS")
print(df["Patient_num"].nunique())

print("\n3. UNIQUE PATIENTS IN EACH GROUP")

for value in sorted(df["Train"].unique()):
    patients = df.loc[
        df["Train"] == value,
        "Patient_num"
    ].unique()

    print(f"Train value {value}: {len(patients)} patients")

print("\n4. PATIENT OVERLAP CHECK")

patients_0 = set(
    df.loc[df["Train"] == 0, "Patient_num"]
)

patients_1 = set(
    df.loc[df["Train"] == 1, "Patient_num"]
)

overlap = patients_0.intersection(patients_1)

print("Patients appearing in both groups:", len(overlap))

if overlap:
    print("Overlapping patient IDs:", sorted(overlap))
else:
    print("No patient overlap found.")

print("\n5. COUNTRY-WISE SPLIT")

print(pd.crosstab(df["Center"], df["Train"]))

print("\n6. PLANE-WISE SPLIT")

print(pd.crosstab(df["Plane"], df["Train"]))

print("\nDATA SPLIT INSPECTION COMPLETED")

print("\n7. CORRECTED PATIENT OVERLAP CHECK")
print("-" * 50)

# Treat country + patient number as the patient identifier
df["Patient_Key"] = (
    df["Center"].astype(str)
    + "_"
    + df["Patient_num"].astype(str)
)

patients_0 = set(
    df.loc[df["Train"] == 0, "Patient_Key"]
)

patients_1 = set(
    df.loc[df["Train"] == 1, "Patient_Key"]
)

overlap = patients_0.intersection(patients_1)

print("Unique country-patient combinations:", df["Patient_Key"].nunique())

print("Patients in Train 0:", len(patients_0))
print("Patients in Train 1:", len(patients_1))
print("Patients in both groups:", len(overlap))

if overlap:
    print("\nOverlapping patient identifiers:")
    for patient in sorted(overlap):
        print(patient)
else:
    print("\nNo patient overlap found.")

print("\n8. OVERLAP BY COUNTRY")
print("-" * 50)

for country in sorted(df["Center"].unique()):

    country_df = df[df["Center"] == country]

    group_0 = set(
        country_df.loc[
            country_df["Train"] == 0,
            "Patient_num"
        ]
    )

    group_1 = set(
        country_df.loc[
            country_df["Train"] == 1,
            "Patient_num"
        ]
    )

    country_overlap = group_0.intersection(group_1)

    print(f"{country}: {len(country_overlap)} overlapping patients")
