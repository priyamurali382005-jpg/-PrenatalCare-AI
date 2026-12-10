
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================
# 1. LOAD PROCESSED DATA
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/cleaned_metadata.csv"

OUTPUT_DIR = BASE_DIR / "screenshots"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== EDA REPORT ==========")

# =====================================
# 2. GENERAL STATISTICS
# =====================================

total_records = len(df)

unique_patients = (
    df[["Center", "Patient_num"]]
    .drop_duplicates()
    .shape[0]
)

total_centers = df["Center"].nunique()
total_planes = df["Plane"].nunique()

print("Total image records:", total_records)
print("Unique centre-patient combinations:", unique_patients)
print("Total centres:", total_centers)
print("Total ultrasound planes:", total_planes)


# =====================================
# 3. PLANE DISTRIBUTION
# =====================================

plane_counts = (
    df["Plane"]
    .value_counts()
    .rename_axis("Plane")
    .reset_index(name="Count")
)

print("\nPlane Distribution:")
print(plane_counts)

fig1 = px.bar(
    plane_counts,
    x="Plane",
    y="Count",
    title="Ultrasound Plane Distribution",
    text="Count",
    color="Plane"
)

fig1.update_layout(
    xaxis_title="Ultrasound Plane",
    yaxis_title="Number of Records"
)

fig1.write_html(OUTPUT_DIR / "plane_distribution.html")


# =====================================
# 4. COUNTRY DISTRIBUTION
# =====================================

country_counts = (
    df["Center"]
    .value_counts()
    .rename_axis("Country")
    .reset_index(name="Count")
)

print("\nCountry Distribution:")
print(country_counts)

fig2 = px.pie(
    country_counts,
    names="Country",
    values="Count",
    title="Country-wise Ultrasound Records",
    hole=0.4
)

fig2.write_html(OUTPUT_DIR / "country_distribution.html")


# =====================================
# 5. COUNTRY VS PLANE ANALYSIS
# =====================================

cross_table = pd.crosstab(
    df["Center"],
    df["Plane"]
)

print("\nCountry vs Plane:")
print(cross_table)

fig3 = px.bar(
    cross_table.reset_index(),
    x="Center",
    y=cross_table.columns.tolist(),
    title="Ultrasound Plane Distribution by Country",
    barmode="group"
)

fig3.write_html(OUTPUT_DIR / "country_vs_plane.html")


# =====================================
# 6. TRAIN DISTRIBUTION
# =====================================

train_counts = (
    df["Train"]
    .value_counts()
    .sort_index()
    .rename_axis("Train")
    .reset_index(name="Count")
)

print("\nTrain Distribution:")
print(train_counts)

fig4 = px.bar(
    train_counts,
    x="Train",
    y="Count",
    title="Dataset Split Distribution",
    text="Count"
)

fig4.write_html(OUTPUT_DIR / "train_distribution.html")


# =====================================
# 7. IMAGES PER PATIENT
# =====================================

patient_counts = (
    df.groupby(["Center", "Patient_num"])
    .size()
    .reset_index(name="Image_Count")
)

print("\nImages per Patient:")
print(patient_counts["Image_Count"].value_counts().sort_index())

fig5 = px.histogram(
    patient_counts,
    x="Image_Count",
    title="Number of Images per Patient",
    labels={"Image_Count": "Images per Patient"}
)

fig5.write_html(OUTPUT_DIR / "patient_image_distribution.html")


print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside screenshots/")
