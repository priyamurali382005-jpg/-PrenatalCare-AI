
import pandas as pd
from pathlib import Path

# ==========================================
# 1. DATASET PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw" / "Zenodo_dataset"
CSV_PATH = DATA_DIR / "African_planes_database.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(CSV_PATH)

print("\n========== ORIGINAL DATASET ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())


# ==========================================
# 3. DATA CLEANING
# ==========================================

df.columns = df.columns.str.strip()

for col in df.select_dtypes(include=["object", "str"]).columns:
    df[col] = df[col].str.strip()

df["Patient_num"] = pd.to_numeric(
    df["Patient_num"], errors="coerce"
)

df["Train"] = pd.to_numeric(
    df["Train"], errors="coerce"
)


# ==========================================
# 4. DATA QUALITY CHECKS
# ==========================================

print("\n========== DATA QUALITY ==========")
print("Missing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nUnique patients within each centre:")
print(df.groupby("Center")["Patient_num"].nunique())


# ==========================================
# 5. CATEGORY ANALYSIS
# ==========================================

print("\n========== PLANE DISTRIBUTION ==========")
print(df["Plane"].value_counts())

print("\n========== COUNTRY DISTRIBUTION ==========")
print(df["Center"].value_counts())

print("\n========== TRAIN DISTRIBUTION ==========")
print(df["Train"].value_counts())


# ==========================================
# 6. PATIENT ANALYSIS
# ==========================================

unique_patients = (
    df[["Center", "Patient_num"]]
    .drop_duplicates()
)

print(
    "\nTotal unique centre-patient combinations:",
    len(unique_patients)
)


# ==========================================
# 7. IMAGE FILE VALIDATION
# ==========================================

def find_image(center, filename):

    image_path = DATA_DIR / str(center) / f"{filename}.png"

    if image_path.is_file():
        return image_path.relative_to(BASE_DIR).as_posix()

    return None


df["Image_Path"] = df.apply(
    lambda row: find_image(
        row["Center"],
        row["Filename"]
    ),
    axis=1
)

df["Image_Exists"] = df["Image_Path"].notna()

print("\n========== IMAGE VALIDATION ==========")

print("Total metadata records:", len(df))

print("Matching image records:", df["Image_Exists"].sum())

print("Missing image records:", (~df["Image_Exists"]).sum())

print("\nImage validation by centre:")
print(
    df.groupby("Center")["Image_Exists"]
    .agg(["sum", "count"])
)


# ==========================================
# 8. SAVE PROCESSED DATA
# ==========================================

output_path = OUTPUT_DIR / "cleaned_metadata.csv"

df.to_csv(output_path, index=False)

print("\nProcessed dataset saved to:", output_path)

print("\nPREPROCESSING COMPLETED!")
