
from pathlib import Path
import pandas as pd
from PIL import Image

# =====================================================
# 1. SET DATASET PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Zenodo_dataset"
    / "Zenodo_dataset"
)

CSV_PATH = DATA_PATH / "African_planes_database.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. CHECK WHETHER DATASET EXISTS
# =====================================================

print("\n" + "=" * 60)
print("PRENATALCARE AI - DATASET INSPECTION")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_PATH}"
    )

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"CSV file not found: {CSV_PATH}"
    )

print("\nDataset folder found successfully!")


# =====================================================
# 3. LOAD CSV FILE
# =====================================================

df = pd.read_csv(CSV_PATH)

print("\n1. DATASET OVERVIEW")
print("-" * 60)

print("Dataset shape:", df.shape)
print("Number of records:", len(df))
print("Number of columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())


# =====================================================
# 4. CHECK DATA TYPES
# =====================================================

print("\n2. DATA TYPES")
print("-" * 60)

print(df.dtypes)


# =====================================================
# 5. CHECK MISSING VALUES
# =====================================================

print("\n3. MISSING VALUES")
print("-" * 60)

missing_values = df.isnull().sum()

print(missing_values)

print("\nTotal missing values:", missing_values.sum())


# =====================================================
# 6. CHECK DUPLICATE RECORDS
# =====================================================

print("\n4. DUPLICATE RECORDS")
print("-" * 60)

duplicate_count = df.duplicated().sum()

print("Number of duplicate rows:", duplicate_count)


# =====================================================
# 7. COUNTRY-WISE DISTRIBUTION
# =====================================================

print("\n5. COUNTRY-WISE DISTRIBUTION")
print("-" * 60)

country_counts = df["Center"].value_counts(dropna=False)

print(country_counts)

print("\nNumber of countries:", df["Center"].nunique())


# =====================================================
# 8. ULTRASOUND PLANE DISTRIBUTION
# =====================================================

print("\n6. ULTRASOUND PLANE DISTRIBUTION")
print("-" * 60)

plane_counts = df["Plane"].value_counts(dropna=False)

print(plane_counts)


# =====================================================
# 9. COUNTRY VS ULTRASOUND PLANE
# =====================================================

print("\n7. COUNTRY VS ULTRASOUND PLANE")
print("-" * 60)

country_plane_table = pd.crosstab(
    df["Center"],
    df["Plane"],
    margins=True
)

print(country_plane_table)


# =====================================================
# 10. CHECK TRAIN COLUMN
# =====================================================

print("\n8. TRAIN COLUMN DISTRIBUTION")
print("-" * 60)

print(df["Train"].value_counts(dropna=False))

print("\nCountry-wise Train distribution:")

print(
    pd.crosstab(
        df["Center"],
        df["Train"],
        margins=True
    )
)


# =====================================================
# 11. CHECK IMAGE FILES
# =====================================================

print("\n9. IMAGE FILE VALIDATION")
print("-" * 60)

image_extensions = [".png", ".jpg", ".jpeg"]

existing_images = []
missing_images = []

for _, row in df.iterrows():

    center = str(row["Center"])
    filename = str(row["Filename"])

    country_folder = DATA_PATH / center

    image_path = None

    for extension in image_extensions:

        candidate = country_folder / (filename + extension)

        if candidate.exists():
            image_path = candidate
            break

    if image_path is not None:
        existing_images.append(image_path)
    else:
        missing_images.append(
            {
                "Center": center,
                "Filename": filename,
                "Expected_folder": str(country_folder)
            }
        )

print("CSV records:", len(df))
print("Images found:", len(existing_images))
print("Images missing:", len(missing_images))

if missing_images:
    print("\nFirst 10 missing image records:")
    print(pd.DataFrame(missing_images).head(10))


# =====================================================
# 12. IMAGE DIMENSION INSPECTION
# =====================================================

print("\n10. IMAGE DIMENSION INSPECTION")
print("-" * 60)

image_dimensions = []
unreadable_images = []

for image_path in existing_images:

    try:
        with Image.open(image_path) as img:

            image_dimensions.append(
                {
                    "Filename": image_path.name,
                    "Width": img.width,
                    "Height": img.height,
                    "Format": img.format,
                    "Mode": img.mode
                }
            )

    except Exception as error:

        unreadable_images.append(
            {
                "Filename": image_path.name,
                "Error": str(error)
            }
        )

if image_dimensions:

    image_df = pd.DataFrame(image_dimensions)

    print("Readable images:", len(image_df))

    print("\nImage dimensions:")
    print(
        image_df.groupby(
            ["Width", "Height"]
        ).size()
    )

else:
    image_df = pd.DataFrame()

    print("No readable images found.")

print("\nUnreadable images:", len(unreadable_images))


# =====================================================
# 13. SAVE INSPECTION REPORTS
# =====================================================

print("\n11. SAVING REPORTS")
print("-" * 60)

country_counts.to_csv(
    OUTPUT_PATH / "country_distribution.csv"
)

plane_counts.to_csv(
    OUTPUT_PATH / "plane_distribution.csv"
)

country_plane_table.to_csv(
    OUTPUT_PATH / "country_vs_plane.csv"
)

if image_dimensions:
    image_df.to_csv(
        OUTPUT_PATH / "image_dimensions.csv",
        index=False
    )

if missing_images:
    pd.DataFrame(missing_images).to_csv(
        OUTPUT_PATH / "missing_images.csv",
        index=False
    )

if unreadable_images:
    pd.DataFrame(unreadable_images).to_csv(
        OUTPUT_PATH / "unreadable_images.csv",
        index=False
    )


# =====================================================
# 14. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)

print("Total CSV records:", len(df))
print("Countries:", df["Center"].nunique())
print("Ultrasound plane categories:", df["Plane"].nunique())
print("Images found:", len(existing_images))
print("Images missing:", len(missing_images))
print("Unreadable images:", len(unreadable_images))

print("\nReports saved in:")
print(OUTPUT_PATH)

print("\nNext step: Review the results before preprocessing.")
print("=" * 60)

from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/raw/Zenodo_dataset/Zenodo_dataset"
)

df = pd.read_csv(DATA_PATH / "African_planes_database.csv")

extensions = [".png", ".jpg", ".jpeg"]

found = []
missing = []

for _, row in df.iterrows():

    folder = DATA_PATH / str(row["Center"])
    filename = str(row["Filename"])

    matches = [
        folder / (filename + ext)
        for ext in extensions
        if (folder / (filename + ext)).exists()
    ]

    if matches:
        found.append({
            "Center": row["Center"],
            "Filename": filename,
            "Image_Path": str(matches[0])
        })
    else:
        missing.append({
            "Center": row["Center"],
            "Filename": filename
        })

print("Total CSV records:", len(df))
print("Images found:", len(found))
print("Images missing:", len(missing))

print("\nImages found by country:")
if found:
    print(pd.DataFrame(found)["Center"].value_counts())

print("\nMissing images by country:")
if missing:
    print(pd.DataFrame(missing)["Center"].value_counts())
else:
    print("No missing images!")

pd.DataFrame(found).to_csv(
    "data/processed/verified_image_paths.csv",
    index=False
)
